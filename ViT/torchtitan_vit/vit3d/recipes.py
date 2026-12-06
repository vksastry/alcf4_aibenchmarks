"""TorchTitan recipes for the 3D ViT benchmark.

Run any recipe with ``--module vit3d.recipes --config <function>``.

``vit3d_scaling`` is the benchmark entry point: problem size and every
parallelism degree come from ``VIT_*`` environment variables so a job script
can sweep them without editing code (see README.md). The ``vit3d_debug_*``
recipes are small fixed configurations used for functional tests.
"""

import logging
import math
import os
from dataclasses import replace
from typing import Literal

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.loss import MSELoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import TrainingConfig
from torchtitan.config.configs import DebugConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.observability.profiler import Profiler
from torchtitan.trainer import Trainer

from . import compat  # noqa: F401  (runtime fixes for XCCL; see compat.py)
from .data import NoTokenizer, VolumeDataLoader
from .flavors import (
    build_model_config,
    CPBackend,
    default_ffn_hidden_dim,
    MODEL_FLAVORS,
    ViTFlavor,
)

logger = logging.getLogger(__name__)

__all__ = [
    "vit3d",
    "vit3d_debug",
    "vit3d_debug_4d",
    "vit3d_debug_cp_allgather_kv",
    "vit3d_debug_cp_ulysses",
    "vit3d_debug_ddp",
    "vit3d_debug_fsdp",
    "vit3d_debug_hsdp",
    "vit3d_debug_one_sample",
    "vit3d_debug_pp",
    "vit3d_debug_seed_checkpoint",
    "vit3d_debug_tp",
    "vit3d_scaling",
]


def vit3d(
    *,
    flavor: str | ViTFlavor,
    volume_shape: tuple[int, int, int],
    patch_size: int,
    parallelism: ParallelismConfig,
    samples_per_microbatch: int = 1,
    in_channels: int = 1,
    cp_backend: CPBackend = "ulysses",
    steps: int = 50,
    lr: float = 3e-4,
    activation_remat: Literal["none", "default", "full"] = "default",
    dataloader: VolumeDataLoader.Config | None = None,
) -> Trainer.Config:
    """Assemble a full trainer config for one problem size and parallelism."""
    model = build_model_config(
        flavor,
        volume_shape=volume_shape,
        patch_size=patch_size,
        in_channels=in_channels,
        parallelism=parallelism,
        cp_backend=cp_backend,
    )
    seq_len = model.num_tokens_per_sample
    if dataloader is None:
        dataloader = VolumeDataLoader.Config(
            volume_shape=volume_shape,
            patch_size=patch_size,
            in_channels=in_channels,
        )
    remat = {
        "none": None,
        "default": DefaultActivationRematConfig(),
        "full": FullActivationRematConfig(),
    }[activation_remat]
    return Trainer.Config(
        model=model,
        tokenizer=NoTokenizer.Config(),
        loss=MSELoss.Config(),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[
                    AdamW.Config(
                        pattern=r".*", lr=lr, fused=bool(_env_int("VIT_ADAM_FUSED", 1))
                    )
                ]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=max(1, steps // 10),
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.1,
            ),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=samples_per_microbatch * seq_len,
            max_context_length=seq_len,
            steps=steps,
            # Input shapes are fixed, but graph capture would also capture the
            # timed host-to-device copy; keep the step eager and portable.
            disable_accelerator_graphs=True,
        ),
        dataloader=dataloader,
        parallelism=parallelism,
        metrics=MetricsProcessor.Config(log_freq=1),
        activation_remat=remat,
        checkpointer=None,
        validator=None,
    )


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _model_flavor() -> ViTFlavor:
    """``VIT_FLAVOR`` with any of VIT_DIM, VIT_LAYERS, VIT_HEAD_DIM, VIT_FFN overridden.

    Heads = dim / head_dim. Changing VIT_DIM without VIT_FFN picks the FFN
    hidden size from ``default_ffn_hidden_dim``.
    """
    base = MODEL_FLAVORS[os.environ.get("VIT_FLAVOR", "large")]
    dim = _env_int("VIT_DIM", base.dim)
    head_dim = _env_int("VIT_HEAD_DIM", base.dim // base.n_heads)
    if dim % head_dim:
        raise ValueError(f"VIT_DIM={dim} is not a multiple of VIT_HEAD_DIM={head_dim}.")
    ffn = base.ffn_hidden_dim if dim == base.dim else default_ffn_hidden_dim(dim)
    return ViTFlavor(
        dim=dim,
        n_layers=_env_int("VIT_LAYERS", base.n_layers),
        n_heads=dim // head_dim,
        ffn_hidden_dim=_env_int("VIT_FFN", ffn),
    )


def _check_shapes(
    flavor: ViTFlavor, tokens: int, parallelism: ParallelismConfig, cp_backend: str
) -> None:
    """Fail at config time, not minutes into a job, on shapes that cannot shard."""
    tp = parallelism.tensor_parallel_degree
    cp = parallelism.context_parallel_degree
    pp = parallelism.pipeline_parallel_degree
    replicate = parallelism.data_parallel_replicate_degree
    shard = parallelism.data_parallel_shard_degree
    world = _env_int("WORLD_SIZE", 0)
    if shard == -1 and world:
        shard = world // (replicate * tp * cp * pp)
    problems = []
    divisor = tp * 2 * cp if cp > 1 else tp
    if tokens % divisor:
        problems.append(
            f"{tokens} tokens per sample must divide by {divisor} (tp * 2 * cp); "
            "change VIT_VOLUME or VIT_PATCH"
        )
    heads_divisor = tp * cp if cp > 1 and cp_backend == "ulysses" else tp
    if flavor.n_heads % heads_divisor:
        problems.append(
            f"{flavor.n_heads} heads must divide by {heads_divisor} "
            "(tp, times cp for Ulysses); change VIT_HEAD_DIM or the layout"
        )
    fsdp = shard * cp
    if flavor.ffn_hidden_dim % tp or (
        fsdp > 1 and (flavor.ffn_hidden_dim // tp) % fsdp
    ):
        problems.append(
            f"FFN hidden {flavor.ffn_hidden_dim} / tp {tp} must divide by the FSDP "
            f"degree dp_shard * cp = {fsdp} (FSDP cannot shard the fused SwiGLU "
            "weight unevenly); set VIT_FFN to a multiple of 768"
        )
    if problems:
        raise ValueError("vit3d_scaling: " + "; ".join(problems) + ".")


def vit3d_scaling() -> Trainer.Config:
    """Benchmark entry point; every knob is a ``VIT_*`` environment variable.

    Problem: VIT_FLAVOR (large), with VIT_DIM, VIT_LAYERS, VIT_HEAD_DIM and
    VIT_FFN overriding its shape; VIT_VOLUME (256, cube edge or ``DxHxW``),
    VIT_PATCH (8), VIT_CHANNELS (1), VIT_SAMPLES_PER_MICROBATCH (1),
    VIT_STEPS (50), VIT_REMAT (default | full | none).

    Profiling: VIT_PROFILE=1 records the last step (after 3 profiler warm-up
    steps) to <output-dir>/profile_traces, one Chrome trace per rank.

    Parallelism (product must equal the world size): VIT_DP_REPLICATE (1;
    -1 = remaining ranks, with VIT_DP_SHARD set), VIT_DP_SHARD (-1 =
    remaining ranks), VIT_TP (1), VIT_SP (1 = sequence
    parallel with TP), VIT_PP (1), VIT_PP_SCHEDULE (1F1B),
    VIT_PP_MICROBATCHES (VIT_PP), VIT_CP (1), VIT_CP_BACKEND (ulysses |
    allgather_kv), VIT_FSDP_RESHARD (default | always | never: keep each
    layer's gathered weights from forward to backward, saving the second
    all-gather), VIT_REDUCE_DTYPE (float32 | bfloat16: gradient
    reduce-scatter precision), VIT_ADAM_FUSED (1 | 0: fused or per-tensor
    AdamW kernels).

    Data: VIT_DATA (hdf5 | synthetic), VIT_DATA_GLOB (required for hdf5),
    VIT_DATA_KEY (volume), VIT_DATA_DTYPE (float32 | bfloat16),
    VIT_NUM_WORKERS (8), VIT_PREFETCH (4), VIT_MEASURE_H2D (1 | 0).

    VIT_SYNTHETIC_POOL (4 volumes per worker, cycled; 0 regenerates each one).
    """
    edges = os.environ.get("VIT_VOLUME", "256").lower().split("x")
    volume_shape = (
        (int(edges[0]),) * 3 if len(edges) == 1 else tuple(int(e) for e in edges)
    )
    patch_size = _env_int("VIT_PATCH", 8)
    in_channels = _env_int("VIT_CHANNELS", 1)
    pp = _env_int("VIT_PP", 1)
    replicate, shard = _env_int("VIT_DP_REPLICATE", 1), _env_int("VIT_DP_SHARD", -1)
    if replicate == -1:  # HSDP over whatever the job has, e.g. one replica per node
        if shard < 1:
            raise ValueError("vit3d_scaling: VIT_DP_REPLICATE=-1 needs VIT_DP_SHARD set")
        others = shard * _env_int("VIT_TP", 1) * _env_int("VIT_CP", 1) * pp
        replicate = max(1, _env_int("WORLD_SIZE", others) // others)
    parallelism = ParallelismConfig(
        data_parallel_replicate_degree=replicate,
        data_parallel_shard_degree=shard,
        tensor_parallel_degree=_env_int("VIT_TP", 1),
        enable_sequence_parallel=bool(_env_int("VIT_SP", 1)),
        pipeline_parallel_degree=pp,
        pipeline_parallel_schedule=os.environ.get("VIT_PP_SCHEDULE", "1F1B"),
        num_pp_microbatches=_env_int("VIT_PP_MICROBATCHES", pp),
        context_parallel_degree=_env_int("VIT_CP", 1),
        fsdp_reshard_after_forward=os.environ.get(  # pyrefly: ignore [bad-argument-type]
            "VIT_FSDP_RESHARD", "default"
        ),
    )
    dataloader = VolumeDataLoader.Config(
        volume_shape=volume_shape,  # pyrefly: ignore [bad-argument-type]
        patch_size=patch_size,
        in_channels=in_channels,
        source=os.environ.get("VIT_DATA", "hdf5"),  # pyrefly: ignore
        path_glob=os.environ.get("VIT_DATA_GLOB", ""),
        dataset_key=os.environ.get("VIT_DATA_KEY", "volume"),
        dtype=os.environ.get("VIT_DATA_DTYPE", "float32"),  # pyrefly: ignore
        num_workers=_env_int("VIT_NUM_WORKERS", 8),
        prefetch_factor=_env_int("VIT_PREFETCH", 4),
        synthetic_pool_size=_env_int("VIT_SYNTHETIC_POOL", 4),
        measure_host_to_device=bool(_env_int("VIT_MEASURE_H2D", 1)),
    )
    flavor = _model_flavor()
    cp_backend = os.environ.get("VIT_CP_BACKEND", "ulysses")
    steps = _env_int("VIT_STEPS", 50)
    tokens = math.prod(e // patch_size for e in volume_shape)
    _check_shapes(flavor, tokens, parallelism, cp_backend)
    patch_dim = in_channels * patch_size**3
    d, f = flavor.dim, flavor.ffn_hidden_dim
    nparams = flavor.n_layers * (4 * d * d + 3 * d * f + 2 * d) + 2 * patch_dim * d
    # tools/summarize_run.py reads this line for the figure of merit.
    logger.info(
        f"vit3d model: dim={d} layers={flavor.n_layers} heads={flavor.n_heads} "
        f"head_dim={d // flavor.n_heads} ffn={f} tokens={tokens} "
        f"patch_dim={patch_dim} params={nparams / 1e6:.1f}M"
    )
    config = vit3d(
        flavor=flavor,
        volume_shape=volume_shape,  # pyrefly: ignore [bad-argument-type]
        patch_size=patch_size,
        in_channels=in_channels,
        parallelism=parallelism,
        samples_per_microbatch=_env_int("VIT_SAMPLES_PER_MICROBATCH", 1),
        cp_backend=cp_backend,  # pyrefly: ignore [bad-argument-type]
        steps=steps,
        activation_remat=os.environ.get("VIT_REMAT", "default"),  # pyrefly: ignore
        dataloader=dataloader,
    )
    config.training = replace(  # pyrefly: ignore [bad-argument-type]
        config.training,
        mixed_precision_reduce=os.environ.get("VIT_REDUCE_DTYPE", "float32"),
    )
    if _env_int("VIT_PROFILE", 0):
        if steps < 5:
            raise ValueError("VIT_PROFILE needs VIT_STEPS >= 5.")
        # The schedule waits steps - 4, warms up 3 and records the last step.
        config.profiler = Profiler.Config(
            enable_profiling=True,
            save_traces_folder="profile_traces",
            profile_freq=steps,
            profiler_warmup=3,
            profiler_active=1,
            profiler_repeat=1,
        )
    return config


# ---------------------------------------------------------------------------
# Functional-test recipes: 16^3 volumes, 4^3 patches -> 64 tokens of 64 voxels.
# ---------------------------------------------------------------------------

_DEBUG_VOLUME = (16, 16, 16)
_DEBUG_PATCH = 4


def vit3d_debug(
    parallelism: ParallelismConfig | None = None,
    *,
    cp_backend: CPBackend = "ulysses",
    samples_per_microbatch: int = 2,
) -> Trainer.Config:
    """Single-rank baseline that the parallel variants must match."""
    if parallelism is None:
        parallelism = ParallelismConfig()
    config = vit3d(
        flavor="debugmodel",
        volume_shape=_DEBUG_VOLUME,
        patch_size=_DEBUG_PATCH,
        parallelism=parallelism,
        samples_per_microbatch=samples_per_microbatch,
        cp_backend=cp_backend,
        steps=10,
        lr=1e-3,
        dataloader=VolumeDataLoader.Config(
            volume_shape=_DEBUG_VOLUME,
            patch_size=_DEBUG_PATCH,
            source="synthetic",
            num_synthetic_samples=256,
            num_workers=0,
            shuffle=False,
        ),
    )
    # Comparable losses across parallel layouts need a fixed seed,
    # deterministic kernels, fp32 everywhere and identical initial weights:
    # sharded layouts initialize each shard separately, so every run loads the
    # seed checkpoint written by ``vit3d_debug_seed_checkpoint``.
    config.debug = DebugConfig(seed=42, deterministic=True)
    config.training = replace(config.training, mixed_precision_param="float32")
    seed_checkpoint = os.environ.get("VIT_SEED_CHECKPOINT")
    if seed_checkpoint:
        config.checkpointer = CheckpointManager.Config(
            initial_load_path=seed_checkpoint, load_only=True
        )
    return config


def vit3d_debug_seed_checkpoint() -> Trainer.Config:
    """Write the debug model's initial weights to ``<output-dir>/checkpoint``."""
    config = vit3d_debug()
    config.checkpointer = CheckpointManager.Config()
    config.create_seed_checkpoint = True
    return config


# Each variant below sees the same two samples per optimizer step as
# ``vit3d_debug`` (data-parallel variants split them across ranks), so all of
# them must reproduce its loss curve.


def vit3d_debug_one_sample() -> Trainer.Config:
    """Baseline for all-gather K/V CP, which needs one sample per microbatch."""
    return vit3d_debug(samples_per_microbatch=1)


def vit3d_debug_fsdp() -> Trainer.Config:
    """FSDP2: all-gather params, reduce-scatter grads (run on 2 ranks)."""
    return vit3d_debug(
        ParallelismConfig(data_parallel_shard_degree=2), samples_per_microbatch=1
    )


def vit3d_debug_ddp() -> Trainer.Config:
    """DDP: gradient all-reduce only (run on 2 ranks)."""
    return vit3d_debug(
        ParallelismConfig(data_parallel_replicate_degree=2, data_parallel_shard_degree=1),
        samples_per_microbatch=1,
    )


def vit3d_debug_hsdp() -> Trainer.Config:
    """HSDP: shard inside a group, all-reduce across groups (run on 4 ranks).

    Four DP ranks see four samples per step; compare with
    ``vit3d_debug(samples_per_microbatch=4)``.
    """
    return vit3d_debug(
        ParallelismConfig(data_parallel_replicate_degree=2, data_parallel_shard_degree=2),
        samples_per_microbatch=1,
    )


def vit3d_debug_tp() -> Trainer.Config:
    """TP + sequence parallel: activation all-gather/reduce-scatter (2 ranks)."""
    return vit3d_debug(
        ParallelismConfig(tensor_parallel_degree=2, data_parallel_shard_degree=1)
    )


def vit3d_debug_pp() -> Trainer.Config:
    """Pipeline parallel: point-to-point activations (run on 2 ranks)."""
    return vit3d_debug(
        ParallelismConfig(
            pipeline_parallel_degree=2,
            pipeline_parallel_schedule="1F1B",
            num_pp_microbatches=2,
            data_parallel_shard_degree=1,
        ),
        samples_per_microbatch=1,
    )


def vit3d_debug_cp_ulysses() -> Trainer.Config:
    """Ulysses CP: all-to-all tokens <-> heads (run on 2 ranks)."""
    return vit3d_debug(
        ParallelismConfig(context_parallel_degree=2, data_parallel_shard_degree=1),
        cp_backend="ulysses",
    )


def vit3d_debug_cp_allgather_kv() -> Trainer.Config:
    """All-gather K/V CP: K/V all-gather, dK/dV reduce-scatter (2 ranks)."""
    return vit3d_debug(
        ParallelismConfig(context_parallel_degree=2, data_parallel_shard_degree=1),
        cp_backend="allgather_kv",
        samples_per_microbatch=1,
    )


def vit3d_debug_4d() -> Trainer.Config:
    """FSDP x CP(Ulysses) x TP on 8 ranks: 2 x 2 x 2."""
    return vit3d_debug(
        ParallelismConfig(
            data_parallel_shard_degree=2,
            context_parallel_degree=2,
            tensor_parallel_degree=2,
        ),
        cp_backend="ulysses",
        samples_per_microbatch=1,
    )
