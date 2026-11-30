"""Runtime adjustments for communication backends TorchTitan does not handle yet.

Imported by ``vit3d.recipes``, so it applies before the trainer starts. Each
adjustment patches TorchTitan at run time only when the backend needs it;
TorchTitan's source is not modified.

Pipeline P2P groups: for PP > 1, TorchTitan's ``init_distributed`` turns on
``torch.distributed.config.pipeline_per_edge_p2p``, which gives every
directed stage-to-stage edge its own communicator created with
``split_group``. XCCL (Intel GPUs) does not support ``split_group``, and the
schedule fails with "Pipeline P2P edge groups require backend 'xccl' to
support split_group". When the backend cannot split, the flag is turned back
off and all P2P ops use the pipeline group, which is PyTorch's default. The
per-edge groups only fix the ordering needed for CUDA graph replay, which
this benchmark disables.

Collective tracing: ``VIT_TRACE_COLLECTIVES=1`` logs each eager collective
(op, group, tensor sizes) before it is issued, to find the call a crash is in.
"""

import functools
import logging
import os

import torch
import torch.distributed as dist
import torch.distributed.config as dist_config

from torchtitan.distributed import utils as dist_utils

logger = logging.getLogger(__name__)


def _backend_supports_splitting() -> bool:
    device_type = torch.accelerator.current_accelerator(check_available=True)
    if device_type is None:
        return True
    group = dist.distributed_c10d._get_default_group()
    try:
        return group._get_backend(torch.device(device_type.type)).supports_splitting
    except RuntimeError:
        return True


def _patch_pipeline_p2p() -> None:
    init_distributed = dist_utils.init_distributed
    if getattr(init_distributed, "_vit3d_patched", False):
        return

    @functools.wraps(init_distributed)
    def wrapper(*args, **kwargs):
        topology = init_distributed(*args, **kwargs)
        if (
            getattr(dist_config, "pipeline_per_edge_p2p", False)
            and dist.is_initialized()
            and not _backend_supports_splitting()
        ):
            dist_config.pipeline_per_edge_p2p = False
            logger.info(
                "vit3d: backend cannot split_group; pipeline P2P uses the "
                "pipeline process group instead of per-edge groups"
            )
        return topology

    wrapper._vit3d_patched = True  # pyrefly: ignore [missing-attribute]
    dist_utils.init_distributed = wrapper


_patch_pipeline_p2p()
