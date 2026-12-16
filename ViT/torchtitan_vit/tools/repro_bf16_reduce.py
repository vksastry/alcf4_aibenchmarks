"""FSDP2 with bf16 gradient reduction and AdamW, outside TorchTitan.

The 65B runs with VIT_REDUCE_DTYPE=bfloat16 abort after the first backward,
with the fused and the per-tensor AdamW. This script does the same training
step on a small MLP (fp32 parameters, bf16 compute, gradients reduced in
REDUCE) and prints after each stage, so the last line shows where it died:

  VIT_CMD=tools/repro_bf16_reduce.py scripts/aurora_run.sh 12

Environment: REDUCE (bfloat16; float32 is the working reference), FUSED (1),
FOREACH (0; used when FUSED=0), CLIP (1: clip the gradient norm, as
TorchTitan does), DIM (4096), LAYERS (4), STEPS (3).

Result (1 node, 2026-12-15): runs with bf16 and fp32 reduction, fused AdamW;
FSDP2 hands the optimizer fp32 gradients either way. TorchTitan's base model
on one node (FSDP 12, configs/sweeps/debug.txt) also runs with bf16.
"""

import os

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
local = int(os.environ["LOCAL_RANK"])
device = torch.device("xpu", local)
torch.xpu.set_device(device)
dist.init_process_group("xccl", rank=rank, world_size=world, device_id=device)
mesh = init_device_mesh("xpu", (world,))

env = os.environ.get
reduce_dtype = getattr(torch, env("REDUCE", "bfloat16"))
fused, foreach, clip = env("FUSED", "1") == "1", env("FOREACH", "0") == "1", env("CLIP", "1") == "1"
dim, layers, steps = int(env("DIM", "4096")), int(env("LAYERS", "4")), int(env("STEPS", "3"))


def say(msg):
    if rank == 0:
        print(msg, flush=True)


say(f"torch {torch.__version__}, {world} ranks, reduce {reduce_dtype}, fused {fused}, "
    f"foreach {foreach}, clip {clip}")
mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=reduce_dtype)
torch.manual_seed(0)
model = nn.Sequential(*[nn.Sequential(nn.Linear(dim, dim), nn.GELU()) for _ in range(layers)]).to(device)
for block in model:
    fully_shard(block, mesh=mesh, mp_policy=mp)
fully_shard(model, mesh=mesh, mp_policy=mp)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=fused or None,
                        foreach=None if fused else foreach)

for step in range(steps):
    x = torch.randn(8, dim, device=device)
    loss = model(x).float().pow(2).mean()
    loss.backward()
    torch.xpu.synchronize()
    say(f"step {step}: backward done, loss {loss.item():.4f}")
    if step == 0:
        p = next(model.parameters())
        g = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
        say(f"  param {p.dtype} {tuple(p.to_local().shape)}, grad {g.dtype} {tuple(g.shape)} "
            f"stride {g.stride()} contiguous {g.is_contiguous()} {g.device}")
    if clip:
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.xpu.synchronize()
        say(f"step {step}: clip done, norm {norm.full_tensor().item() if hasattr(norm, 'full_tensor') else norm.item():.4f}")
    opt.step()
    torch.xpu.synchronize()
    say(f"step {step}: optimizer done")
    opt.zero_grad()

say("finished")
dist.destroy_process_group()
