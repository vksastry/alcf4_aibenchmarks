"""Does running out of tile memory give an error, or a GPU page fault?

ViT runs that exceed tile memory die with "Segmentation fault from GPU ...
NotPresent ... Write" instead of an out-of-memory error. If PyTorch's own
allocator runs out it should raise torch.OutOfMemoryError; a page fault means
a library allocated device memory outside it, got nothing, and wrote anyway.
Each MODE fills the tile until FREE_GIB is left, then does one thing:

  alloc   keep allocating 256 MiB blocks (PyTorch's allocator only)
  matmul  a bf16 matmul whose output does not fit
  sdpa    attention forward + backward at the ViT shape (6 heads x 110,592
          tokens, head_dim 128), whose kernels may need scratch memory
  ccl     oneCCL all-gather and reduce-scatter (its buffers are its own, not
          PyTorch's); every rank of the job. The tensors are allocated before
          the fill, so only oneCCL's own memory can run short. WARM=1 runs
          the collectives once before the fill (communicator set up first).

One mode per run; alloc/matmul/sdpa on one tile, ccl on a node:
  VIT_CMD=tools/repro_oom.py MODE=sdpa FREE_GIB=4 scripts/aurora_run.sh 1
  VIT_CMD=tools/repro_oom.py MODE=ccl FREE_GIB=0.2 scripts/aurora_run.sh 12

Single tile (2026-12-15): alloc, matmul and sdpa all raise OutOfMemoryError.
"""

import os
import traceback

import torch
import torch.distributed as dist
import torch.nn.functional as F

device = torch.device("xpu", int(os.environ.get("LOCAL_RANK", 0)))
torch.xpu.set_device(device)
mode, free_gib = os.environ.get("MODE", "alloc"), float(os.environ.get("FREE_GIB", "4"))
GiB = 1 << 30


def free_now():
    return torch.xpu.mem_get_info(device)[0] / GiB


rank = int(os.environ.get("RANK", 0))
say = print if rank == 0 else (lambda *a, **k: None)
say(f"torch {torch.__version__}, mode {mode}; free {free_now():.1f} GiB of "
    f"{torch.xpu.mem_get_info(device)[1] / GiB:.1f}", flush=True)

if mode == "ccl":
    world = int(os.environ["WORLD_SIZE"])
    dist.init_process_group("xccl", rank=rank, world_size=world, device_id=device)
    per_rank = 128 << 20  # bf16 elements: 256 MiB in, 3 GiB gathered on 12 ranks
    x = torch.ones(per_rank, dtype=torch.bfloat16, device=device)
    gathered = torch.empty(per_rank * world, dtype=torch.bfloat16, device=device)
    shard = torch.empty(per_rank, dtype=torch.bfloat16, device=device)

    def collectives():
        dist.all_gather_into_tensor(gathered, x)
        dist.reduce_scatter_tensor(shard, gathered)
        torch.xpu.synchronize()

    if os.environ.get("WARM", "0") == "1":
        collectives()
        say("warm-up collectives done", flush=True)

hold = []
for block, margin in ((GiB, 1.0), (64 << 20, 1 / 16)):  # fill down to FREE_GIB
    while free_now() - margin > free_gib:
        hold.append(torch.empty(block, dtype=torch.uint8, device=device))
torch.xpu.synchronize()
say(f"filled: {sum(h.numel() for h in hold) / GiB:.2f} GiB held, {free_now():.2f} GiB free", flush=True)

try:
    if mode == "alloc":
        while True:
            hold.append(torch.empty(256 << 20, dtype=torch.uint8, device=device))
    elif mode == "matmul":
        n = int((free_gib * 2 * GiB / 2) ** 0.5) + 1024  # output alone ~2x what is free
        a = torch.randn(n, 1024, device=device, dtype=torch.bfloat16)
        out = a @ a.t()
    elif mode == "ccl":
        for i in range(3):
            collectives()
        ok = torch.equal(shard, torch.full_like(shard, world))
        say(f"ccl: data {'ok' if ok else 'WRONG'}", flush=True)
    elif mode == "sdpa":
        q, k, v = (torch.randn(1, 6, 110592, 128, device=device, dtype=torch.bfloat16,
                               requires_grad=True) for _ in range(3))
        out = F.scaled_dot_product_attention(q, k, v)
        out.sum().backward()
    else:
        raise SystemExit(f"unknown MODE {mode}")
    torch.xpu.synchronize()
    say(f"{mode}: finished without error ({free_now():.2f} GiB free)", flush=True)
except Exception as e:  # noqa: BLE001 - the point is which error comes back
    print(f"rank {rank} {mode}: clean error {type(e).__name__}: {str(e).splitlines()[0][:200]}", flush=True)
    traceback.print_exc(limit=2)
