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

One tile, one mode per run:
  VIT_CMD=tools/repro_oom.py MODE=sdpa FREE_GIB=4 scripts/aurora_run.sh 1
"""

import os
import traceback

import torch
import torch.nn.functional as F

device = torch.device("xpu", int(os.environ.get("LOCAL_RANK", 0)))
torch.xpu.set_device(device)
mode, free_gib = os.environ.get("MODE", "alloc"), float(os.environ.get("FREE_GIB", "4"))
GiB = 1 << 30


def free_now():
    return torch.xpu.mem_get_info(device)[0] / GiB


print(f"torch {torch.__version__}, mode {mode}; free {free_now():.1f} GiB of "
      f"{torch.xpu.mem_get_info(device)[1] / GiB:.1f}", flush=True)
hold = []
while free_now() - 1 > free_gib:  # fill in 1 GiB blocks down to FREE_GIB
    hold.append(torch.empty(GiB, dtype=torch.uint8, device=device))
torch.xpu.synchronize()
print(f"filled: {len(hold)} GiB held, {free_now():.1f} GiB free", flush=True)

try:
    if mode == "alloc":
        while True:
            hold.append(torch.empty(256 << 20, dtype=torch.uint8, device=device))
    elif mode == "matmul":
        n = int((free_gib * 2 * GiB / 2) ** 0.5) + 1024  # output alone ~2x what is free
        a = torch.randn(n, 1024, device=device, dtype=torch.bfloat16)
        out = a @ a.t()
    elif mode == "sdpa":
        q, k, v = (torch.randn(1, 6, 110592, 128, device=device, dtype=torch.bfloat16,
                               requires_grad=True) for _ in range(3))
        out = F.scaled_dot_product_attention(q, k, v)
        out.sum().backward()
    else:
        raise SystemExit(f"unknown MODE {mode}")
    torch.xpu.synchronize()
    print(f"{mode}: finished without error ({free_now():.1f} GiB free)", flush=True)
except Exception as e:  # noqa: BLE001 - the point is which error comes back
    print(f"{mode}: clean error {type(e).__name__}: {str(e).splitlines()[0][:200]}", flush=True)
    traceback.print_exc(limit=2)
