"""All-gather sizes around oneCCL's small-kernel thread limit, with a check.

oneCCL's allgatherv small kernel (allgatherv_small_sycl_impl.hpp) uses
16-byte vectors for 1-byte types up to 64 KiB per rank, i.e. up to 4096 GPU
threads, but refuses more than a tile has (3584 on PVC): "sycl threads : 3840
> hw threads : 3584 is not allowed in allgatherv small for count :61440".
PyTorch's XCCL backend ignores the error returned by onecclGroupEnd, so the
collective silently leaves the output unwritten. This script gathers each
dtype at sizes around that limit, plainly and coalesced (as FSDP does), and
checks the result. One node is enough:

  VIT_CMD=tools/repro_allgather.py scripts/aurora_run.sh 12

Prints one line per (mode, dtype, bytes per rank): ok, WRONG (no error but
wrong data) or the exception. SIZES (bytes per rank, comma-separated) and
DTYPES override the lists below.

Result (1 node, 12 tiles, 2026-12-15): uint8 at 57,360-65,536 B per rank
gives wrong data and no error, plainly on all 12 ranks and coalesced on one;
57,344 and 65,552 B are fine; bfloat16 and float32 are fine at every size.
"""

import os

import torch
import torch.distributed as dist

rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
local = int(os.environ["LOCAL_RANK"])
device = torch.device("xpu", local)
torch.xpu.set_device(device)
dist.init_process_group("xccl", rank=rank, world_size=world, device_id=device)

DTYPES = {"uint8": torch.uint8, "int8": torch.int8, "bfloat16": torch.bfloat16,
          "float32": torch.float32}
sizes = [int(s) for s in os.environ.get(
    "SIZES", "2048,32768,57344,57360,61440,65536,65552,131072").split(",")]
dtypes = os.environ.get("DTYPES", "uint8,bfloat16,float32").split(",")


def gather(out, x, coalesced):
    if not coalesced:
        dist.all_gather_into_tensor(out, x)
        return
    with dist._coalescing_manager(device=device, async_ops=True) as cm:
        dist.all_gather_into_tensor(out, x)
    cm.wait()


for coalesced in (False, True):
    mode = "coalesced" if coalesced else "plain"
    for name in dtypes:
        dt = DTYPES[name]
        for nbytes in sizes:
            n = nbytes // torch.empty((), dtype=dt).element_size()
            x = torch.full((n,), rank % 100 + 1, dtype=dt, device=device)
            out = torch.zeros(n * world, dtype=dt, device=device)
            try:
                gather(out, x, coalesced)
                torch.xpu.synchronize()
                want = (torch.arange(world, device=device) % 100 + 1).repeat_interleave(n)
                result = "ok" if torch.equal(out, want.to(dt)) else "WRONG (no error, wrong data)"
            except Exception as e:  # noqa: BLE001 - report whatever the backend raises
                result = f"exception {type(e).__name__}: {str(e).splitlines()[0][:120]}"
            # Rank 0 reports; a wrong result on any rank counts.
            bad = torch.tensor([0 if result == "ok" else 1], device=device)
            dist.all_reduce(bad)
            if rank == 0:
                print(f"{mode:9s} {name:8s} {nbytes:7d} B/rank  {result}"
                      f"{'' if bad.item() == 0 else f'  [{bad.item()} ranks not ok]'}", flush=True)

dist.destroy_process_group()
