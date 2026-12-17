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

OP=reduce_scatter checks reduce-scatter instead (input all ones, so each
output element must equal the rank count; SIZES is then the output bytes per
rank), e.g. FSDP's gradient exchange in bf16 at the 65B sizes, on 2 nodes:

  VIT_CMD=tools/repro_allgather.py OP=reduce_scatter DTYPES=bfloat16,float32 \
    SIZES=2048,1048576,16777216,67108864,134217728 scripts/aurora_run.sh 12

MODES (plain,coalesced) picks which of the two to run.

Result (2 nodes, 24 tiles, 2026-12-17, OP=reduce_scatter): plain is fine for
bfloat16 and float32 up to 128 MiB per rank. Coalesced bfloat16 (one
onecclReduceScatter inside onecclGroupStart/End, as XCCL's
reduce_scatter_tensor_coalesced does) is fine at 1 MiB; at 4 and 8 MiB every
element on all 24 ranks is 13 instead of 24, at 16 MiB 7.3 of 8.4 M elements,
still wrong 5 s later, no error. 13 = 12 + 1: this node's 12 contributions
plus one un-reduced value from the other node. At 64 MiB oneCCL prints
"atl_mpi.cpp:565 check: condition !req.is_completed failed / request is
already completed" and hangs. Coalesced float32 is wrong too: fine at 1 MiB,
at 4 MiB half the elements are 13 on 15 of 24 ranks. So it is size, not dtype.
Threshold (2 nodes, both dtypes): 1 MiB per rank (24 MiB input) is fine,
1.5 MiB is wrong. At 1.5-2 MiB the result is 13 (one node's sum + one raw
value); at 3-4 MiB it is 2 (one raw value from each node). CCL_OP_SYNC=1
does not help (13 at 4 and 16 MiB, no hang at 16 MiB). CCL_OP_SYNC=0
CCL_OP_SYCL_SERIALIZE=1 moves the bf16 threshold up (4 MiB ok, 16 MiB gives
2) but fp32 is still wrong at 4 MiB. FSDP2 training is not affected: it calls
dist.reduce_scatter_single, which XCCL issues without a oneCCL group (the
plain path, fine at every size).

Result (1 node, 12 tiles, 2026-12-15): uint8 at 57,360-65,536 B per rank
gives wrong data and no error, plainly on all 12 ranks and coalesced on one;
57,344 and 65,552 B are fine; bfloat16 and float32 are fine at every size.
"""

import os
import time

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
op = os.environ.get("OP", "all_gather")


LATE_S = float(os.environ.get("LATE_S", "5"))


def describe(out, want):
    """WRONG plus how much and what was found, e.g. zeros = never written."""
    bad = out != want
    vals = torch.unique(out[bad].float())[:4].tolist()
    return (f"WRONG (no error) {bad.sum().item()}/{out.numel()} elements, "
            f"first at {bad.nonzero()[0].item()}, values {vals} want {want[0].item():g}")


def collective(out, x):
    if op == "all_gather":
        dist.all_gather_into_tensor(out, x)
    else:
        dist.reduce_scatter_tensor(out, x)


def run(out, x, coalesced):
    if not coalesced:
        collective(out, x)
        return
    with dist._coalescing_manager(device=device, async_ops=True) as cm:
        collective(out, x)
    cm.wait()


for mode in os.environ.get("MODES", "plain,coalesced").split(","):
    coalesced = mode == "coalesced"
    for name in dtypes:
        dt = DTYPES[name]
        for nbytes in sizes:
            n = nbytes // torch.empty((), dtype=dt).element_size()
            if op == "all_gather":
                x = torch.full((n,), rank % 100 + 1, dtype=dt, device=device)
                out = torch.zeros(n * world, dtype=dt, device=device)
                want = (torch.arange(world, device=device) % 100 + 1).repeat_interleave(n).to(dt)
            else:
                x = torch.ones(n * world, dtype=dt, device=device)
                out = torch.zeros(n, dtype=dt, device=device)
                want = torch.full((n,), world, dtype=dt, device=device)
            try:
                run(out, x, coalesced)
                torch.xpu.synchronize()
                result = "ok" if torch.equal(out, want) else describe(out, want)
                if result != "ok":
                    # Was the data only late (wait() returned before the
                    # collective finished) or really wrong? Look again later.
                    time.sleep(LATE_S)
                    torch.xpu.synchronize()
                    result += (f"; correct after {LATE_S:g} s (wait returned early)"
                               if torch.equal(out, want) else f"; still wrong after {LATE_S:g} s")
            except Exception as e:  # noqa: BLE001 - report whatever the backend raises
                result = f"exception {type(e).__name__}: {str(e).splitlines()[0][:120]}"
            # Rank 0 reports; a wrong result on any rank counts.
            bad = torch.tensor([0 if result == "ok" else 1], device=device)
            dist.all_reduce(bad)
            if rank == 0:
                print(f"{op} {mode:9s} {name:8s} {nbytes:10d} B/rank  {result}"
                      f"{'' if bad.item() == 0 else f'  [{bad.item()} ranks not ok]'}", flush=True)

dist.destroy_process_group()
