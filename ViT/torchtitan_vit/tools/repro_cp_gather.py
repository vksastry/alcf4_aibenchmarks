"""The collectives of context parallelism across nodes, one at a time, checked.

In the scaling runs every case with CP across nodes hung inside step 1, with
both backends (all-gather K/V and Ulysses), while plain FSDP over the same 4
nodes ran (outputs/p0_4n, 2026-12-17). CP 12 inside one node works. CP issues
its collectives through functional collectives (torch.distributed.
_functional_collectives, via spmd_types), FSDP through c10d; and FSDP's
prefetch all-gather can be in flight on another process group of the same
ranks while CP gathers K/V. This script runs each of those patterns alone,
on all ranks, at K/V sizes of the ViT runs, and checks the data:

  funcol_ag    funcol.all_gather_tensor (CP all-gather K/V, forward)
  funcol_rs    funcol.reduce_scatter_tensor (its backward)
  funcol_a2a   funcol.all_to_all_single (Ulysses)
  c10d_ag      dist.all_gather_into_tensor (FSDP all-gather)
  overlap      c10d all-gather on group A in flight (async, on a side stream
               as FSDP does) while funcol all-gather runs on group B, same ranks

Run on 2 nodes (on 1 node as a control):

  VIT_CMD=tools/repro_cp_gather.py scripts/aurora_run.sh 12

Each test prints "start" then ok / WRONG / the exception; a test that hangs
for HANG_S (120 s) dumps every rank's Python stack and exits, so the last
"start" line names it. TESTS (comma-separated, order kept) and SIZES (bytes
per rank) override the defaults.
"""

import faulthandler
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol

rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
local = int(os.environ["LOCAL_RANK"])
device = torch.device("xpu", local)
torch.xpu.set_device(device)
dist.init_process_group("xccl", rank=rank, world_size=world, device_id=device)
group_a = dist.new_group(list(range(world)))
group_b = dist.new_group(list(range(world)))
HANG_S = int(os.environ.get("HANG_S", "120"))
DTYPE = torch.bfloat16
# 651M CP 48: 512 tokens x 24 heads x 64 x 2 B = 1.5 MiB per rank; 65B TP 12
# x CP 4 at 9,216 tokens: 2304 x 6 x 128 x 2 B = 3.4 MiB.
SIZES = [int(s) for s in os.environ.get("SIZES", "65536,1572864,3538944,16777216").split(",")]
TESTS = os.environ.get("TESTS", "c10d_ag,funcol_ag,funcol_rs,funcol_a2a,overlap").split(",")


def say(msg):
    if rank == 0:
        print(msg, flush=True)


def gathered_ok(out, n):
    want = torch.arange(world, device=device, dtype=DTYPE).repeat_interleave(n)
    return torch.equal(out, want)


def report(name, nbytes, ok):
    flag = torch.tensor([0 if ok else 1], device=device)
    dist.all_reduce(flag)
    say(f"{name:11s} {nbytes:>10d} B/rank  {'ok' if flag.item() == 0 else f'WRONG on {flag.item()} ranks'}")


def test(name, nbytes):
    n = nbytes // 2
    mine = torch.full((n,), float(rank), device=device, dtype=DTYPE)
    if name == "c10d_ag":
        out = torch.empty(n * world, device=device, dtype=DTYPE)
        dist.all_gather_into_tensor(out, mine, group=group_a)
        return gathered_ok(out, n)
    if name == "funcol_ag":
        out = funcol.wait_tensor(funcol.all_gather_tensor(mine, 0, group_b))
        return gathered_ok(out, n)
    if name == "funcol_rs":
        ones = torch.ones(n * world, device=device, dtype=torch.float32)
        out = funcol.wait_tensor(funcol.reduce_scatter_tensor(ones, "sum", 0, group_b))
        return bool((out == world).all())
    if name == "funcol_a2a":
        x = torch.full((n * world,), float(rank), device=device, dtype=DTYPE)
        out = funcol.wait_tensor(funcol.all_to_all_single(x, None, None, group_b))
        want = torch.arange(world, device=device, dtype=DTYPE).repeat_interleave(x.numel() // world)
        return torch.equal(out, want)
    if name == "overlap":
        side = torch.xpu.Stream()
        big = torch.full((4 * n,), float(rank), device=device, dtype=DTYPE)
        out_a = torch.empty(4 * n * world, device=device, dtype=DTYPE)
        side.wait_stream(torch.xpu.current_stream())
        with torch.xpu.stream(side):
            work = dist.all_gather_into_tensor(out_a, big, group=group_a, async_op=True)
        out_b = funcol.wait_tensor(funcol.all_gather_tensor(mine, 0, group_b))
        work.wait()
        torch.xpu.current_stream().wait_stream(side)
        return gathered_ok(out_b, n) and gathered_ok(out_a, 4 * n)
    raise ValueError(f"unknown test {name}")


say(f"{world} ranks, {dist.get_world_size()} in the world group, tests {TESTS}, sizes {SIZES}")
for name in TESTS:
    for nbytes in SIZES:
        say(f"start {name} {nbytes}")
        faulthandler.dump_traceback_later(HANG_S, exit=True, file=sys.stderr)
        try:
            ok = test(name, nbytes)
            torch.xpu.synchronize()
        except Exception as e:  # noqa: BLE001
            say(f"{name:11s} {nbytes:>10d} B/rank  {type(e).__name__}: {e}")
            ok = False
        faulthandler.cancel_dump_traceback_later()
        report(name, nbytes, ok)
        time.sleep(0.5)
say("done")
dist.destroy_process_group()
