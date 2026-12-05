"""Break down the device time of one profiled step by kernel category.

    python tools/trace_summary.py <run>/profile_traces/iteration_*/rank0_trace.json [--top 20]
    python tools/trace_summary.py <trace> --where     # who issues the copies, where the GPU waits

Reads a PyTorch profiler Chrome trace (``VIT_PROFILE=1`` writes one per rank)
and sums device-kernel time per category, matched on kernel names:

- attention_fwd / attention_bwd: SDPA kernels (SYCL-TLA flash attention on XPU)
- gemm: matrix multiplies (oneDNN on XPU)
- comm: collectives (oneCCL on XPU)
- elementwise: torch-xpu-ops SYCL kernels and Triton kernels (norms, RoPE, SwiGLU, optimizer)
- memcpy: copies and fills
- other: anything unmatched (see --top)

Kernels on different queues overlap (communication with compute), so the
categories can add up to more than ``step_ms``, the wall time of the step.
The timeline of the same kernels gives how much of the step is covered:

- busy: time with any device kernel running
- comm_exposed: time with only communication running (not hidden by compute)
- idle: step wall time with no kernel running (host, launch or sync gaps)

``--where`` adds three sections:

- copies by caller: each host-device copy traced back (by its correlation id)
  to the CPU thread and Python/ATen operation that issued it. Copies issued
  by a library thread with no PyTorch operation around them (oneCCL's own
  threads) show as "(no PyTorch op)".
- GPU idle by CPU activity: every gap in which no device kernel runs, charged
  to what the main CPU thread was doing at that moment (launching, waiting
  on a collective, a host synchronisation, the optimizer, ...).
- CPU blocked on the device: time the main thread spends inside runtime
  calls (synchronize, wait, copy), i.e. the CPU waiting for the GPU.

Standard library only.
"""

import argparse
import gzip
import json
import re
from collections import defaultdict

CATEGORIES = [
    ("attention_bwd", re.compile(r"MhaBackward|MhaDotDoO|MhdConvertDq|flash\w*b(ack)?w(ar)?d|fmha\w*bwd", re.I)),
    ("attention_fwd", re.compile(r"FMHA|Mha|flash|fmha|sdpa|attention", re.I)),
    ("comm", re.compile(r"ccl|all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|broadcast|send|recv", re.I)),
    ("gemm", re.compile(r"gemm|matmul|onednn|dnnl|systolic|conv", re.I)),
    ("elementwise", re.compile(r"at::native|triton|Elementwise|Reduce|Kernel_", re.I)),
]
DEVICE_CATS = ("kernel", "gpu_memcpy", "gpu_memset", "gpu_op")


def _load(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        data = json.load(f)
    return data["traceEvents"] if isinstance(data, dict) else data


def categorize(name, cat):
    if cat in ("gpu_memcpy", "gpu_memset") or "memcpy" in name.lower() or "memset" in name.lower():
        return "memcpy"
    for label, pattern in CATEGORIES:
        if pattern.search(name):
            return label
    return "other"


def _covered_ms(intervals):
    """Length of the union of (start, end) intervals, in ms (input in us)."""
    total, end = 0.0, None
    for start, stop in sorted(intervals):
        if end is None or start > end:
            total += stop - start
            end = stop
        elif stop > end:
            total += stop - end
            end = stop
    return total / 1e3


def breakdown(path):
    """Return ({category: ms}, step_ms, [(ms, count, kernel name)], {timeline: ms})."""
    by_cat = defaultdict(float)
    by_kernel = defaultdict(lambda: [0.0, 0])
    step_ms = None
    compute, comm = [], []
    for event in _load(path):
        if event.get("ph") != "X":
            continue
        name, cat = event.get("name", ""), str(event.get("cat", "")).lower()
        dur_ms = float(event.get("dur", 0)) / 1e3
        if name.startswith("ProfilerStep#"):
            step_ms = max(step_ms or 0.0, dur_ms)
        elif cat in DEVICE_CATS:
            label = categorize(name, cat)
            by_cat[label] += dur_ms
            by_kernel[name][0] += dur_ms
            by_kernel[name][1] += 1
            start = float(event.get("ts", 0))
            (comm if label == "comm" else compute).append((start, start + dur_ms * 1e3))
    kernels = sorted(((ms, n, name) for name, (ms, n) in by_kernel.items()), reverse=True)
    busy = _covered_ms(compute + comm)
    timeline = {"busy": busy, "comm_exposed": busy - _covered_ms(compute)}
    if step_ms:
        timeline["idle"] = max(0.0, step_ms - busy)
    return dict(by_cat), step_ms, kernels, timeline


RUNTIME_CATS = ("runtime", "driver")
CPU_CATS = ("cpu_op", "user_annotation")


def _innermost(spans, t):
    """Names of the spans (start, end, name), sorted by start, containing t; outermost first."""
    return [name for start, end, name in spans if start <= t <= end]


def _outer_inner(stack):
    """'outermost > innermost' op of a stack (one name if they coincide)."""
    return " > ".join(dict.fromkeys(stack[:1] + stack[-1:]))


def where(path, top=10, min_gap_us=500.0):
    """Attribute copies and GPU idle time to CPU threads and operations."""
    events = [e for e in _load(path) if e.get("ph") == "X"]
    step = max((e for e in events if e.get("name", "").startswith("ProfilerStep#")),
               key=lambda e: float(e.get("dur", 0)), default=None)
    if step is None:
        print("no ProfilerStep in trace")
        return
    t0, t1 = float(step["ts"]), float(step["ts"]) + float(step["dur"])
    main_tid = (step.get("pid"), step.get("tid"))

    cpu = defaultdict(list)          # (pid, tid) -> [(start, end, name)]
    runtime = {}                     # correlation -> event
    runtime_main = defaultdict(lambda: [0.0, 0])
    device = []
    for e in events:
        cat = str(e.get("cat", "")).lower()
        ts, dur = float(e.get("ts", 0)), float(e.get("dur", 0))
        key = (e.get("pid"), e.get("tid"))
        if cat in CPU_CATS:
            cpu[key].append((ts, ts + dur, e.get("name", "")))
        elif any(c in cat for c in RUNTIME_CATS):
            corr = (e.get("args") or {}).get("correlation")
            if corr is not None:
                runtime[corr] = e
            if key == main_tid and t0 <= ts <= t1:
                runtime_main[e.get("name", "")][0] += dur / 1e3
                runtime_main[e.get("name", "")][1] += 1
        elif cat in DEVICE_CATS and t0 <= ts <= t1:
            device.append(e)
    for spans in cpu.values():
        spans.sort()

    # Copies by the CPU thread and operation that issued them.
    copies = defaultdict(lambda: [0.0, 0, 0.0])
    for e in device:
        name, cat = e.get("name", ""), str(e.get("cat", "")).lower()
        if categorize(name, cat) != "memcpy":
            continue
        caller = runtime.get((e.get("args") or {}).get("correlation"))
        if caller is None:
            label = "(no CPU call in trace)"
        else:
            key = (caller.get("pid"), caller.get("tid"))
            stack = [n for n in _innermost(cpu.get(key, []), float(caller["ts"]))
                     if not n.startswith("ProfilerStep#")]
            thread = "main" if key == main_tid else f"thread {key[1]}"
            label = f"{thread}: {_outer_inner(stack) or '(no PyTorch op)'}"
        direction = name.split("(")[0].strip()
        copies[(direction, label)][0] += float(e.get("dur", 0)) / 1e3
        copies[(direction, label)][1] += 1
        copies[(direction, label)][2] += float((e.get("args") or {}).get("bytes", 0) or 0)
    print(f"\ncopies by caller (top {top}):")
    for (direction, label), (ms, n, nbytes) in sorted(copies.items(), key=lambda kv: -kv[1][0])[:top]:
        size = f"{nbytes / 2**20:9.1f} MiB" if nbytes else " " * 13
        print(f"  {ms:9.1f} ms  {n:6d}x {size}  {direction:11s} {label[:100]}")

    # GPU idle gaps, charged to what the main thread was doing.
    busy = sorted((float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0))) for e in device)
    gaps, end = [], t0
    for start, stop in busy:
        if start > end:
            gaps.append((end, start))
        end = max(end, stop)
    if t1 > end:
        gaps.append((end, t1))
    idle = defaultdict(lambda: [0.0, 0])
    main_spans = cpu.get(main_tid, [])
    for start, stop in gaps:
        if stop - start < min_gap_us:
            continue
        stack = [n for n in _innermost(main_spans, (start + stop) / 2)
                 if not n.startswith("ProfilerStep#")]
        label = _outer_inner(stack) or "(main thread outside any op)"
        idle[label][0] += (stop - start) / 1e3
        idle[label][1] += 1
    total = sum(ms for ms, _ in idle.values())
    print(f"\nGPU idle by CPU activity (gaps >= {min_gap_us / 1e3:g} ms, {total:.1f} ms in all; top {top}):")
    for label, (ms, n) in sorted(idle.items(), key=lambda kv: -kv[1][0])[:top]:
        print(f"  {ms:9.1f} ms  {n:6d} gaps  {label[:110]}")

    print(f"\nCPU blocked on the device: main-thread runtime calls (top {top}):")
    for name, (ms, n) in sorted(runtime_main.items(), key=lambda kv: -kv[1][0])[:top]:
        print(f"  {ms:9.1f} ms  {n:6d}x  {name[:110]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trace", help="Chrome trace JSON (.json or .json.gz)")
    parser.add_argument("--top", type=int, default=20, help="Kernels to list")
    parser.add_argument("--where", action="store_true",
                        help="Attribute copies and GPU idle time to CPU threads and ops")
    args = parser.parse_args()
    by_cat, step_ms, kernels, timeline = breakdown(args.trace)
    total = sum(by_cat.values())

    def share(ms):
        return f"{100 * ms / step_ms:5.1f}% of step" if step_ms else ""

    print(f"step wall time: {step_ms:.1f} ms" if step_ms else "step wall time: not in trace")
    print(f"device kernel time: {total:.1f} ms")
    for label, ms in sorted(by_cat.items(), key=lambda item: -item[1]):
        print(f"  {label:14s} {ms:10.1f} ms  {share(ms)}")
    print("timeline:")
    for label, ms in timeline.items():
        print(f"  {label:14s} {ms:10.1f} ms  {share(ms)}")
    print(f"\ntop {args.top} kernels:")
    for ms, count, name in kernels[: args.top]:
        print(f"  {ms:10.1f} ms  {count:5d}x  {categorize(name, ''):13s} {name[:110]}")
    if args.where:
        where(args.trace, top=min(args.top, 15))


if __name__ == "__main__":
    main()
