"""Break down the device time of one profiled step by kernel category.

    python tools/trace_summary.py <run>/profile_traces/iteration_*/rank0_trace.json [--top 20]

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


def breakdown(path):
    """Return ({category: ms}, step_ms, [(ms, count, kernel name)])."""
    by_cat = defaultdict(float)
    by_kernel = defaultdict(lambda: [0.0, 0])
    step_ms = None
    for event in _load(path):
        if event.get("ph") != "X":
            continue
        name, cat = event.get("name", ""), str(event.get("cat", "")).lower()
        dur_ms = float(event.get("dur", 0)) / 1e3
        if name.startswith("ProfilerStep#"):
            step_ms = max(step_ms or 0.0, dur_ms)
        elif cat in DEVICE_CATS:
            by_cat[categorize(name, cat)] += dur_ms
            by_kernel[name][0] += dur_ms
            by_kernel[name][1] += 1
    kernels = sorted(((ms, n, name) for name, (ms, n) in by_kernel.items()), reverse=True)
    return dict(by_cat), step_ms, kernels


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trace", help="Chrome trace JSON (.json or .json.gz)")
    parser.add_argument("--top", type=int, default=20, help="Kernels to list")
    args = parser.parse_args()
    by_cat, step_ms, kernels = breakdown(args.trace)
    total = sum(by_cat.values())
    print(f"step wall time: {step_ms:.1f} ms" if step_ms else "step wall time: not in trace")
    print(f"device kernel time: {total:.1f} ms")
    for label, ms in sorted(by_cat.items(), key=lambda item: -item[1]):
        share = f"{100 * ms / step_ms:5.1f}% of step" if step_ms else ""
        print(f"  {label:14s} {ms:10.1f} ms  {share}")
    print(f"\ntop {args.top} kernels:")
    for ms, count, name in kernels[: args.top]:
        print(f"  {ms:10.1f} ms  {count:5d}x  {categorize(name, ''):13s} {name[:110]}")


if __name__ == "__main__":
    main()
