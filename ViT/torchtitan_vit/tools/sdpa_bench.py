"""Time SDPA forward and backward on one device, per SDPA backend.

    python tools/sdpa_bench.py                      # the ViT layer: 24,576 tokens, 24 heads, head_dim 64
    python tools/sdpa_bench.py --head-dim 128 --heads 12
    python tools/sdpa_bench.py --backends flash overrideable math
    python tools/sdpa_bench.py --layout bshd        # q/k/v as the model passes them

Runs ``F.scaled_dot_product_attention`` (non-causal, bf16, shape B,H,S,D)
under ``torch.nn.attention.sdpa_kernel`` for each backend and reports
milliseconds and TFLOPS. Forward counts 4·B·H·S²·D FLOPs; backward counts
10·B·H·S²·D (five matmuls: S and P are recomputed, then dV, dP, dQ, dK), i.e.
what the hardware executes. ``--layout bhsd`` passes contiguous B,H,S,D
tensors; ``bshd`` passes B,S,H,D storage viewed as B,H,S,D, the strides
vit3d/attention.py hands SDPA. A backend that cannot run the shape prints its
error and is skipped.
"""

import argparse
import time
import warnings

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

BACKENDS = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "overrideable": SDPBackend.OVERRIDEABLE,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "math": SDPBackend.MATH,
}


def _sync(device):
    torch.accelerator.synchronize(device)


def _time(fn, device, iters):
    fn()
    _sync(device)
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    return (time.perf_counter() - start) / iters * 1e3


def bench(backend, args, device):
    if args.layout == "bhsd":
        shape, perm = (args.batch, args.heads, args.seq, args.head_dim), (0, 1, 2, 3)
    else:
        shape, perm = (args.batch, args.seq, args.heads, args.head_dim), (0, 2, 1, 3)
    q, k, v = (
        torch.randn(shape, device=device, dtype=torch.bfloat16)
        .permute(perm)
        .requires_grad_()
        for _ in range(3)
    )
    with sdpa_kernel(BACKENDS[backend]):
        out = F.scaled_dot_product_attention(q, k, v)
        grad = torch.randn_like(out)
        fwd_ms = _time(lambda: F.scaled_dot_product_attention(q, k, v), device, args.iters)

        def fwd_bwd():
            o = F.scaled_dot_product_attention(q, k, v)
            o.backward(grad)

        total_ms = _time(fwd_bwd, device, args.iters)
    bwd_ms = total_ms - fwd_ms
    flops = args.batch * args.heads * args.seq**2 * args.head_dim
    print(
        f"{backend:13s} fwd {fwd_ms:9.2f} ms {4 * flops / fwd_ms / 1e9:7.1f} TFLOPS | "
        f"bwd {bwd_ms:9.2f} ms {10 * flops / bwd_ms / 1e9:7.1f} TFLOPS | "
        f"bwd/fwd {bwd_ms / fwd_ms:4.1f}"
    )


def main():
    warnings.filterwarnings("ignore", message=".*attention.*not used because")
    warnings.filterwarnings("ignore", message=".*(not support|to be supported|runtime disabled).*")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seq", type=int, default=24576)
    parser.add_argument("--heads", type=int, default=24)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--layout", choices=["bhsd", "bshd"], default="bhsd")
    parser.add_argument("--backends", nargs="+", default=["flash", "overrideable"], choices=BACKENDS)
    args = parser.parse_args()
    device = torch.accelerator.current_accelerator()
    print(
        f"torch {torch.__version__} on {device}; B={args.batch} H={args.heads} "
        f"S={args.seq} D={args.head_dim} {args.layout} bf16 non-causal"
    )
    for backend in args.backends:
        try:
            bench(backend, args, device)
        except RuntimeError as err:
            print(f"{backend:13s} not available: {str(err).splitlines()[0][:150]}")


if __name__ == "__main__":
    main()
