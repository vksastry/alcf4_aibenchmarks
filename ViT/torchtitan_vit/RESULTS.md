# 3D ViT on Aurora: results and run plan

Status as of 2026-12-04. This page summarizes the sweeps run so far and lists
what is planned. The raw per-case results (every column of
`tools/summarize_run.py`) are the sweeps' `results.csv` files, copied to
`results/` (`results/sweep_all.csv` for pass 1, `results/sweep_hd128.csv` for
pass 2). A CSV keeps every attempt of a case (e.g. PP runs that failed before
their fixes); the latest row of each case is the result
(`python3 tools/summarize_run.py --table results/sweep_all.csv` shows only those).

**Setup.** One Aurora node, 12 PVC tiles (one rank per tile,
`ZE_FLAT_DEVICE_HIERARCHY=FLAT`), PyTorch XPU nightly 2.16.0.dev20261106+xpu,
TorchTitan ff96670a, synthetic data, bf16 compute with fp32 master weights,
AdamW. Each case runs 20 steps (fewer for the long ones); metrics are averaged
over the steps after warm-up, and the last step is profiled on rank 0.
TFLOPS are TorchTitan's model FLOPs per tile (6 x params x tokens plus
attention; recompute not counted). FOM = `b_s L (N^2 d + 6 d^2 N) / T`
(`../README.md`).

**Base problem.** Width 1536, 24 layers, FFN 3840 (651M parameters), volume
192x256x256 with patch 8 = 24,576 tokens per sample.

## Plan

| Pass | Case file | Cases | What it measures | Status |
|---|---|---|---|---|
| 1. Functional + first throughput | `configs/sweeps/layouts.txt` | 11 | every parallelism layout on a node | done |
| | `configs/sweeps/head_dim.txt` | 5 | head_dim 32/64/128 | done |
| | `configs/sweeps/model.txt` | 4 | model size at head_dim 64, CP 12 | done |
| | `configs/sweeps/context.txt` | 13 | 13.8K to 393K tokens, CP 12 | done |
| 2. Single-node scaling, head_dim 128 | `configs/sweeps/model_hd128.txt` (A) | 8 | model size 92M to 4.6B, FSDP 12, default and full remat | running (3 of 8) |
| | `configs/sweeps/context_hd128.txt` (B) | 7 | 13.8K to 216K tokens with the least CP that fits | planned |
| | `configs/sweeps/maxfit.txt` (C) | 9 | largest model per layout (FSDP 12, TP 4 x FSDP 3, TP 12), 12B to 46B | planned |
| 3. Multi-node | to be written | | weak scaling (FSDP/HSDP, 1 to 8 nodes); one model that needs 2 to 8 nodes per instance; long context with CP across nodes | planned after pass 2 |

Pass 2 runs with `SWEEP_OUT=$PWD/outputs/sweep_hd128 scripts/aurora_sweep.sh hd128`.

### Pass 2 cases

| Case | Width / layers | Params | Tokens | Layout | Remat | Expected |
|---|---|---|---|---|---|---|
| a_dim768_l12 | 768 / 12 | 93M | 24,576 | FSDP 12 | default | |
| a_dim1536_l24 | 1536 / 24 | 653M | 24,576 | FSDP 12 | default | |
| a_dim2304_l32 | 2304 / 32 | 2.0B | 24,576 | FSDP 12 | default | |
| a_dim3072_l40 | 3072 / 40 | 4.6B | 24,576 | FSDP 12 | default | out of memory (~70 GiB) |
| a_dim768_l12_full | 768 / 12 | 93M | 24,576 | FSDP 12 | full | |
| a_dim1536_l24_full | 1536 / 24 | 653M | 24,576 | FSDP 12 | full | |
| a_dim2304_l32_full | 2304 / 32 | 2.0B | 24,576 | FSDP 12 | full | |
| a_dim3072_l40_full | 3072 / 40 | 4.6B | 24,576 | FSDP 12 | full | |
| b_ctx13824_fsdp12 | 1536 / 24 | 653M | 13,824 | FSDP 12 | default | |
| b_ctx49152_fsdp12 | 1536 / 24 | 653M | 49,152 | FSDP 12 | default | memory limit (~43 GiB) |
| b_ctx49152_cp2 | 1536 / 24 | 653M | 49,152 | CP 2 x FSDP 6 | default | |
| b_ctx110592_cp4 | 1536 / 24 | 653M | 110,592 | CP 4 x FSDP 3 | default | |
| b_ctx110592_cp2 | 1536 / 24 | 653M | 110,592 | CP 2 x FSDP 6 | default | memory limit (~48 GiB) |
| b_ctx110592_fsdp12_full | 1536 / 24 | 653M | 110,592 | FSDP 12 | full | |
| b_ctx216000_cp6 | 1536 / 24 | 653M | 216,000 | CP 6 x FSDP 2 | default | |
| c_fsdp12_d4608_l48 | 4608 / 48 | 12.2B | 24,576 | FSDP 12 | full | |
| c_fsdp12_d6144_l48 | 6144 / 48 | 21.5B | 24,576 | FSDP 12 | full | |
| c_fsdp12_d6144_l64 | 6144 / 64 | 28.7B | 24,576 | FSDP 12 | full | likely out of memory |
| c_tp4_fsdp3_d6144_l48 | 6144 / 48 | 21.5B | 24,576 | TP 4 x FSDP 3 | full | |
| c_tp4_fsdp3_d6144_l64 | 6144 / 64 | 28.7B | 24,576 | TP 4 x FSDP 3 | full | |
| c_tp4_fsdp3_d6144_l80 | 6144 / 80 | 35.9B | 24,576 | TP 4 x FSDP 3 | full | |
| c_tp12_d6144_l64 | 6144 / 64 | 28.7B | 24,576 | TP 12 | full | |
| c_tp12_d6144_l80 | 6144 / 80 | 35.9B | 24,576 | TP 12 | full | |
| c_tp12_d7680_l64 | 7680 / 64 | 45.7B | 24,576 | TP 12 | full | likely out of memory |

## Findings so far

1. **Attention dominates the step, and its backward is the slowest kernel.**
   At the base problem, attention is 82-88% of device time; communication is
   1-3% on one node and GEMMs run at ~165-180 TFLOPS.
2. **head_dim 128 is 1.5x faster than head_dim 64 at the same FLOPs.** The
   XPU flash-attention backward (SYCL-TLA, `torch-xpu-ops`) uses 64x32 tiles
   and FP32 atomic adds for dQ at head_dim 64. Scaling runs use head_dim 128.
3. **The oneDNN SDPA path has no backward on XPU**, and the vLLM XPU kernels
   are forward only, so the SYCL-TLA kernel is the only fused training path.
4. **oneCCL: PP 4 x FSDP 3 segfaults** in its first FSDP reduce-scatter
   unless `CCL_OP_SYNC=0 CCL_OP_SYCL_SERIALIZE=1` is set (collectives on two
   communicators at once, AuroraBugTracking #174). XCCL also lacks
   `split_group`, which TorchTitan's PP per-edge groups need;
   `vit3d/compat.py` falls back to the pipeline group.

### Single-tile attention (`tools/sdpa_bench.py`)

B = 1, non-causal, bf16, flash backend. Backward FLOPs count the five matmuls
the kernel executes (with recompute).

| Shape | Forward | Backward | Backward / forward |
|---|---|---|---|
| head_dim 64, 24 heads, 24,576 tokens | 34.5 ms, 108 TFLOPS | 289 ms, 32 TFLOPS | 8.4 |
| head_dim 128, 12 heads, 24,576 tokens | 33.1 ms, 112 TFLOPS | 158 ms, 59 TFLOPS | 4.8 |
| head_dim 64, 24 heads, 8,192 tokens | 3.6 ms, 114 TFLOPS | 36 ms, 28.5 TFLOPS | 10.0 |
| head_dim 128, model layout (B,S,H,D strides), 1 tile | 37.2 ms, 100 TFLOPS | 160 ms, 58 TFLOPS | 4.3 |
| same, all 12 tiles at once (range over tiles) | 37.2-38.8 ms, 96-100 TFLOPS | 167-173 ms, 54-55 TFLOPS | 4.5 |

The oneDNN backend ("overrideable") reports "Backward or grad to be
supported".

### Profiled step, data parallel (rank 0)

| Category | DDP 12, head_dim 64 | FSDP 12, head_dim 128 |
|---|---|---|
| Step wall time | 9322 ms | 6283 ms |
| Attention backward | 7070 ms (75.8%) | 4096 ms (65.2%) |
| Attention forward | 1091 ms (11.7%) | 1039 ms (16.5%) |
| GEMM | 537 ms (5.8%) | 583 ms (9.3%) |
| Elementwise | 369 ms (4.0%) | 385 ms (6.1%) |
| Communication | 211 ms (2.3%) | 70 ms (1.1%) |
| TFLOPS per tile | 39.1 | 58.7 |

## Results: pass 1 (head_dim 64 base unless noted)

TFLOPS per tile; memory is peak per tile; attention backward and step are
from the profiled step.

### Parallelism layouts (24,576 tokens, head_dim 64)

| Case | TP | CP | PP | DP replicate | DP shard | TFLOPS | Step (s) | FOM | Memory (GiB) | Attention bwd (ms) | Profiled step (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| layout_fsdp12 | 1 | 1 | 1 | 1 | 12 | 39.15 | 9.282 | 3.958e13 | 21.72 | 7068 | 9311 |
| layout_ddp12 | 1 | 1 | 1 | 12 | 1 | 39.10 | 9.295 | 3.953e13 | 30.98 | 7070 | 9322 |
| layout_hsdp2x6 | 1 | 1 | 1 | 2 | 6 | 38.96 | 9.327 | 3.939e13 | 22.52 | 7046 | 9362 |
| layout_tp12 | 12 | 1 | 1 | 1 | 1 | 28.64 | 1.057 | 2.895e13 | 6.23 | 469.7 | 1169 |
| layout_cp12_ulysses | 1 | 12 | 1 | 1 | 1 | 22.20 | 1.364 | 2.244e13 | 3.57 | 467.5 | 1840 |
| layout_cp12_allgatherkv | 1 | 12 | 1 | 1 | 1 | 29.87 | 1.014 | 3.019e13 | 6.92 | 527.8 | 1079 |
| layout_pp2_fsdp6 | 1 | 1 | 2 | 1 | 6 | 26.33 | 13.81 | 2.661e13 | 22.11 | 7222 | 13849 |
| layout_pp4_fsdp3 (serialize env) | 1 | 1 | 4 | 1 | 3 | 17.07 | 21.28 | 1.726e13 | 22.17 | 6865 | 21420 |
| layout_pp4_ddp3 | 1 | 1 | 4 | 3 | 1 | 17.21 | 21.11 | 1.740e13 | 23.75 | 6865 | 21167 |
| layout_tp2_cp6 | 2 | 6 | 1 | 1 | 1 | 23.59 | 1.284 | 2.384e13 | 4.08 | 470.4 | 1635 |
| layout_tp2_cp2_fsdp3 | 2 | 2 | 1 | 1 | 3 | 33.66 | 2.700 | 3.402e13 | 9.92 | 1664 | 2884 |

PP runs 2 and 4 microbatches, so the pipeline bubble dominates.

### head_dim (24,576 tokens, CP 12)

| Case | Width / layers | head_dim | TFLOPS | Step (s) | FOM | Memory (GiB) | Attention bwd (ms) | Profiled step (ms) |
|---|---|---|---|---|---|---|---|---|
| headdim32_dim1536 | 1536 / 24 | 32 | 18.67 | 1.622 | 1.888e13 | 3.63 | 724.4 | 2094 |
| headdim64_dim1536 | 1536 / 24 | 64 | 22.12 | 1.369 | 2.236e13 | 3.57 | 468.2 | 1843 |
| headdim128_dim1536 | 1536 / 24 | 128 | 26.67 | 1.135 | 2.696e13 | 3.56 | 287.2 | 1610 |
| headdim64_dim3072 | 3072 / 40 | 64 | 32.01 | 4.095 | 3.172e13 | 16.09 | 1638 | 4695 |
| headdim128_dim3072 | 3072 / 40 | 128 | 39.69 | 3.303 | 3.932e13 | 15.68 | 858.7 | 3948 |

### Model size (24,576 tokens, head_dim 64, CP 12)

| Case | Params | TFLOPS | Step (s) | FOM | Memory (GiB) | Attention bwd (ms) | Profiled step (ms) |
|---|---|---|---|---|---|---|---|
| model_dim768_l12 | 92M | 13.07 | 0.513 | 1.289e13 | 0.88 | 128.3 | 775.1 |
| model_dim1536_l24 | 651M | 22.00 | 1.377 | 2.223e13 | 3.57 | 487.8 | 1853 |
| model_dim2304_l32 | 2.0B | 27.42 | 2.539 | 2.741e13 | 8.29 | 1048 | 3037 |
| model_dim3072_l40 | 4.6B | 31.32 | 4.184 | 3.104e13 | 16.09 | 1722 | 4773 |

### Context length (base model, CP 12)

| Tokens | head_dim | TFLOPS | Step (s) | FOM | Memory (GiB) | Attention bwd (ms) | Profiled step (ms) |
|---|---|---|---|---|---|---|---|
| 13,824 | 64 | 12.05 | 0.966 | 1.216e13 | 2.58 | 151 | 1493 |
| 24,576 | 64 | 22.07 | 1.372 | 2.231e13 | 3.57 | 476.7 | 1846 |
| 49,152 | 64 | 29.64 | 3.546 | 2.983e13 | 5.82 | 2186 | 3985 |
| 110,592 | 64 | 31.51 | 15.46 | 3.160e13 | 11.47 | 12293 | 15782 |
| 110,592 (patch 4) | 64 | 31.89 | 15.27 | 3.199e13 | 11.43 | 12202 | 15593 |
| 216,000 | 64 | 32.91 | 54.38 | 3.298e13 | 21.22 | 45395 | 54744 |
| 393,216 | 64 | 31.25 | 186.5 | 3.127e13 | 37.46 | 155434 | 188919 |
| 13,824 | 128 | 12.28 | 0.947 | 1.240e13 | 2.58 | 116 | 1470 |
| 24,576 | 128 | 26.61 | 1.138 | 2.690e13 | 3.56 | 280.3 | 1620 |
| 49,152 | 128 | 42.00 | 2.502 | 4.227e13 | 5.83 | 1118 | 2930 |
| 110,592 | 128 | 51.62 | 9.433 | 5.178e13 | 11.47 | 6426 | 9766 |
| 216,000 | 128 | 51.12 | 35.02 | 5.121e13 | 21.29 | 26496 | 35373 |
| 393,216 | 128 | 50.64 | 115.1 | 5.068e13 | 37.56 | 92250 | 115369 |

## Results: pass 2 (head_dim 128)

### A. Model size (24,576 tokens, FSDP 12)

| Case | Params | Remat | TFLOPS | Step (s) | FOM | Memory (GiB) | Model state (GiB) | Attention bwd (ms) | Exposed comm (ms) | Idle (ms) | Profiled step (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a_dim768_l12 | 93M | default | 54.41 | 1.479 | 5.363e13 | 5.99 | 0.12 | 995.6 | 38.47 | 26.9 | 1494 |
| a_dim1536_l24 | 653M | default | 59.19 | 6.141 | 5.983e13 | 21.71 | 0.81 | 4061 | 143.3 | 38.3 | 6164 |
| a_dim2304_l32 | 2.0B | default | 59.60 | 14.01 | 5.958e13 | 45.43 | 2.53 | 8390 | 494.2 | 59.1 | 14000 |

Memory beyond model state grows with layers x width (5.9, 20.9, 42.9 GiB for
1x, 4x, 8x), i.e. activations.
