# 3D ViT on Aurora: results

Blank cells: not run yet. Raw results (all columns): `results/*.csv`.

## Setup

- Hardware: Aurora, 12 PVC tiles per node, one rank per tile.
- Software: PyTorch XPU nightly 2.16.0.dev20261106+xpu, TorchTitan ff96670a, oneCCL.
- Training: bf16 compute, fp32 master weights, AdamW, synthetic data.
- Measurement: 20 steps (fewer for long cases); averages exclude the first 5
  (warm-up); the last step is profiled on rank 0.
- TFLOPS: model FLOPs per tile per second (6 x params x tokens + attention;
  recompute not counted).
- FOM: `b_s L (N^2 d + 6 d^2 N) / T` (see `../README.md`).
- Memory: peak per tile. Model state: 16 bytes per parameter over the ranks
  that shard it.

## Problem definition

- Input: one 3D volume per sample, D x H x W voxels, cut into p x p x p patches.
  Each patch is one token, so tokens N = (D/p)(H/p)(W/p).
- Default input: 192 x 256 x 256 voxels, patch 8, so 24 x 32 x 32 = 24,576
  tokens. Chosen so N divides by 24, which context parallelism over a node
  (CP 12) needs (N % (2 x cp) = 0), at a size where attention already
  dominates.
- Model: width d, L layers, heads = d / head_dim, FFN = 8/3 d rounded to a
  multiple of 768 (so FSDP can shard it over any multiple of 12 tiles).
- Default model: d = 1536, L = 24, FFN 3840, 651M parameters.
- Remat: `default` keeps all activations; `full` keeps only each layer's
  input and recomputes the rest in backward.

## Parallelism layout

d = 1536, L = 24, head_dim 64, 24,576 tokens, 1 node.

| Layout | TFLOPS | Step (s) | FOM | Memory (GiB) | Attention bwd (ms) |
|---|---|---|---|---|---|
| FSDP 12 | 39.15 | 9.28 | 3.96e13 | 21.7 | 7068 |
| DDP 12 | 39.10 | 9.30 | 3.95e13 | 31.0 | 7070 |
| HSDP 2 x 6 | 38.96 | 9.33 | 3.94e13 | 22.5 | 7046 |
| TP 12 | 28.64 | 1.06 | 2.90e13 | 6.2 | 470 |
| CP 12 Ulysses | 22.20 | 1.36 | 2.24e13 | 3.6 | 468 |
| CP 12 all-gather K/V | 29.87 | 1.01 | 3.02e13 | 6.9 | 528 |
| PP 2 x FSDP 6 (2 microbatches) | 26.33 | 13.81 | 2.66e13 | 22.1 | 7222 |
| PP 4 x FSDP 3 (4 microbatches) ¹ | 17.07 | 21.28 | 1.73e13 | 22.2 | 6865 |
| PP 4 x DDP 3 (4 microbatches) | 17.21 | 21.11 | 1.74e13 | 23.8 | 6865 |
| TP 2 x CP 6 | 23.59 | 1.28 | 2.38e13 | 4.1 | 470 |
| TP 2 x CP 2 x FSDP 3 | 33.66 | 2.70 | 3.40e13 | 9.9 | 1664 |

¹ Needs `CCL_OP_SYNC=0 CCL_OP_SYCL_SERIALIZE=1`, otherwise oneCCL segfaults
or hangs (AuroraBugTracking #174). Seen with PP 4 x FSDP 3 on one node and
with TP 4 x FSDP across nodes.

## head_dim

24,576 tokens, CP 12, 1 node. Same FLOPs at a given d / L; only kernel speed changes.

| d / L | head_dim | Heads | TFLOPS | Step (s) | FOM | Memory (GiB) | Attention bwd (ms) |
|---|---|---|---|---|---|---|---|
| 1536 / 24 | 32 | 48 | 18.67 | 1.62 | 1.89e13 | 3.6 | 724 |
| 1536 / 24 | 64 | 24 | 22.12 | 1.37 | 2.24e13 | 3.6 | 468 |
| 1536 / 24 | 128 | 12 | 26.67 | 1.14 | 2.70e13 | 3.6 | 287 |
| 3072 / 40 | 64 | 48 | 32.01 | 4.10 | 3.17e13 | 16.1 | 1638 |
| 3072 / 40 | 128 | 24 | 39.69 | 3.30 | 3.93e13 | 15.7 | 859 |

## Model size

24,576 tokens, 1 node.

| d / L | Params | head_dim | Layout | Remat | TFLOPS | Step (s) | FOM | Memory (GiB) | Model state (GiB) | Attention bwd (ms) | Exposed comm (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 768 / 12 | 92M | 64 | CP 12 | default | 13.07 | 0.51 | 1.29e13 | 0.9 | | 128 | |
| 1536 / 24 | 651M | 64 | CP 12 | default | 22.00 | 1.38 | 2.22e13 | 3.6 | | 488 | |
| 2304 / 32 | 2.0B | 64 | CP 12 | default | 27.42 | 2.54 | 2.74e13 | 8.3 | | 1048 | |
| 3072 / 40 | 4.6B | 64 | CP 12 | default | 31.32 | 4.18 | 3.10e13 | 16.1 | | 1722 | |
| 768 / 12 | 93M | 128 | FSDP 12 | default | 54.41 | 1.48 | 5.36e13 | 6.0 | 0.1 | 996 | 38 |
| 1536 / 24 | 653M | 128 | FSDP 12 | default | 59.19 | 6.14 | 5.98e13 | 21.7 | 0.8 | 4061 | 143 |
| 2304 / 32 | 2.0B | 128 | FSDP 12 | default | 59.60 | 14.01 | 5.96e13 | 45.4 | 2.5 | 8390 | 494 |
| 3072 / 40 | 4.6B | 128 | FSDP 12 | default | does not fit ² | | | | | | |
| 768 / 12 | 93M | 128 | FSDP 12 | full | 44.92 | 1.79 | 4.43e13 | 1.8 | 0.1 | 1018 | 56 |
| 1536 / 24 | 653M | 128 | FSDP 12 | full | 48.61 | 7.48 | 4.91e13 | 5.1 | 0.8 | 4034 | 156 |
| 2304 / 32 | 2.0B | 128 | FSDP 12 | full | 48.54 | 17.21 | 4.85e13 | 10.9 | 2.5 | 8538 | 405 |
| 3072 / 40 | 4.6B | 128 | FSDP 12 | full | 56.02 | 28.08 | 5.55e13 | 19.4 | 5.7 | 13351 | 640 |

² Needs ~72 GiB of activations plus 5.7 GiB of model state per tile (64 GB
tile). The run hangs in its first step instead of reporting out of memory.

Full remat cuts memory 3-4x for ~20% fewer TFLOPS (recompute is not counted).

## Largest model on one node

head_dim 128, 24,576 tokens, full remat, 3-step fit test. Model state alone
is 16 bytes per parameter / 12 tiles; a tile has 64 GB. Samples per step:
12 for FSDP 12, 3 for TP 4 x FSDP 3, 1 for TP 12.

| d / L | Params | Model state (GiB) | Layout | Fits | TFLOPS | Step (s) | Memory (GiB) |
|---|---|---|---|---|---|---|---|
| 4608 / 48 | 12.2B | 15 | FSDP 12 | yes | 56.71 | 60.09 | 37.9 |
| 6144 / 48 | 21.5B | 27 | FSDP 12 | yes | 64.86 | 81.92 | 58.6 |
| 6144 / 64 | 28.7B | 36 | FSDP 12 | no ³ | | | |
| 6144 / 48 | 21.5B | 27 | TP 4 x FSDP 3 | yes | 55.38 | 23.95 | 34.5 |
| 6144 / 64 | 28.7B | 36 | TP 4 x FSDP 3 | yes | 55.41 | 31.92 | 44.6 |
| 6144 / 80 | 35.9B | 45 | TP 4 x FSDP 3 | no ³ | | | |
| 6144 / 64 | 28.7B | 36 | TP 12 | yes | 53.92 | 10.92 | 39.6 |
| 6144 / 80 | 35.9B | 45 | TP 12 | yes | 53.67 | 13.74 | 49.1 |
| 7680 / 64 | 45.7B | 57 | TP 12 | no ³ | | | |

³ Out of memory. On XPU this shows as a GPU page fault in the first step
(`Segmentation fault from GPU ... NotPresent ... Write`, then `Fatal Python
error: Aborted`), not as an out-of-memory error. TP 12 at 45.7B confirms it:
its model state alone (57 GiB) cannot fit.

Largest model per layout: FSDP 12 21.5B, TP 4 x FSDP 3 28.7B, TP 12 35.9B.

## Large model on several nodes

d = 9216, L = 64, head_dim 128, 65.2B parameters, 24,576 tokens, full remat.
Model state needs 2 nodes at least (81 GiB per tile on one). One sample per
node per step with TP 12, three with TP 4.

| Nodes | Tiles | Layout | Model state (GiB) | TFLOPS | Step (s) | FOM | Memory (GiB) | Exposed comm (ms) |
|---|---|---|---|---|---|---|---|---|
| 2 | 24 | TP 12 x FSDP 2 | 41 | 55.77 | 20.76 | 1.12e14 | 46.6 | 2732 |
| 4 | 48 | TP 12 x FSDP 4 | 20 | 54.75 | 21.11 | 2.19e14 | 26.7 | 3120 |
| 8 | 96 | TP 12 x FSDP 8 | 10 | 52.36 | 22.02 | 4.21e14 | 16.0 | 3182 |
| 4 | 48 | TP 12 x FSDP 4, no reshard ⁶ | 20 | 56.03 | 20.69 | 2.24e14 | 37.7 | 3219 |
| 8 | 96 | TP 12 x FSDP 8, no reshard ⁶ | 10 | 53.91 | 21.48 | 4.31e14 | 27.0 | 3086 |
| 2 | 24 | TP 4 x FSDP 6 ¹ | 41 | | | | | |
| 4 | 48 | TP 4 x FSDP 12 ¹ | 20 | 54.72 | 63.34 | 2.19e14 | 34.7 | |
| 8 | 96 | TP 4 x FSDP 24 ¹ | 10 | 53.58 | 64.67 | 4.30e14 | 24.0 | |

⁶ `VIT_FSDP_RESHARD=never`: weights gathered for the forward are kept for the
backward, so FSDP gathers them once per step instead of twice.

## Context length

d = 1536, L = 24, 1 node.

| Tokens | Volume / patch | head_dim | Layout | Remat | TFLOPS | Step (s) | FOM | Memory (GiB) | Attention bwd (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 13,824 | 384³ / 16 | 64 | CP 12 | default | 12.05 | 0.97 | 1.22e13 | 2.6 | 151 |
| 24,576 | 192x256x256 / 8 | 64 | CP 12 | default | 22.07 | 1.37 | 2.23e13 | 3.6 | 477 |
| 49,152 | 384x256x256 / 8 | 64 | CP 12 | default | 29.64 | 3.55 | 2.98e13 | 5.8 | 2186 |
| 110,592 | 384³ / 8 | 64 | CP 12 | default | 31.51 | 15.46 | 3.16e13 | 11.5 | 12293 |
| 110,592 | 192³ / 4 | 64 | CP 12 | default | 31.89 | 15.27 | 3.20e13 | 11.4 | 12202 |
| 216,000 | 480³ / 8 | 64 | CP 12 | default | 32.91 | 54.38 | 3.30e13 | 21.2 | 45395 |
| 393,216 | 768x512x512 / 8 | 64 | CP 12 | default | 31.25 | 186.5 | 3.13e13 | 37.5 | 155434 |
| 13,824 | 384³ / 16 | 128 | CP 12 | default | 12.28 | 0.95 | 1.24e13 | 2.6 | 116 |
| 24,576 | 192x256x256 / 8 | 128 | CP 12 | default | 26.61 | 1.14 | 2.69e13 | 3.6 | 280 |
| 49,152 | 384x256x256 / 8 | 128 | CP 12 | default | 42.00 | 2.50 | 4.23e13 | 5.8 | 1118 |
| 110,592 | 384³ / 8 | 128 | CP 12 | default | 51.62 | 9.43 | 5.18e13 | 11.5 | 6426 |
| 216,000 | 480³ / 8 | 128 | CP 12 | default | 51.12 | 35.02 | 5.12e13 | 21.3 | 26496 |
| 393,216 | 768x512x512 / 8 | 128 | CP 12 | default | 50.64 | 115.1 | 5.07e13 | 37.6 | 92250 |
| 13,824 | 384³ / 16 | 128 | FSDP 12 | default | 60.90 | 2.29 | 6.15e13 | 13.4 | 1312 |
| 24,576 | 192x256x256 / 8 | 128 | FSDP 12 | default | 59.19 | 6.14 | 5.98e13 | 21.7 | 4061 |
| 49,152 | 384x256x256 / 8 | 128 | FSDP 12 | default | 56.70 | 22.24 | 5.71e13 | 42.3 | 15972 |
| 49,152 | 384x256x256 / 8 | 128 | CP 2 x FSDP 6 | default | 55.89 | 11.28 | 5.62e13 | 28.4 | 8022 |
| 110,592 | 384³ / 8 | 128 | CP 4 x FSDP 3 | default | 54.10 | 27.00 | 5.43e13 | 32.1 | 19965 |
| 110,592 | 384³ / 8 | 128 | CP 2 x FSDP 6 | default | does not fit ⁴ | | | | |
| 110,592 | 384³ / 8 | 128 | FSDP 12 | full | 45.78 | 127.7 | 4.59e13 | 19.5 | |
| 216,000 | 480³ / 8 | 128 | CP 6 x FSDP 2 | default | 51.56 | 69.41 | 5.17e13 | 41.6 | 54025 |

⁴ Out of memory (GPU page fault, see ³). At 55,296 tokens per tile it needs ~63 GiB
(twice CP 4 x FSDP 3, which has 27,648 tokens per tile at 32.1 GiB).
Attention alone at this shape (6 heads x 110,592 tokens) runs cleanly at
59 TFLOPS backward, so the fault is not the attention kernel.

## Nodes

d = 1536, L = 24, head_dim 128, 24,576 tokens; same work per tile (weak scaling).

| Nodes | Tiles | Layout | TFLOPS | Step (s) | FOM | Memory (GiB) | Exposed comm (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 12 | FSDP 12 | 59.19 | 6.14 | 5.98e13 | 21.7 | 143 |
| 2 | 24 | FSDP 24 | 58.8 | 6.18 | 1.19e14 | 21.2 | |
| 4 | 48 | FSDP 48 | 56.36 | 6.45 | 2.28e14 | 21.1 | 2268 ⁵ |
| 8 | 96 | FSDP 96 ⁷ | 57.03 | 6.37 | 4.61e14 | 21.0 | 2365 ⁵ |
| 2 | 24 | HSDP 2 x 12 | | | | | |
| 4 | 48 | HSDP 4 x 12 | 55.44 | 6.56 | 2.24e14 | 21.7 | 284 |
| 8 | 96 | HSDP 8 x 12 | 54.41 | 6.68 | 4.40e14 | 21.7 | 269 |

⁵ The profiled step took 8.2 s (4 nodes) and 8.6 s (8 nodes) against 6.45
and 6.37 s on average, so this overstates the typical step.

⁷ With `CCL_SYCL_ALLGATHERV_SMALL_THRESHOLD=0`. By default oneCCL refuses the
all-gather over 96 tiles ("sycl threads : 3840 > hw threads : 3584 is not
allowed in allgatherv small") and repeats the error without stopping. The
cause is a oneCCL bug: 1-byte all-gathers of 57,345-65,536 bytes per tile
need more GPU threads than a tile has, and PyTorch ignores the error, so the
result is wrong data, not a failure (`tools/repro_allgather.py`, one node).
`CCL_ENABLE_SYCL_KERNELS=0` also works: 56.61 TFLOPS, 6.42 s.

## Scaling the flagship model

65B (d = 9216, L = 64, head_dim 128), full remat. One copy of the model per
4 nodes: TP 12 inside a node x CP 4 across the nodes (all-gather K/V), FSDP
over the CP ranks; further copies are data-parallel replicas (HSDP).
Cases: `configs/sweeps/flagship.txt`, `context_65b.txt`, `model_nodes.txt`;
jobs: `scripts/submit_scaling.sh`.

Nodes (110,592 tokens, 384³ / 8):

| Nodes | Tiles | Replicas | TFLOPS | Step (s) | FOM | Memory (GiB) | Exposed comm (ms) |
|---|---|---|---|---|---|---|---|
| 4 | 48 | 1 | | | | | |
| 64 | 768 | 16 | | | | | |
| 128 | 1536 | 32 | | | | | |
| 256 | 3072 | 64 | | | | | |
| 512 | 6144 | 128 | | | | | |
| 1024 | 12288 | 256 | | | | | |
| 2048 | 24576 | 512 | | | | | |

Context length (CP = nodes per copy):

| Tokens | Volume / patch | Nodes (CP) | TFLOPS | Step (s) | FOM | Memory (GiB) | Attention bwd (ms) |
|---|---|---|---|---|---|---|---|
| 9,216 | 128x192x192 / 8 | 4 | | | | | |
| 64,512 | 256x336x384 / 8 | 4 | | | | | |
| 110,592 | 384³ / 8 | 4 | | | | | |
| 248,832 | 384x576x576 / 8 | 8 | | | | | |
| 497,664 | 768x576x576 / 8 | 16 | | | | | |
| 1,032,192 | 896x768x768 / 8 | 32 | | | | | |

Model size with nodes (~20B parameters a node, 24,576 tokens, TP 12 x FSDP
over the nodes):

| d / L | Params | Nodes | TFLOPS | Step (s) | FOM | Memory (GiB) | Exposed comm (ms) |
|---|---|---|---|---|---|---|---|
| 6144 / 48 | 21.5B | 1 | | | | | |
| 7680 / 64 | 45.7B | 2 | | | | | |
| 9216 / 64 | 65.2B | 4 | 54.75 | 21.11 | 2.19e14 | 26.7 | 3120 |
| 12288 / 80 | 145.7B | 8 | | | | | |
| 15360 / 96 | 270.7B | 16 | | | | | |

## Is attention the bottleneck?

Share of the profiled step (rank 0, 24,576 tokens, head_dim 128). Attention
is the flash-attention kernels only; the Q/K/V and output projections and the
MLP count as GEMM. Waiting is exposed communication plus idle GPU time.

| Model | Layout | Nodes | Step (s) | Attention | GEMM | Waiting | Other |
|---|---|---|---|---|---|---|---|
| 651M | FSDP 12 | 1 | 6.16 | 82% | 9% | 3% | 6% |
| 651M | HSDP 8 x 12 | 8 | 6.77 | 73% | 7% | 14% | 5% |
| 65.2B | TP 12 x FSDP 2 | 2 | 20.96 | 38% | 33% | 21% | 8% |
| 65.2B | TP 12 x FSDP 4 | 4 | 21.49 | 37% | 31% | 24% | 8% |
| 65.2B | TP 12 x FSDP 8 | 8 | 22.43 | 35% | 28% | 29% | 9% |

Per token and layer (training), GEMM costs ~72 d² and attention 12 N d, so
attention's share of the arithmetic is N / 6d over 1 + N / 6d: 73% for the
651M model at 24,576 tokens, 31% for the 65B model. Attention's time share
is higher than its FLOP share because its backward kernel runs at about half
the speed of the forward (see below). Attention grows with N, the rest does
not: at 110,592 tokens and more it is 74-80% of the step on one node.
Everything is dense (no mixture of experts, no attention masks or windows).

## Known issues

- oneCCL all-gather of 1-byte data, 57,345-65,536 bytes per tile: wrong
  data and no error (footnote ⁷; worked around by default in
  `scripts/aurora_run.sh`).
- Reduce-scatter batched with `_coalescing_manager` (one oneCCL reduce-scatter
  inside a group start/end), 2 nodes, bf16 and fp32: wrong data and no error
  from 1.5 MiB per rank up (1 MiB is fine); hangs at 64 MiB. The sum comes
  out as 13 or 2 instead of 24. `CCL_OP_SYNC=1` and
  `CCL_OP_SYCL_SERIALIZE=1` do not fix it. Plain reduce-scatter, which FSDP
  uses, is fine up to 128 MiB (`tools/repro_allgather.py OP=reduce_scatter`).
- bf16 gradient reduce (`VIT_REDUCE_DTYPE=bfloat16`) aborts in the first
  optimizer step for the 65B model on 2 nodes; it works for the 651M model on
  1-2 nodes, including TP 12 x FSDP 2.
- TP smaller than a node with FSDP across nodes needs
  `CCL_OP_SYNC=0 CCL_OP_SYCL_SERIALIZE=1` (footnote ¹).
- Out of memory shows as a GPU page fault or a hang, not an error (³).

## Profiler analysis

Full analysis (collectives per parallelism, host copies, finding stalls): [profiler_analysis.md](profiler_analysis.md).

Profiled step, rank 0, 24,576 tokens.

| | DDP 12, head_dim 64 | FSDP 12, head_dim 128 | TP 12 x FSDP 2, 2 nodes |
|---|---|---|---|
| Model | 1536 / 24, 651M | 1536 / 24, 651M | 9216 / 64, 65.2B, full remat |
| Step | 9322 ms | 6283 ms | 20965 ms |
| Attention backward | 7070 ms (76%) | 4096 ms (65%) | 5351 ms (26%) |
| Attention forward | 1091 ms (12%) | 1039 ms (17%) | 2712 ms (13%) |
| GEMM | 537 ms (6%) | 583 ms (9%) | 6815 ms (33%) |
| Elementwise | 369 ms (4%) | 385 ms (6%) | 804 ms (4%) |
| Communication | 211 ms (2%) | 70 ms (1%) | 3062 ms (15%), 2732 ms exposed |
| Host-device copies | | | 1354 ms (6%), ~8,000 each way |
| Idle | | | 1710 ms (8%) |
| TFLOPS per tile | 39.1 | 58.7 | 55.8 |

Attention alone (`tools/sdpa_bench.py`), 24,576 tokens, flash backend:

| head_dim | Heads | Tiles running | Forward | Backward | Backward / forward |
|---|---|---|---|---|---|
| 64 | 24 | 1 | 34.5 ms, 108 TFLOPS | 289 ms, 32 TFLOPS | 8.4 |
| 128 | 12 | 1 | 33.1 ms, 112 TFLOPS | 158 ms, 59 TFLOPS | 4.8 |
| 128 | 12 | 12 at once | 37-39 ms, 96-100 TFLOPS | 167-173 ms, 54-55 TFLOPS | 4.5 |

Notes:

- The XPU flash-attention backward (SYCL-TLA in torch-xpu-ops) is the
  bottleneck: at head_dim 64 it uses 64x32 tiles and fp32 atomic adds for dQ.
  Scaling runs therefore use head_dim 128.
- The oneDNN attention path has no backward on XPU; the vLLM XPU kernels are
  forward only.
- 65B on 2 nodes: the communication kernels are all intra-node (oneCCL
  `_ipc` all-gather and reduce-scatter, 6 per layer: TP with sequence
  parallel), on the critical path, ~12% of the step. FSDP between the nodes
  shows no kernels; it appears as ~8,000 device-host copies per step and
  idle time, i.e. oneCCL stages inter-node traffic through host memory.
- XCCL lacks `split_group`, which TorchTitan's PP needs; `vit3d/compat.py`
  falls back to the pipeline group.
