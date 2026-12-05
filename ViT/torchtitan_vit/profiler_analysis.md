# Profiler analysis

Profiled steps from `VIT_PROFILE=1` runs, summarised with
`tools/trace_summary.py`. Summary tables: `RESULTS.md`, Profiler analysis.

## 65B on 2 nodes (TP 12 x FSDP 2)

d = 9216, L = 64, head_dim 128, 24,576 tokens, full remat. Rank 0, step 10:
20,965 ms; 55.8 TFLOPS per tile.

```
gemm               6815.4 ms   32.5% of step
attention_bwd      5351.1 ms   25.5% of step
comm               3062.1 ms   14.6% of step
attention_fwd      2712.4 ms   12.9% of step
memcpy             1353.7 ms    6.5% of step
elementwise         804.0 ms    3.8% of step
timeline: busy 19255.0 ms (91.8%), comm_exposed 2731.8 ms (13.0%), idle 1709.5 ms (8.2%)

6815.4 ms   1029x  gemm_kernel
5327.7 ms     64x  MhaBackward FAKernel<bf16, 128, 128, 128, 32, 4, 4, 4, false>
2712.4 ms    128x  XeFMHAFwdKernel
1267.1 ms    386x  oneccl_allgatherv_large_ipc<bf16, 4, 6>
1228.9 ms   1536x  oneccl_reduce_scatter_large_main<bf16, true, 4, 6>
 730.6 ms   7963x  Memcpy M2D (Host (User Allocated) -> Device)
 615.9 ms   7966x  Memcpy D2M (Device -> Host (User Allocated))
 504.9 ms   2692x  oneccl_invoke_barrier
```

About 75% of the 65B step is compute running at normal speed. The rest is
communication (about 13%) and time the GPU sits idle or copying data to and
from the host (about 14%).

**Compute runs as fast as on one node:**

| | Time | Share of step | Speed |
|---|---|---|---|
| GEMM | 6.8 s | 33% | ~157 TFLOPS, counting recompute |
| Attention backward | 5.4 s | 26% | ~56 TFLOPS |
| Attention forward | 2.7 s | 13% | ~87 TFLOPS (forward plus recompute) |

**Communication inside each node is TP:** 2.5 s, almost all of it exposed.
- All the communication kernels are oneCCL's `_ipc` versions, which only run
  inside a node.
- The counts match TP with sequence parallelism: 386 all-gathers is 6 per
  layer × 64 layers, and the 1536 reduce-scatters are those 384 split into
  4 chunks.
- TP collectives sit directly in the forward and backward computation, so
  they can't overlap with compute.
- At width 9216 this is the cost of TP 12. TP 4 on 4 nodes will show how it
  trades off.

**Communication between nodes is FSDP:** about 3 s, hidden as copies and idle
time.
- FSDP's all-gather and reduce-scatter across the two nodes don't show up as
  GPU kernels at all.
- Instead there are about 8,000 device-to-host and 8,000 host-to-device
  copies per step (1.35 s), 2,692 oneCCL barriers (0.5 s), and 1.7 s of idle
  GPU.
- This pattern means oneCCL copies traffic between nodes through host memory
  instead of letting the network card read GPU memory directly.

The host staging is the part worth fixing. oneCCL has an option to hand GPU
buffers straight to the network (`CCL_ATL_HMEM=1`); not yet tested here, and
it needs the venv's Intel MPI to support it on Aurora's network. Test: rerun
the 2-node TP 12 case with it set and compare memcpy, idle time and step
time.

## What each parallelism communicates

What is split, which collective oneCCL runs, and how much of the step it
cost. Inside a node the 12 tiles copy directly into each other's memory
(oneCCL `_ipc` kernels). Between nodes the data goes over the network card.

| Parallelism | What is split | Collective, and when | Hidden behind compute? |
|---|---|---|---|
| None (1 tile) | nothing | none | – |
| DDP | the batch; every tile holds the whole model | all-reduce of the gradients, once per step, in buckets during backward | yes, mostly |
| FSDP | the batch and the model's weights, gradients, optimizer state | all-gather of each layer's weights before its forward and again before its backward; reduce-scatter of its gradients after backward | yes, the next layer is fetched while this one computes |
| HSDP | FSDP inside a group, DDP between groups | FSDP's collectives inside the group, plus an all-reduce of gradients between groups | mostly |
| TP (with sequence parallel) | each layer's weight matrices; activations split by token outside attention/MLP | all-gather of activations before, reduce-scatter after, attention and MLP: 2 + 2 per layer forward, again in recompute and backward | no, the next matmul needs the result |
| CP, Ulysses | the tokens of one sample | all-to-all of q, k, v before attention and of the output after (and the reverse in backward) | no |
| CP, all-gather K/V | the tokens of one sample | all-gather of K and V before attention; reduce-scatter of their gradients in backward | no |
| PP | the layers, into stages | point-to-point send/recv of activations forward and of their gradients backward, per microbatch | the transfers are small; the cost is the bubble, stages idle waiting for each other |

Measured share of the step (d = 1536, L = 24, head_dim 64, 24,576 tokens,
1 node; step times differ because the samples per step differ: 12 for
DDP/FSDP/HSDP, 1 for TP 12 and CP 12):

| Layout | Step (ms) | Communication kernels (ms) | Copies (ms) | Communication share | TFLOPS |
|---|---|---|---|---|---|
| 1 tile | | | | | |
| DDP 12 | 9322 | 211 | 3 | 2% | 39.1 |
| FSDP 12 | 9311 | 235 | 3 | 3% | 39.2 |
| HSDP 2 x 6 | 9362 | 309 | 3 | 3% | 39.0 |
| TP 12 | 1169 | 201 | 2 | 17% | 28.6 |
| CP 12 Ulysses | 1840 | 40 | 73 | 6% | 22.2 |
| CP 12 all-gather K/V | 1079 | 162 | 3 | 15% | 29.9 |
| PP 2 x FSDP 6 | 13849 | 29 | 16 | <1% (bubble: step 49% longer than FSDP 12) | 26.3 |
| PP 4 x FSDP 3 | 21420 | 0 | 59 | <1% (bubble: step 2.3x FSDP 12) | 17.1 |

Across 2 nodes:

| Layout | Model | Inside the node | Between the nodes | TFLOPS |
|---|---|---|---|---|
| FSDP 24 | 1536 / 24 | – | FSDP all-gather / reduce-scatter (not profiled) | 58.8 |
| TP 12 x FSDP 2 | 9216 / 64 | TP: 2496 ms of `_ipc` kernels, exposed | FSDP: 1354 ms of host copies, 505 ms barriers, 1710 ms GPU idle | 55.8 |

Notes:
- CP Ulysses all-to-all and PP send/recv show up largely as copies, not as
  oneCCL kernels (73 ms and 16-59 ms), so their "communication kernels"
  column understates them.
- A 1-tile run of the base model (no communication at all) fits (~21 GiB
  activations + 10 GiB state) and would give the reference for every row:
  `TILES=1 scripts/aurora_sweep.sh <case file>` with a one-line case file.

## What the host-device copies are

A GPU tile has its own memory; the CPU has another. A "host-to-device"
copy moves data from CPU memory into GPU memory, "device-to-host" the other
way.

- Inside a node the tiles never go through the CPU: oneCCL copies straight
  from one tile's memory into another's. On one node a whole step has only
  36 small host-to-device copies (2.5 ms: the input batch and a few scalars).
- Between nodes the data has to cross the network. Ideally the network card
  reads straight out of GPU memory. Here, instead, each piece of FSDP data
  is copied from GPU memory into a CPU buffer (`D2M`, "Device -> Host (User
  Allocated)": a buffer oneCCL/MPI allocated), sent over the network from
  that buffer, and on the other node copied from a CPU buffer into GPU
  memory (`M2D`). That is ~8,000 copies each way per step, ~0.08 ms each,
  1.35 s in all, plus the CPU-side waiting around them (barriers, idle GPU).
- Why it is FSDP between nodes: the copies appear only in the 2-node run;
  all TP traffic is accounted for by the `_ipc` kernels; FSDP is the only
  traffic that crosses nodes in TP 12 x FSDP 2.
- To confirm per copy: `trace_summary.py --where` traces every copy back to
  the CPU thread and PyTorch operation that issued it (see below). Copies
  from oneCCL's own threads show as "(no PyTorch op)".

## Finding where the CPU and GPU stall

A stall is one side waiting for the other. The profiler trace has both the
CPU threads and the GPU queues on one clock.

- **GPU waiting for the CPU** (nothing to run): `timeline: idle` in
  `trace_summary.py`. `--where` splits it by what the main CPU thread was
  doing during each gap (`GPU idle by CPU activity`), e.g. an FSDP
  all-gather, the optimizer, a `.item()`.
- **CPU waiting for the GPU** (a synchronize, a blocking copy, waiting on a
  collective): `--where` lists the main thread's time inside runtime calls
  (`CPU blocked on the device`).
- **Who issued the copies**: `--where`, `copies by caller`.
- **One rank waiting for another** (a slow rank holds up a collective):
  long collective or barrier time on the fast ranks. Compare rank 0 with a
  rank on the other node, e.g. `rank12_trace.json.gz`.
- **By eye**: open the trace (`.json.gz`) in https://ui.perfetto.dev (it is
  read in the browser, not uploaded). GPU queues are the lower rows; gaps
  there, with the CPU row above showing what the host was doing, are the
  stalls.

```bash
T=outputs/sweep_large_2n/l_tp12_d9216_l64/profile_traces/iteration_10
python tools/trace_summary.py $T/rank0_trace.json.gz --where
python tools/trace_summary.py $T/rank12_trace.json.gz --where
```
