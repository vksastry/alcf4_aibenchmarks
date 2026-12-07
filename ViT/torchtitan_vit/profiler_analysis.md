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

## 65B on 4 nodes

Rank 0, profiled step. TP 12 x FSDP 4 trains 4 samples a step, TP 4 x FSDP 12
trains 12, so compare shares, not milliseconds.

| | TP 12 x FSDP 4 | same, `CCL_ATL_HMEM=1` | TP 4 x FSDP 12 |
|---|---|---|---|
| Step | 21489 ms | 21554 ms | 65157 ms |
| GEMM | 6673 (31%) | 6607 (31%) | 19584 (30%) |
| Attention bwd | 5430 (25%) | 5404 (25%) | 17015 (26%) |
| Attention fwd | 2606 (12%) | 2472 (12%) | 8625 (13%) |
| Communication kernels | 3472 (16%) | 3381 (16%) | 11144 (17%) |
| Host-device copies | 1850 (9%): 5094 in, 4329 out | 1822 (9%): 5094 in, 4329 out | 1745 (3%): 5082 in, 4308 out |
| Exposed communication | 3120 (15%) | 3056 (14%) | 10642 (16%) |
| Idle | 2037 (9%) | 2364 (11%) | 5445 (8%) |
| TFLOPS per tile (run average) | 54.75 | 54.29 | 54.72 |

- `CCL_ATL_HMEM=1` on its own changed nothing: the same number of copies,
  the same time. oneCCL still stages inter-node traffic through host
  memory; the transport under it must also accept GPU buffers (Intel MPI
  with `I_MPI_OFFLOAD=1`, or oneCCL's libfabric transport,
  `CCL_ATL_TRANSPORT=ofi`). Both are in `configs/sweeps/large_extra.txt`.
- From 2 to 4 nodes (TP 12): copies go from 1354 to 1850 ms and barriers
  from 505 to 907 ms; fewer copies (~5,000 against ~8,000 each way) but
  longer ones.
- TP 4 x FSDP 12 adds kernels the TP 12 run does not have:
  `oneccl_allgatherv_large_main<bf16, 4, 3>` (1843 ms) and
  `oneccl_reduce_scatter_large_main<float, true, 2, 3>` (1384 ms). These
  are FSDP's collectives among the 3 tiles of its group on each node (the
  last template argument is the number of GPUs in the group: 6 for TP 12,
  2 for TP 4, 3 here); gradients are reduced in fp32. The part between
  nodes again shows as host copies. TP 4's own collectives (`_ipc`, 2 GPUs)
  take 6466 ms.
- Overall the two layouts are equally efficient (16% against 15% exposed
  communication, 54.7 TFLOPS both). TP 4 needs 35 GiB a tile against 27
  and the oneCCL workaround.

## Transport between nodes (4 nodes, TP 12 x FSDP 4)

Same model and nodes; only how oneCCL hands data between nodes changes.
oneCCL passes inter-node messages to Intel MPI (bundled in the venv) by
default, or drives libfabric (the network card library) itself with
`CCL_ATL_TRANSPORT=ofi`. `CCL_ATL_HMEM=1` lets oneCCL pass GPU memory to the
transport; Intel MPI accepts GPU memory only with `I_MPI_OFFLOAD=1`.

| Setting | TFLOPS | Step (s) | Copies in / out | Copy time | Barriers | Idle |
|---|---|---|---|---|---|---|
| default (MPI) | 54.75 | 21.11 | 5094 / 4329 | 1850 ms | 907 ms | 2037 ms |
| `CCL_ATL_HMEM=1` | 54.29 | 21.33 | 5094 / 4329 | 1822 ms | 844 ms | 2364 ms |
| `CCL_ATL_HMEM=1 I_MPI_OFFLOAD=1` | 55.32 | 20.90 | 5094 / 4329 | 1939 ms | 946 ms | 1693 ms |
| `CCL_ATL_HMEM=1 CCL_ATL_TRANSPORT=ofi` | 26.45 | 43.89 | 19823 / 19826 | 1618 ms | 1130 ms | 22711 ms |

- None of the MPI settings changes a single copy: the counts are identical,
  so GPU memory is never handed to the network directly. The 1% of the
  offload run is within run-to-run spread.
- oneCCL's own libfabric path is 2x slower: 4x the copies and 22.7 s of
  idle GPU (the CPU side of the transfers).
- The copy counts in and out differ (5094 against 4329) and are the same for
  TP 12 x FSDP 4 and TP 4 x FSDP 12 (5082 / 4308).
- `trace_summary.py --where` (default run): 8,437 of the copies, 1.35 s,
  carry 24.9 GB into and 17.4 GB out of GPU memory per step on rank 0, all
  issued by one thread with no PyTorch operation around it (oneCCL's
  worker). That volume matches FSDP's traffic between nodes (two all-gathers
  of the bf16 weight shards, one fp32 gradient reduce-scatter), so the
  copies are FSDP data staged through host memory. A few hundred ms more are
  on the main thread inside FSDP's all-gather copy-out and gradient wait.
- GPU idle (1.5 s in gaps >= 0.5 ms) is mostly waiting on FSDP all-gathers,
  above all the re-gather for the recompute in backward.
- The main thread spends 17.5 s of the 21.5 s step in
  `zeEventHostSynchronize`, i.e. waiting for the GPU: the CPU is not the
  bottleneck.

## Sending less between nodes (4 nodes, TP 12 x FSDP 4)

Per tile and step, FSDP moves its weight slice (65.2B / 12 = 5.4B numbers)
three times between nodes: gathered in bf16 for the forward (~11 GB),
gathered again for the recompute in backward (~11 GB), and gradients
reduce-scattered in fp32 (~22 GB).

| Setting | TFLOPS | Step (s) | Memory (GiB) | oneCCL copies | Bytes in / out | Copy time | Idle | Exposed comm |
|---|---|---|---|---|---|---|---|---|
| default | 54.75 | 21.11 | 26.7 | 8437 | 24.9 / 17.4 GB | 1350 ms | 2037 ms | 3120 ms |
| `VIT_FSDP_RESHARD=never` | 56.03 | 20.69 | 37.7 | 7801 | 15.3 / 14.8 GB | 959 ms | 1703 ms | 3219 ms |
| `VIT_REDUCE_DTYPE=bfloat16` | aborts after the first backward, with fused and per-tensor AdamW | | | | | | | |

- Keeping the gathered weights from forward to backward
  (`VIT_FSDP_RESHARD=never`) drops the second gather: 12 GB less through
  host memory (42 → 30 GB), as expected from the ~11 GB gather, for 11 GiB
  more memory a tile.
- The step gains 2%: 0.4 s less copying, 0.3 s less idle. Exposed
  communication stays at ~3.2 s; what is left is the forward gathers and the
  fp32 gradient reduce-scatter, the largest single transfer.
- bf16 gradient reduction would halve that transfer but aborts (no GPU page
  fault, so not memory); a PyTorch/XPU bug.

## 8 nodes: where the extra time goes

65B, TP 12 x FSDP, rank 0, profiled step:

| Nodes | Step | Through host memory | Exposed comm | GPU idle | Idle waiting on backward re-gather |
|---|---|---|---|---|---|
| 4 | 21.5 s | 42.3 GB, 1350 ms | 3120 ms | 2037 ms | |
| 8 | 22.4 s | 43.4 GB, 1249 ms | 3182 ms | 3303 ms | 1032 ms |

- Per tile, the bytes through host memory and the copy time do not grow with
  nodes; the GPU waits longer for them instead (+1.3 s idle).
- 1.03 s of the 2.6 s of idle gaps sit in the all-gathers of the recompute in
  backward (`_TriggerCheckpointRecomputeBackward > xccl:all_gather*`), the
  gather that `VIT_FSDP_RESHARD=never` removes; it gains 3% on 8 nodes
  against 2% on 4.

Base model (651M), profiled step:

| Layout | Step | Exposed comm | Barrier kernels | GPU idle | Idle in `FSDP::root_post_backward_callback` |
|---|---|---|---|---|---|
| FSDP 12, 1 node | 6.13 s | 143 ms | 103 ms | 38 ms | |
| HSDP 8 x 12 | 6.77 s | 269 ms | 228 ms | 687 ms | 531 ms |

- The 0.64 s HSDP loses on 8 nodes is mostly idle at the end of backward
  (531 ms), where FSDP waits for the last gradients to be all-reduced between
  nodes before the optimizer step; the rest is exposed comm and barriers.
- Only 0.7 GB per step goes through host memory (21 ms of copies): HSDP's
  traffic between nodes is small, but its last all-reduce has no compute left
  to hide behind.
- FSDP 96 runs with `CCL_SYCL_ALLGATHERV_SMALL_THRESHOLD=0` (RESULTS.md ⁷)
  and beats HSDP 8 x 12: 57.03 against 54.41 TFLOPS. FSDP's gradient
  reduce-scatter runs layer by layer during backward, while HSDP's
  all-reduce between nodes is left waiting at the end.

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
