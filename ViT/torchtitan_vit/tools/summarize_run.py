"""Average the per-step metrics of one run and append them to a results CSV.

    python tools/summarize_run.py outputs/<run> [--warmup 5] [--csv results.csv]
    python tools/summarize_run.py --table results.csv

Reads ``train.log`` and ``run_info.txt`` written by ``scripts/aurora_run.sh``.
Steps up to ``--warmup`` (compilation, allocator and loader warm-up) are
dropped; the rest are averaged over steps and ranks:

- ``tps``, ``tflops``, ``mfu``: TorchTitan's per-device step metrics (mean and
  standard deviation). ``tflops_aggregate`` is the mean times the rank count.
- ``memory``: peak over steps and ranks. ``memory_states_gib`` is the share
  of it that is model state, computed: 16 bytes per parameter (fp32 weight,
  fp32 gradient, two AdamW moments) divided over the ranks that shard it
  (dp_shard * cp for FSDP, times tp and pp). ``memory_other_gib`` is the
  rest of the peak: activations, gathered weights and communication buffers.
- Figure of merit (ViT/README.md): ``FOM = b_s * L * (N^2 d + 6 d^2 N) / T``,
  computed as global samples/s times ``L (N^2 d + 6 d^2 N)``. Global samples/s
  is ``tps * ranks / N``: TorchTitan's tps is tokens per second per device,
  counting every rank of a DP replica. ``step_time_s`` is ``b_s`` over that.
- With ``VIT_PROFILE=1``, the last 4 steps (profiler warm-up and the recorded
  step) are left out of the averages, and the rank-0 trace is broken down by
  kernel category into the ``prof_*`` columns (tools/trace_summary.py),
  including ``prof_comm_exposed_ms`` (communication not hidden by compute)
  and ``prof_idle_ms`` (no kernel running).
- ``loader``, ``data_rate``, ``host_to_device``: the data-path lines, without
  the first window of each rank.

Writes ``summary.json`` next to the log and, with ``--csv``, appends one row.
``--table`` prints the latest row of each run (a rerun appends a new row).
Standard library only.
"""

import argparse
import csv
import glob
import json
import math
import os
import re
import statistics
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
NUMBER = r"(-?[\d,]*\.?\d+)"

STEP_FIELDS = {
    "step": re.compile(r"step:\s*" + NUMBER),
    "loss": re.compile(r"loss:\s*" + NUMBER),
    "memory_gib": re.compile(r"memory:\s*" + NUMBER + r"GiB"),
    "memory_pct": re.compile(r"memory:\s*[\d.]+GiB\(" + NUMBER + r"%\)"),
    "tps": re.compile(r"tps:\s*" + NUMBER),
    "tflops": re.compile(r"tflops:\s*" + NUMBER),
    "mfu": re.compile(r"mfu:\s*" + NUMBER + r"%"),
}
LOADER = re.compile(
    r"loader: (?:generate|read) " + NUMBER + r" ms/sample"
    r"(?: \(" + NUMBER + r" GB/s per worker\))?, preprocess " + NUMBER + r" ms/sample"
)
DATA_RATE = re.compile(r"data_rate: " + NUMBER + r" samples/s, " + NUMBER + r" GB/s")
H2D = re.compile(
    r"host_to_device: \d+ copies, [\d.]+ MiB/copy, " + NUMBER + r" ms/copy, "
    + NUMBER + r" GB/s"
)
MODEL = re.compile(r"vit3d model: (.*)")
ERROR = re.compile(r"(Error|error:|OutOfMemory|out of memory|Killed|BAD TERMINATION)")

COLUMNS = [
    "run", "status", "config", "nodes", "ranks", "flavor", "dim", "layers",
    "heads", "head_dim", "ffn", "params_m", "volume", "patch", "tokens_per_sample", "dp_replicate", "dp_shard", "tp", "cp", "cp_backend",
    "pp", "pp_microbatches", "samples_per_microbatch", "remat", "data",
    "steps_averaged", "tps_mean", "tps_std", "tflops_mean", "tflops_std",
    "tflops_aggregate", "mfu_mean", "global_batch", "samples_per_s",
    "step_time_s", "fom", "memory_peak_gib", "memory_peak_pct",
    "memory_states_gib", "memory_other_gib",
    "loss_first", "loss_last", "loader_stage1_ms", "loader_read_gbps_per_worker",
    "preprocess_ms", "data_rate_samples_s", "data_rate_gbps", "h2d_ms", "h2d_gbps",
    "prof_step_ms", "prof_attention_fwd_ms", "prof_attention_bwd_ms", "prof_gemm_ms",
    "prof_comm_ms", "prof_elementwise_ms", "prof_memcpy_ms", "prof_other_ms",
    "prof_busy_ms", "prof_comm_exposed_ms", "prof_idle_ms",
    "error",
]
PROFILE_CATEGORIES = [
    "attention_fwd", "attention_bwd", "gemm", "comm", "elementwise", "memcpy", "other",
]
TABLE_COLUMNS = [
    "run", "status", "dim", "layers", "head_dim", "params_m", "tokens_per_sample",
    "tp", "cp", "pp", "dp_replicate", "dp_shard", "remat", "tflops_mean",
    "step_time_s", "fom", "memory_peak_gib", "memory_states_gib",
    "prof_attention_bwd_ms", "prof_comm_exposed_ms", "prof_step_ms", "error",
]


def _num(text):
    return float(text.replace(",", ""))


def _mean(values):
    return statistics.mean(values) if values else None


def _std(values):
    return statistics.stdev(values) if len(values) > 1 else None


def read_run_info(run_dir):
    info, env = {}, {}
    path = os.path.join(run_dir, "run_info.txt")
    if not os.path.exists(path):
        return info, env
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("VIT_") and "=" in line:
                key, value = line.split("=", 1)
                env[key] = value
            else:
                for item in line.split():
                    if "=" in item:
                        key, value = item.split("=", 1)
                        info[key] = value
    return info, env


def tokens_per_sample(volume, patch):
    edges = [int(e) for e in volume.lower().split("x")]
    edges = edges * 3 if len(edges) == 1 else edges
    tokens = 1  # math.prod needs Python 3.8; the login nodes' python3 is older
    for e in edges:
        tokens *= e // patch
    return tokens


def summarize(run_dir, warmup):
    info, env = read_run_info(run_dir)
    ranks = int(info.get("ranks", 1))
    volume = env.get("VIT_VOLUME", "256")
    patch = int(env.get("VIT_PATCH", 8))
    pp = env.get("VIT_PP", "1")
    row = {
        "run": os.path.basename(os.path.normpath(run_dir)),
        "config": info.get("config", ""),
        "nodes": info.get("nodes", ""),
        "ranks": ranks,
        "flavor": env.get("VIT_FLAVOR", "large"),
        "volume": volume,
        "patch": patch,
        "tokens_per_sample": tokens_per_sample(volume, patch),
        "dp_replicate": env.get("VIT_DP_REPLICATE", "1"),
        "dp_shard": env.get("VIT_DP_SHARD", "-1"),
        "tp": env.get("VIT_TP", "1"),
        "cp": env.get("VIT_CP", "1"),
        "cp_backend": env.get("VIT_CP_BACKEND", "ulysses"),
        "pp": pp,
        "pp_microbatches": env.get("VIT_PP_MICROBATCHES", pp),
        "samples_per_microbatch": env.get("VIT_SAMPLES_PER_MICROBATCH", "1"),
        "remat": env.get("VIT_REMAT", "default"),
        "data": env.get("VIT_DATA", "hdf5"),
    }

    last_step = None
    if env.get("VIT_PROFILE") == "1":
        last_step = int(env.get("VIT_STEPS", 50)) - 4
        # Too few steps to leave any outside the profiler window: average
        # those rather than report none.
        if last_step <= warmup:
            last_step = None

    steps = {key: [] for key in STEP_FIELDS}
    model = {}
    losses, loader, data_rate, h2d = [], [], [], []
    last_error = ""
    log_path = os.path.join(run_dir, "train.log")
    if os.path.exists(log_path):
        with open(log_path, errors="replace") as f:
            for raw in f:
                line = ANSI.sub("", raw)
                if "step:" in line and "tps:" in line:
                    fields = {}
                    for key, pattern in STEP_FIELDS.items():
                        match = pattern.search(line)
                        if match:
                            fields[key] = _num(match.group(1))
                    if "step" not in fields or "tps" not in fields:
                        continue
                    # Non-final pipeline stages log a negative placeholder loss.
                    if fields.get("loss", -1) >= 0:
                        losses.append((fields["step"], fields["loss"]))
                    if fields["step"] <= warmup or (
                        last_step is not None and fields["step"] > last_step
                    ):
                        continue
                    for key, value in fields.items():
                        steps[key].append(value)
                    continue
                match = MODEL.search(line)
                if match and not model:
                    for item in match.group(1).split():
                        key, _, value = item.partition("=")
                        model[key] = value
                    continue
                match = LOADER.search(line)
                if match:
                    loader.append(match.groups())
                    continue
                match = DATA_RATE.search(line)
                if match:
                    data_rate.append(match.groups())
                    continue
                match = H2D.search(line)
                if match:
                    h2d.append(match.groups())
                    continue
                if ERROR.search(line):
                    last_error = line.strip()[-300:]

    # A run that died before training may have logged only to console.log.
    console_path = os.path.join(run_dir, "console.log")
    if not last_error and not steps["tps"] and os.path.exists(console_path):
        with open(console_path, errors="replace") as f:
            for line in f:
                if ERROR.search(line) and not line.startswith("summary"):
                    last_error = ANSI.sub("", line).strip()[-300:]

    # The first window of every rank includes warm-up; ranks interleave in
    # the log, so drop the first ``ranks`` lines of each data-path metric.
    # Short runs log one window per rank; keep it rather than report nothing.
    loader, data_rate, h2d = (
        lines[ranks:] if len(lines) > ranks else lines
        for lines in (loader, data_rate, h2d)
    )

    row["steps_averaged"] = len({int(s) for s in steps["step"]})
    row["status"] = "OK" if steps["tps"] else "FAILED"
    row["error"] = "" if steps["tps"] else last_error
    row["tps_mean"] = _mean(steps["tps"])
    row["tps_std"] = _std(steps["tps"])
    row["tflops_mean"] = _mean(steps["tflops"])
    row["tflops_std"] = _std(steps["tflops"])
    if row["tflops_mean"] is not None:
        row["tflops_aggregate"] = row["tflops_mean"] * ranks
    row["mfu_mean"] = _mean(steps["mfu"])
    row["memory_peak_gib"] = max(steps["memory_gib"], default=None)
    row["memory_peak_pct"] = max(steps["memory_pct"], default=None)
    if losses:
        losses.sort()
        row["loss_first"], row["loss_last"] = losses[0][1], losses[-1][1]
    row["loader_stage1_ms"] = _mean([_num(g[0]) for g in loader])
    row["loader_read_gbps_per_worker"] = _mean([_num(g[1]) for g in loader if g[1]])
    row["preprocess_ms"] = _mean([_num(g[2]) for g in loader])
    row["data_rate_samples_s"] = _mean([_num(g[0]) for g in data_rate])
    row["data_rate_gbps"] = _mean([_num(g[1]) for g in data_rate])
    row["h2d_ms"] = _mean([_num(g[0]) for g in h2d])
    row["h2d_gbps"] = _mean([_num(g[1]) for g in h2d])

    for key in ("dim", "layers", "heads", "head_dim", "ffn"):
        row[key] = model.get(key, "")
    row["params_m"] = model.get("params", "").rstrip("M")
    if row["tps_mean"] and model:
        tp, cp, pp = int(row["tp"]), int(row["cp"]), int(pp)
        dp = ranks // (tp * cp * pp)
        n, d, layers = row["tokens_per_sample"], int(model["dim"]), int(model["layers"])
        accumulation = int(row["pp_microbatches"]) if pp > 1 else 1
        row["global_batch"] = dp * int(row["samples_per_microbatch"]) * accumulation
        row["samples_per_s"] = row["tps_mean"] * ranks / n
        row["step_time_s"] = row["global_batch"] / row["samples_per_s"]
        row["fom"] = row["samples_per_s"] * layers * (n * n * d + 6 * d * d * n)
    if row["params_m"] and row["memory_peak_gib"] is not None:
        tp, cp, pp = int(row["tp"]), int(row["cp"]), int(pp)
        shard = int(row["dp_shard"])
        if shard == -1:
            shard = ranks // (int(row["dp_replicate"]) * tp * cp * pp)
        state_ranks = shard * cp * tp * pp if shard * cp > 1 else tp * pp
        row["memory_states_gib"] = float(row["params_m"]) * 1e6 * 16 / state_ranks / 2**30
        row["memory_other_gib"] = row["memory_peak_gib"] - row["memory_states_gib"]

    traces = sorted(glob.glob(os.path.join(run_dir, "profile_traces", "*", "rank0_*")))
    if traces:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from trace_summary import breakdown

        try:
            by_cat, step_ms, _, timeline = breakdown(traces[-1])
            row["prof_step_ms"] = step_ms
            for category in PROFILE_CATEGORIES:
                row[f"prof_{category}_ms"] = by_cat.get(category, 0.0)
            for key, ms in timeline.items():
                row[f"prof_{key}_ms"] = ms
        except (OSError, ValueError, KeyError) as e:
            print(f"summary: cannot read {traces[-1]}: {e}", file=sys.stderr)
    return row


def _fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4g}" if abs(value) < 1e4 else f"{value:.0f}"
    return str(value)


def print_table(csv_path):
    with open(csv_path) as f:
        latest = {}
        for r in csv.DictReader(f, restval=""):
            latest.pop(r["run"], None)
            latest[r["run"]] = r
    rows = list(latest.values())
    if not rows:
        return
    for r in rows:
        r["error"] = (r.get("error") or "")[-80:]
    width = {c: max(len(c), *(len(r.get(c) or "") for r in rows)) for c in TABLE_COLUMNS}
    print("  ".join(c.ljust(width[c]) for c in TABLE_COLUMNS))
    for r in rows:
        print("  ".join((r.get(c) or "").ljust(width[c]) for c in TABLE_COLUMNS))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", nargs="?", help="Run output directory")
    parser.add_argument("--warmup", type=int, default=5, help="Steps to drop")
    parser.add_argument("--csv", help="Append the summary as a row of this CSV")
    parser.add_argument("--table", metavar="CSV", help="Print a results CSV and exit")
    args = parser.parse_args()
    if args.table:
        print_table(args.table)
        return
    if not args.run_dir:
        parser.error("run_dir is required")

    row = summarize(args.run_dir, args.warmup)
    with open(os.path.join(args.run_dir, "summary.json"), "w") as f:
        json.dump(row, f, indent=2)
    if args.csv:
        old_rows = []
        if os.path.exists(args.csv) and os.path.getsize(args.csv):
            with open(args.csv, newline="") as f:
                reader = csv.DictReader(f, restval="")
                if reader.fieldnames != COLUMNS:
                    # Written by an older version: rewrite it with the new columns.
                    old_rows = list(reader)
                else:
                    old_rows = None
        with open(args.csv, "a" if old_rows is None else "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
            if old_rows is not None:
                writer.writeheader()
                writer.writerows(old_rows)
            writer.writerow({k: _fmt(row.get(k)) for k in COLUMNS})

    if row["status"] == "OK":
        print(
            f"summary ({row['steps_averaged']} steps after {args.warmup} warm-up, "
            f"{row['ranks']} ranks): tps {_fmt(row['tps_mean'])} "
            f"+- {_fmt(row['tps_std'])}, tflops/device {_fmt(row['tflops_mean'])}, "
            f"tflops total {_fmt(row['tflops_aggregate'])}, "
            f"step {_fmt(row.get('step_time_s'))} s, FOM {_fmt(row.get('fom'))}, "
            f"peak memory {_fmt(row['memory_peak_gib'])} GiB, "
            f"data_rate {_fmt(row['data_rate_samples_s'])} samples/s, "
            f"h2d {_fmt(row['h2d_gbps'])} GB/s"
        )
    else:
        print(f"summary: FAILED, no steps after warm-up. {row['error']}", file=sys.stderr)


if __name__ == "__main__":
    main()
