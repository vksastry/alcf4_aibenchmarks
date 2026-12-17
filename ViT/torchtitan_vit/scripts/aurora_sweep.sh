#!/bin/bash
# Throughput sweeps of the 3D ViT on Aurora. Run from an interactive job
# (qsub -I) in the torchtitan_vit directory, venv not activated:
#
#   scripts/aurora_sweep.sh configs/sweeps/layouts.txt     # one case file
#   scripts/aurora_sweep.sh configs/sweeps/model.txt configs/sweeps/context.txt
#   scripts/aurora_sweep.sh all                            # first pass (head_dim 64 base)
#   scripts/aurora_sweep.sh hd128                          # scaling pass A, B, C
#
# A case file has one case per line, "<name> [VIT_X=value ...]", on top of the
# base problem set here (dim 1536, 24 layers, head_dim 64, 24,576 tokens,
# synthetic data). Case files (configs/sweeps/): first pass ("all"): layouts,
# head_dim, model, context; scaling pass at head_dim 128 ("hd128"):
# model_hd128 (A, model size), context_hd128 (B, context length), maxfit
# (C, largest model per layout on a node). Each case is one scripts/aurora_run.sh run; its metrics, averaged
# over the steps after WARMUP, go to summary.json in the case directory and as
# one row to <sweep dir>/results.csv (throughput, step time, FOM, memory, data
# path, and the kernel breakdown of a profiled step). A failed case is
# recorded and the sweep continues; Ctrl-C stops the case and the sweep.
#
# Sessions of limited length: give every session the same SWEEP_OUT and the
# same command; cases already in its results.csv are skipped, so each session
# starts where the last one stopped (the case cut off by the session end has
# no row and runs again):
#   SWEEP_OUT=outputs/sweep_all scripts/aurora_sweep.sh all
#
# Overrides, from the command line:
#   TILES (12), STEPS (20), WARMUP (5), PROFILE (1), CASE_TIMEOUT (2400 s),
#   STALL_TIMEOUT (600 s: a case whose logs stop growing this long is stopped
#   and recorded FAILED; an out-of-memory XPU run can hang instead of failing),
#   LOG_LIMIT_MB (1024: a case whose logs grow past this is stopped and its
#   logs cut to their first and last 10 MB; oneCCL can repeat an error forever),
#   SWEEP_OUT (output directory; reuse it to resume), RETRY_FAILED (0; 1 reruns
#   FAILED cases), any VIT_* (applies to every case unless the
#   case line sets it), e.g. VIT_REMAT=full scripts/aurora_sweep.sh all
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if (( $# == 0 )); then
  echo "usage: $0 <case file>... | all | hd128" >&2; exit 1
fi
if [[ $1 == all ]]; then
  set -- "${HERE}"/configs/sweeps/{layouts,head_dim,model,context}.txt
elif [[ $1 == hd128 ]]; then
  set -- "${HERE}"/configs/sweeps/{model_hd128,context_hd128,maxfit}.txt
fi
for file in "$@"; do
  [[ -f ${file} ]] || { echo "no case file ${file}" >&2; exit 1; }
done

TILES=${TILES:-12}
STEPS=${STEPS:-20}
WARMUP=${WARMUP:-5}
PROFILE=${PROFILE:-1}
CASE_TIMEOUT=${CASE_TIMEOUT:-2400}
STALL_TIMEOUT=${STALL_TIMEOUT:-600}
LOG_LIMIT_MB=${LOG_LIMIT_MB:-1024}
# Base problem; case lines override any of these.
export VIT_DATA=${VIT_DATA:-synthetic}
export VIT_FLAVOR=${VIT_FLAVOR:-w1536}
export VIT_DIM=${VIT_DIM:-1536}
export VIT_LAYERS=${VIT_LAYERS:-24}
export VIT_HEAD_DIM=${VIT_HEAD_DIM:-64}
export VIT_VOLUME=${VIT_VOLUME:-192x256x256}
export VIT_PATCH=${VIT_PATCH:-8}

NAME=$(basename "$1" .txt); (( $# > 1 )) && NAME=multi
OUT=${SWEEP_OUT:-${HERE}/outputs/sweep_${NAME}_${TILES}tiles_$(date +%Y%m%d_%H%M%S)}
CSV=${OUT}/results.csv
mkdir -p "${OUT}"
# The summaries use only the standard library; prefer the venv's Python 3.12.
PYTHON=${VIT_VENV:+${VIT_VENV}/bin/python}

# Ctrl-C stops the running case (timeout passes the signal to its process
# group, which includes mpiexec and the ranks) and the whole sweep.
CASE_PID=
stop_sweep() {
  echo "sweep interrupted; stopping the running case" >&2
  [[ -n ${CASE_PID} ]] && kill -TERM "${CASE_PID}" 2>/dev/null && wait "${CASE_PID}"
  # Ranks started by PALS may outlive mpiexec.
  pkill -KILL -u "${USER}" -f "torchtitan.train --module vit3d" 2>/dev/null
  exit 130
}
trap stop_sweep INT TERM

run_case() {  # run_case <name> [VIT_X=value ...]
  local name=$1; shift
  local dir=${OUT}/${name}
  mkdir -p "${dir}"
  # Rows for this case before it runs (a FAILED row when retrying).
  local rows_before
  # grep -c prints nothing when results.csv does not exist yet.
  rows_before=$(grep -c "^${name}," "${CSV}" 2>/dev/null); rows_before=${rows_before:-0}
  echo "=== ${name}: $*"
  # timeout puts the case in its own process group, out of reach of Ctrl-C;
  # run it in the background so the trap can stop it. stdin is /dev/null so
  # mpiexec cannot consume the case file being read.
  env VIT_STEPS="${STEPS}" VIT_WARMUP="${WARMUP}" VIT_PROFILE="${PROFILE}" \
      VIT_OUT="${dir}" VIT_RESULTS_CSV="${CSV}" "$@" \
    timeout "${CASE_TIMEOUT}" "${HERE}/scripts/aurora_run.sh" "${TILES}" vit3d_scaling \
    < /dev/null > "${dir}/console.log" 2>&1 &
  CASE_PID=$!
  # Watchdog: stop the case if its logs have not grown for STALL_TIMEOUT
  # (a rank out of device memory, or a hang in oneCCL, can stall every rank).
  # timeout leads the case's process group, so -PID reaches mpiexec too.
  local flooded=0 last size why=
  while kill -0 "${CASE_PID}" 2>/dev/null; do
    sleep 20
    last=$(stat -c %Y "${dir}/console.log" "${dir}/train.log" 2>/dev/null | sort -n | tail -n 1)
    size=$(stat -c %s "${dir}/console.log" 2>/dev/null)
    why=
    if [[ -n ${last} ]] && (( $(date +%s) - last > STALL_TIMEOUT )); then
      why="no log output for ${STALL_TIMEOUT} s"
    elif (( ${size:-0} > LOG_LIMIT_MB * 1048576 )); then
      flooded=1; why="log over ${LOG_LIMIT_MB} MB"
    fi
    if [[ -n ${why} ]]; then
      kill -TERM -- "-${CASE_PID}" 2>/dev/null
      sleep 30
      kill -KILL -- "-${CASE_PID}" 2>/dev/null
      # Ranks started by PALS may outlive mpiexec.
      pkill -KILL -u "${USER}" -f "torchtitan.train --module vit3d" 2>/dev/null
      if (( flooded )); then
        local f
        for f in "${dir}/console.log" "${dir}/train.log"; do
          [[ -f ${f} ]] || continue
          { head -c 10M "${f}"; echo; echo "[... cut by aurora_sweep.sh ...]"; tail -c 10M "${f}"; } > "${f}.cut"
          mv "${f}.cut" "${f}"
        done
      fi
      echo "Error: ${why}; case stopped by aurora_sweep.sh" >> "${dir}/console.log"
      break
    fi
  done
  wait "${CASE_PID}"
  local status=$?
  CASE_PID=
  [[ -n ${why} ]] && echo "stopped: ${why}" >&2
  # aurora_run.sh writes the CSV row itself; record cases that never got that
  # far (the summary then takes the error from console.log), including a
  # retried case whose earlier FAILED row is still there.
  local rows_after
  rows_after=$(grep -c "^${name}," "${CSV}" 2>/dev/null)
  if (( ${rows_after:-0} <= rows_before )); then
    "${PYTHON:-python3}" "${HERE}/tools/summarize_run.py" "${dir}" --csv "${CSV}" \
      >> "${dir}/console.log" 2>&1
    echo "exit ${status}, no summary from the run; see ${dir}/console.log" >&2
  fi
  tail -n 1 "${dir}/console.log"
}

{
  echo "tiles=${TILES} steps=${STEPS} warmup=${WARMUP} profile=${PROFILE}"
  env | grep '^VIT_' | sort
  echo "case files: $*"
} | tee "${OUT}/sweep_info.txt"
cat "$@" > "${OUT}/cases.txt"

# Resume: a case that already has a row in results.csv (OK, or FAILED unless
# RETRY_FAILED=1) is skipped, so rerunning the same command with the same
# SWEEP_OUT in a new session continues with the first case not yet done.
case_done() {
  local status
  status=$(grep "^$1," "${CSV}" 2>/dev/null | tail -n 1 | cut -d, -f2)
  [[ ${status} == OK || (${status} == FAILED* && ${RETRY_FAILED:-0} != 1) ]]
}
total=0; done_count=0; next=
for file in "$@"; do
  while read -r name args; do
    [[ -z ${name} || ${name} == \#* ]] && continue
    total=$((total + 1))
    if case_done "${name}"; then done_count=$((done_count + 1)); else next=${next:-${name}}; fi
  done < "${file}"
done
echo "${done_count} of ${total} cases already done in ${OUT}; next: ${next:-none}"

for file in "$@"; do
  while read -r name args; do
    [[ -z ${name} || ${name} == \#* ]] && continue
    case_done "${name}" && continue
    # shellcheck disable=SC2086  # args are VIT_X=value words
    run_case "${name}" ${args}
  done < "${file}"
done

echo
echo "results: ${CSV}"
"${PYTHON:-python3}" "${HERE}/tools/summarize_run.py" --table "${CSV}"
