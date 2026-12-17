#!/bin/bash
#PBS -q debug
#PBS -l select=1
#PBS -l walltime=01:00:00
#PBS -l filesystems=home:flare
#PBS -j oe
#PBS -N vit_sweep
#
# Batch job that runs sweep case files on the nodes it gets: cd to the code,
# set the environment, run each case with scripts/aurora_sweep.sh (cases
# already in SWEEP_OUT/results.csv are skipped, so resubmitting the same
# command resumes). Submit from the torchtitan_vit directory; -A is required,
# -q / -l select / -l walltime override the defaults above:
#
#   qsub -A <project> -q debug -l select=1 \
#     -v CASES=configs/sweeps/context_65b.txt,SWEEP_OUT=outputs/ctx_1n \
#     scripts/pbs_sweep.sh
#   qsub -A <project> -q debug-scaling -l select=4 \
#     -v CASES=configs/sweeps/context_65b.txt,ONLY='c110k_.*',SWEEP_OUT=outputs/ctx_4n \
#     scripts/pbs_sweep.sh
#
# Variables (-v, comma separated):
#   CASES      case files, colon separated (required)
#   SWEEP_OUT  results directory (default outputs/<job name>_<nodes>n_<job id>)
#   ONLY       regular expression; run only the cases whose names match it
#   VIT_VENV   venv (default below), VIT_HOME code directory (default: where
#              qsub was run), and any aurora_sweep.sh override (STEPS,
#              CASE_TIMEOUT, STALL_TIMEOUT, ...) or VIT_* setting
# Output: the PBS log (<job name>.o<id>) in the submit directory, and per case
# console.log / train.log / summary.json under SWEEP_OUT.
set -eo pipefail

VIT_HOME=${VIT_HOME:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}
cd "${VIT_HOME}"
if [[ ! -f vit3d/recipes.py ]]; then
  echo "no vit3d/ in ${VIT_HOME}; submit from torchtitan_vit or set VIT_HOME" >&2; exit 1
fi
export VIT_VENV=${VIT_VENV:-/flare/datascience/vsastry/alcf4_benchmarks/TT/.venv_nightly}
if [[ -z ${CASES:-} ]]; then
  echo "set CASES, e.g. qsub -v CASES=configs/sweeps/large.txt scripts/pbs_sweep.sh" >&2; exit 1
fi
IFS=: read -ra FILES <<< "${CASES}"

NODES=$(sort -u "${PBS_NODEFILE:-/dev/null}" | wc -l)
SWEEP_OUT=${SWEEP_OUT:-outputs/${PBS_JOBNAME:-sweep}_${NODES}n_${PBS_JOBID%%.*}}
[[ ${SWEEP_OUT} == /* ]] || SWEEP_OUT=${PWD}/${SWEEP_OUT}
export SWEEP_OUT
mkdir -p "${SWEEP_OUT}"

if [[ -n ${ONLY:-} ]]; then
  selected=${SWEEP_OUT}/selected_cases.txt
  if ! grep -hE "^(${ONLY})[[:space:]]" "${FILES[@]}" > "${selected}"; then
    echo "no case in ${CASES} matches ONLY=${ONLY}" >&2; exit 1
  fi
  FILES=("${selected}")
fi

echo "job ${PBS_JOBID:-none} queue ${PBS_QUEUE:-?} nodes ${NODES} start $(date)"
echo "code ${VIT_HOME} ($(git rev-parse --short HEAD 2>/dev/null || echo no git))"
echo "cases ${FILES[*]} -> ${SWEEP_OUT}"
status=0
scripts/aurora_sweep.sh "${FILES[@]}" || status=$?
echo "end $(date), sweep exit ${status}"
exit ${status}
