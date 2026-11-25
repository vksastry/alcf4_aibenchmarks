#!/bin/bash
#PBS -A <project>
#PBS -q debug
#PBS -l walltime=00:30:00
#PBS -l filesystems=home:flare
#PBS -l select=1
#PBS -j oe
#
# Run the 3D ViT benchmark on Aurora: one rank per GPU tile, on every node of
# the job. The same script works both ways:
#
#   On a compute node (qsub -I), from the torchtitan_vit directory:
#     VIT_VENV=/path/venv scripts/aurora_run.sh <tiles per node> <config>
#     VIT_VENV=/path/venv scripts/aurora_run.sh 1 vit3d_debug
#     VIT_VENV=/path/venv VIT_DATA=synthetic VIT_CP=12 scripts/aurora_run.sh 12 vit3d_scaling
#
#   As a batch job, submitted from the torchtitan_vit directory (set the
#   #PBS -A line above first; arguments go in -v as TILES and CONFIG):
#     qsub -v VIT_VENV=/path/venv,TILES=1,CONFIG=vit3d_debug scripts/aurora_run.sh
#     qsub -l select=2 -q debug-scaling \
#       -v VIT_VENV=/path/venv,VIT_DATA=synthetic,VIT_CP=24 scripts/aurora_run.sh
#
# VIT_CMD runs another Python script on every rank instead of training, with
# the same environment, e.g. VIT_CMD="tools/repro_allgather.py" (repro_*.py).
#
# Defaults: 12 tiles per node, config vit3d_scaling. Configs are the functions
# in vit3d/recipes.py; VIT_* variables (problem size, parallelism, data) reach
# every rank, see vit3d_scaling. VIT_VENV must hold a PyTorch XPU nightly and
# TorchTitan at the pinned commit (README.md). Output goes to
# outputs/<config>_<tiles>tiles_<time>/ unless VIT_OUT is set; summary.json
# there holds the metrics averaged over the steps after VIT_WARMUP (5).
set -eo pipefail

TILES=${1:-${TILES:-12}}
CONFIG=${2:-${CONFIG:-vit3d_scaling}}
if (( TILES < 1 || TILES > 12 )); then
  echo "tiles per node must be 1-12 (an Aurora node has 12 tiles)" >&2; exit 1
fi
if [[ -z ${VIT_VENV} ]]; then
  echo "set VIT_VENV to the venv with the PyTorch XPU nightly and TorchTitan" >&2; exit 1
fi
# Submitted directly, PBS runs a spooled copy of this script, so locate the
# code from the submit directory; run by path (also inside a batch job, e.g.
# from scripts/pbs_sweep.sh), use the script's own directory.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ! -f ${HERE}/vit3d/recipes.py && ${PBS_ENVIRONMENT:-} == PBS_BATCH ]]; then
  HERE=${PBS_O_WORKDIR}
fi
if [[ ! -f ${HERE}/vit3d/recipes.py ]]; then
  echo "cannot find vit3d/ in ${HERE}; run or submit from the torchtitan_vit directory" >&2; exit 1
fi
cd "${HERE}"
OUT=${VIT_OUT:-${HERE}/outputs/${CONFIG}_${TILES}tiles_$(date +%Y%m%d_%H%M%S)}

# Environment. The frameworks module only provides Python 3.12; its packages
# are kept out (unset PYTHONPATH, venv without system site-packages), and the
# venv's Intel runtime (libsycl, libur_loader) must come before the system
# oneAPI on LD_LIBRARY_PATH, or torch fails to import.
type module >/dev/null 2>&1 || source /etc/profile
# Pick Aurora's PALS mpiexec before the venv is activated: the XPU wheels
# install an Intel MPI (Hydra) mpiexec into the venv, which shadows it.
MPIEXEC=${VIT_MPIEXEC:-$(command -v mpiexec)}
# Compare resolved paths: /flare is a symlink to /lus/flare, and the venv may
# be on PATH under either name.
if [[ $(readlink -f "${MPIEXEC}") == "$(readlink -f "${VIT_VENV}")"/* ]]; then
  echo "mpiexec resolves to the venv (${MPIEXEC}); set VIT_MPIEXEC to Aurora's" \
    "PALS mpiexec, e.g. /opt/cray/pals/1.8/bin/mpiexec" >&2; exit 1
fi
#module load frameworks
export VIT_VENV=/flare/datascience/vsastry/alcf4_benchmarks/TT/.venv_nightly
unset PYTHONPATH
source "${VIT_VENV}/bin/activate"
export LD_LIBRARY_PATH="${VIT_VENV}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
# Across nodes: the venv bundles Intel MPI with its own libfabric, which has
# no cxi (Slingshot) provider, so MPI_Init fails ("OFI fi_getinfo() failed").
# Put Aurora's libfabric ahead of it. One node uses shared memory and needs
# none of this, so single-node runs are left as they were.
if [[ -n ${PBS_NODEFILE:-} ]] && (( $(sort -u "${PBS_NODEFILE}" | wc -l) > 1 )); then
  LIBFABRIC=${VIT_LIBFABRIC:-$(ls -d /opt/cray/libfabric/*/lib64 | sort -V | tail -n 1)}
  export LD_LIBRARY_PATH="${LIBFABRIC}:${LD_LIBRARY_PATH}"
  export FI_PROVIDER=${FI_PROVIDER:-cxi}
  export FI_CXI_DEFAULT_CQ_SIZE=${FI_CXI_DEFAULT_CQ_SIZE:-131072}
  export FI_MR_CACHE_MONITOR=${FI_MR_CACHE_MONITOR:-userfaultfd}
fi
export PYTHONPATH="${HERE}"
# One device per tile (12 per node); COMPOSITE shows one per GPU (6), and
# ranks 6-11 then find no device.
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
# Loader workers hand batches back over AF_UNIX sockets created in TMPDIR,
# whose path is limited to 107 characters; the per-job PBS TMPDIR is longer.
export TMPDIR=/tmp
# oneCCL warns on every grouped send/recv ("explicit dependencies are not
# supported for group calls"); keep errors only. Set CCL_LOG_LEVEL=warn to see them.
export CCL_LOG_LEVEL=${CCL_LOG_LEVEL:-error}
# oneCCL's small all-gather kernel returns wrong data, with no error reaching
# PyTorch, for 1-byte types at 57,345-65,536 bytes per rank (FSDP over 96
# tiles hit it; tools/repro_allgather.py shows it on one node). Skip that
# kernel; no measurable cost (1 node 59.26 vs 59.19 TFLOPS, 8 nodes it is what
# made FSDP 96 run). Set CCL_SYCL_ALLGATHERV_SMALL_THRESHOLD to override.
export CCL_SYCL_ALLGATHERV_SMALL_THRESHOLD=${CCL_SYCL_ALLGATHERV_SMALL_THRESHOLD:-0}

# Rendezvous for torch.distributed.
if [[ -n ${PBS_NODEFILE:-} ]]; then
  NNODES=$(sort -u "${PBS_NODEFILE}" | wc -l)
  export MASTER_ADDR=$(head -n 1 "${PBS_NODEFILE}")
else
  NNODES=1
  export MASTER_ADDR=$(hostname)
fi
export MASTER_PORT=${MASTER_PORT:-29500}
export WORLD_SIZE=$(( NNODES * TILES ))
export VIT_CONFIG=${CONFIG} VIT_OUT_DIR=${OUT}

# One CPU range per tile, on the socket local to that tile (tiles 0-5 on
# socket 0, 6-11 on socket 1); each rank's loader workers share its range.
RANGES=(1-8 9-16 17-24 25-32 33-40 41-48 53-60 61-68 69-76 77-84 85-92 93-100)
BIND="list:$(IFS=:; echo "${RANGES[*]:0:${TILES}}")"

mkdir -p "${OUT}"
{
  echo "config=${CONFIG} nodes=${NNODES} tiles/node=${TILES} ranks=${WORLD_SIZE}"
  echo "output=${OUT}"
  echo "torch=$(python -c 'import torch; print(torch.__version__)' 2>/dev/null)"
  echo "mpiexec=${MPIEXEC}"
  echo "libfabric=${LIBFABRIC:-venv} FI_PROVIDER=${FI_PROVIDER:-}"
  env | grep -E '^(VIT_|CCL_|FI_|I_MPI_)' | sort || true
} | tee "${OUT}/run_info.txt"

# The launcher gives each rank its global and local rank under PALS, PMIx or
# PMI names depending on the MPI stack; LOCAL_RANK picks the tile.
status=0
"${MPIEXEC}" -n "${WORLD_SIZE}" --ppn "${TILES}" --cpu-bind="${BIND}" \
  bash -c 'export RANK=${PALS_RANKID:-${PMIX_RANK:-${PMI_RANK:-}}}
           export LOCAL_RANK=${PALS_LOCAL_RANKID:-${MPI_LOCALRANKID:-${PMI_LOCAL_RANK:-}}}
           if [[ -z ${RANK} || -z ${LOCAL_RANK} ]]; then
             echo "mpiexec set no rank variables; rank-related environment:" >&2
             env | grep -E "^(PALS|PMIX|PMI|MPI_LOCAL)" | sort >&2
             exit 1
           fi
           if [[ -n ${VIT_CMD:-} ]]; then exec python ${VIT_CMD}; fi
           exec python -m torchtitan.train --module vit3d.recipes \
             --config "${VIT_CONFIG}" --output-dir "${VIT_OUT_DIR}"' \
  2>&1 | tee "${OUT}/train.log" || status=$?

# Average the step metrics after VIT_WARMUP steps into OUT/summary.json, and
# append a row to VIT_RESULTS_CSV if set (scripts/aurora_sweep.sh sets it).
[[ -n ${VIT_CMD:-} ]] || python "${HERE}/tools/summarize_run.py" "${OUT}" --warmup "${VIT_WARMUP:-5}" \
  ${VIT_RESULTS_CSV:+--csv "${VIT_RESULTS_CSV}"} || true
exit ${status}
