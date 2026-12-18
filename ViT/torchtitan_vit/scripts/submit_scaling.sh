#!/bin/bash
# Submit the scaling runs as batch jobs (scripts/pbs_sweep.sh), one qsub per
# stage. Run from the torchtitan_vit directory:
#
#   PROJECT=<project> scripts/submit_scaling.sh <stage>... [--dry]
#
# Stages (queue, nodes, cases; est. time):
#   Ladder (configs/sweeps/ladder.txt): each parallelism alone across nodes,
#   then pairs, then the 65B flagship; run in this order:
#   l1_1    debug          1  FSDP, TP 12, CP 12 (all-gather K/V, Ulysses)  ~15 min
#   l1_2    debug          2  same at 24-way                               ~30 min
#   l1_4    debug-scaling  4  same at 48-way                               ~30 min
#   l2_2    debug          2  TP 12 x FSDP, CP 12 x FSDP (both), TP 12 x CP 2  ~30 min
#   l2_4    debug-scaling  4  same on 4 nodes                              ~30 min
#   l3_4    debug-scaling  4  65B: TP 12 x FSDP 4 (control); CP 12 x FSDP 4
#                             at 110,592 tokens (Ulysses, all-gather K/V)  ~45 min
#   p0      debug-scaling  4  check_multinode.txt (5 checks, in order)  ~35 min
#   pw      debug-scaling 8, 16  65B TP 12 x FSDP at 24,576 tokens (no CP),
#           HSDP and FSDP-all; NODE_COUNTS="8 16" by default    ~25 min each
#   p1      debug-scaling  4  flagship.txt (3 layouts) + c9k, c64k      ~50 min
#   p2_8    debug-scaling  8  c249k_cp8 + m146b_8n                      ~35 min
#   p2_16   debug-scaling 16  c498k_cp16 + m271b_16n                    ~45 min
#   p4_1    debug          1  m22b_1n                                   ~15 min
#   p4_2    debug          2  m46b_2n                                   ~20 min
#   p2_1m   prod          32  c1m_cp32 (1,032,192 tokens)               ~40 min
#   p3      prod  64..2048    f65_tp12_cp4, one job per node count
#           (NODE_COUNTS="64 128 256 512 1024 2048" by default)
#
# debug and debug-scaling run one job per user at a time. CHAIN=1 submits all
# jobs of a call at once, each held until the previous one ends (qsub -W
# depend=afterany); if the queue refuses a second queued job, use WAIT=1
# instead: submit one, wait (polling qstat) until it ends, submit the next.
# Run WAIT=1 under nohup on a login node so it survives logout:
#   WAIT=1 nohup scripts/submit_scaling.sh p1 p2_8 p2_16 > submit.log 2>&1 &
# Every job
# writes to outputs/<stage>_<nodes>n; resubmitting a stage resumes it (cases
# already in its results.csv are skipped). Override QUEUE or WALLTIME per call.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${PROJECT:?set PROJECT=<allocation>}"
DRY=0; STAGES=()
for a in "$@"; do [[ $a == --dry ]] && DRY=1 || STAGES+=("$a"); done
(( ${#STAGES[@]} )) || { sed -n '2,36p' "$0"; exit 1; }
S=configs/sweeps
prev=

submit() {  # submit <stage> <queue> <nodes> <walltime> <cases> <only> [extra -v]
  local stage=$1 queue=${QUEUE:-$2} nodes=$3 wall=${WALLTIME:-$4} cases=$5 only=$6 extra=${7:-}
  local vars="CASES=${cases},ONLY=${only},SWEEP_OUT=outputs/${stage}_${nodes}n${extra:+,${extra}}"
  local cmd=(qsub -A "${PROJECT}" -q "${queue}" -l "select=${nodes}" -l "walltime=${wall}"
             -N "vit_${stage}" -v "${vars}")
  [[ ${CHAIN:-0} == 1 && -n ${prev} ]] && cmd+=(-W "depend=afterany:${prev}")
  cmd+=(scripts/pbs_sweep.sh)
  echo "${cmd[*]}"
  if (( ! DRY )); then
    prev=$("${cmd[@]}"); echo "  -> ${prev} $(date +%T)"
    if [[ ${WAIT:-0} == 1 ]]; then
      while qstat "${prev}" > /dev/null 2>&1; do sleep 60; done
      echo "  ${prev} ended $(date +%T)"
    fi
  fi
}

for stage in "${STAGES[@]}"; do
  case ${stage} in
    l1_1)  submit l1 debug 1 01:00:00 "${S}/ladder.txt" 'l1_.*_1n' 'PROFILE=0,STALL_TIMEOUT=420' ;;
    l1_2)  submit l1 debug 2 01:00:00 "${S}/ladder.txt" 'l1_.*_2n' 'PROFILE=0,STALL_TIMEOUT=420' ;;
    l1_4)  submit l1 debug-scaling 4 01:00:00 "${S}/ladder.txt" 'l1_.*_4n' 'PROFILE=0,STALL_TIMEOUT=420' ;;
    l2_2)  submit l2 debug 2 01:00:00 "${S}/ladder.txt" 'l2_.*_2n' 'PROFILE=0,STALL_TIMEOUT=420' ;;
    l2_4)  submit l2 debug-scaling 4 01:00:00 "${S}/ladder.txt" 'l2_.*_4n' 'PROFILE=0,STALL_TIMEOUT=420' ;;
    l3_4)  submit l3 debug-scaling 4 01:00:00 "${S}/ladder.txt" 'l3_.*_4n' 'STALL_TIMEOUT=600' ;;
    p0)    submit p0 debug-scaling 4 01:00:00 "${S}/check_multinode.txt" 'x.*' 'PROFILE=0,STALL_TIMEOUT=420' ;;
    pw)    for n in ${NODE_COUNTS:-8 16}; do
             submit pw debug-scaling "${n}" 01:00:00 "${S}/flagship.txt" 'f65_tp12_fsdp4_hsdp|f65_tp12_fsdpall' 'PROFILE=0'
           done ;;
    p1)    submit p1 debug-scaling 4 01:00:00 "${S}/flagship.txt:${S}/context_65b.txt" 'f65_.*|c9k_cp4|c64k_cp4' ;;
    p2_8)  submit p2 debug-scaling 8 01:00:00 "${S}/context_65b.txt:${S}/model_nodes.txt" 'c249k_cp8|m146b_8n' ;;
    p2_16) submit p2 debug-scaling 16 01:00:00 "${S}/context_65b.txt:${S}/model_nodes.txt" 'c498k_cp16|m271b_16n' ;;
    p4_1)  submit p4 debug 1 01:00:00 "${S}/model_nodes.txt" 'm22b_1n' ;;
    p4_2)  submit p4 debug 2 01:00:00 "${S}/model_nodes.txt" 'm46b_2n' ;;
    p2_1m) submit p2 prod 32 02:00:00 "${S}/context_65b.txt" 'c1m_cp32' 'CASE_TIMEOUT=5400,STALL_TIMEOUT=1800' ;;
    p3)    for n in ${NODE_COUNTS:-64 128 256 512 1024 2048}; do
             submit p3 prod "${n}" 01:00:00 "${S}/flagship.txt" 'f65_tp12_cp4' 'STALL_TIMEOUT=1200'
           done ;;
    *) echo "unknown stage ${stage}" >&2; exit 1 ;;
  esac
done
