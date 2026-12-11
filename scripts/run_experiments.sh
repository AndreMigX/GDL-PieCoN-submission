#!/usr/bin/env bash
# Re-run the experiments of the extension, stage by stage.
#
# Usage:  scripts/run_experiments.sh STAGE [STAGE ...]
#
# Stages, in the order in which they depend on each other:
#   prepare   build data/processed/*.pt from the Platonov et al. files in data/raw/
#   phase1    tune and evaluate PieCoN, GCN, GPR-GNN and MLP (Platonov splits, 25 TPE trials per cell)
#   phase1b   PieCoN with the hyperparameters of the official config, no search
#   phase2    per-node predictions and the ablation of the band that contains lambda = 0
#   phase3    twin-removal test, GPR-GNN re-tuning and GPR-GNN under twin removal
#   analyze   statistics and tables from the files written by the stages above
#   figures   the four figures of the write-up
#
# Every stage can be interrupted and launched again: finished cells are skipped and
# unfinished ones resume from the trials already on disk. A GPU with 12 GiB is assumed.
#
# Environment variables:
#   PYTHON  interpreter to use (default: python)
#   NPAR    parallel processes in phase1 (default: 2; each one needs a few GiB of GPU memory)
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python} -W ignore"
NPAR="${NPAR:-2}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

DATASETS="chameleon squirrel"

data_for() {  # data_for DATASET VARIANT -> base name of the data files
  if [ "$2" = filt ]; then echo "${1}_filtered"; else echo "$1"; fi
}

stage_prepare() {
  for ds in $DATASETS; do
    $PY src/prepare_data.py "$ds" "${ds}_filtered"
  done
  $PY src/spectrum_stats.py
  $PY src/build_keepmap.py
}

# One tuning cell of Phase 1. An exit code of 75 means that the GPU ran out of memory;
# the cell is then resumed from its logged trials, up to four attempts in total.
phase1_cell() {  # model dataset variant
  local m=$1 ds=$2 var=$3 base cell attempt rc
  base=$(data_for "$ds" "$var")
  cell="${m}__${ds}__${var}__platonov"
  [ -f "results/phase1/${cell}.done" ] && return 0
  mkdir -p logs/phase1
  for attempt in 1 2 3 4; do
    $PY src/benchmark.py --model "$m" --data "data/processed/${base}.pt" \
      --masks "data/raw/${base}.npz" --protocol platonov --cell "$cell" \
      --tag "${ds}_${var}_platonov" --trials 25 >> "logs/phase1/${cell}.log" 2>&1
    rc=$?
    [ "$rc" -eq 75 ] && { sleep 60; continue; }
    return "$rc"
  done
}

stage_phase1() {
  export -f phase1_cell data_for
  export PY ROOT DATASETS
  # Slowest models first, so that the parallel workers stay busy until the end.
  for ds in squirrel chameleon; do
    for var in filt orig; do
      for m in piecon gprgnn gcn mlp; do
        echo "$m $ds $var"
      done
    done
  done | xargs -P "$NPAR" -L 1 bash -c 'phase1_cell "$0" "$1" "$2"'
}

stage_phase1b() {
  mkdir -p logs/phase1b results/phase1b
  for ds in $DATASETS; do
    for var in filt orig; do
      local base tag cell have
      base=$(data_for "$ds" "$var")
      tag="${ds}_${var}_platonov"
      cell="piecon_official__${tag}"
      [ -e "results/phase1b/${cell}.done" ] && continue
      have=$(grep -c . "results/phase1b/${cell}.jsonl" 2>/dev/null || true)
      if [ "${have:-0}" -ge 10 ]; then touch "results/phase1b/${cell}.done"; continue; fi
      # Seed s uses the Platonov split s, so a resumed run only needs the missing seeds.
      $PY src/run_piecon.py --dataset "$ds" --data "data/processed/${base}.pt" --tag "$tag" \
        --protocol platonov --masks "data/raw/${base}.npz" --seeds "${have:-0}-9" \
        --anomaly off --exp fase1b_official --out "results/phase1b/${cell}.jsonl" \
        >> "logs/phase1b/${cell}.log" 2>&1 < /dev/null && touch "results/phase1b/${cell}.done"
    done
  done
}

stage_phase2() {
  mkdir -p logs/phase2
  for ds in $DATASETS; do
    for job in "piecon none" "piecon zero" "piecon w1" "piecon w2" "piecon w3" \
               "piecon matched" "piecon all" "gcn none" "gprgnn none" "mlp none"; do
      set -- $job
      $PY src/train_with_preds.py --model "$1" --dataset "$ds" --drop "$2" \
        >> "logs/phase2/${1}__${ds}__${2}.log" 2>&1
    done
  done
}

stage_phase3() {
  mkdir -p logs/phase3
  local ds f m
  run3() {  # model dataset train-filter
    timeout 3600 $PY src/twin_removal.py --model "$1" --dataset "$2" --train-filter "$3" \
      > "logs/phase3/${1}__${2}__tf-${3}.log" 2>&1
  }
  for ds in $DATASETS; do run3 gcn_nsl "$ds" none; done
  for f in twins rand; do
    for m in gcn mlp gprgnn piecon; do
      for ds in $DATASETS; do run3 "$m" "$ds" "$f"; done
    done
  done
  for ds in $DATASETS; do run3 gcn_nsl "$ds" twins; done

  # GPR-GNN with its own search space, then under twin removal.
  for ds in squirrel chameleon; do
    timeout 10800 $PY src/tune_gprgnn.py --dataset "$ds" --trials 25 \
      >> "logs/phase3/gprgnn2__${ds}.log" 2>&1
  done
  for f in twins rand; do
    for ds in squirrel chameleon; do
      timeout 3600 $PY src/twin_removal_gprgnn.py --dataset "$ds" --train-filter "$f" \
        > "logs/phase3/gprgnn2__${ds}__tf-${f}.log" 2>&1 < /dev/null
    done
  done
}

stage_analyze() {
  $PY src/summarize_replication.py
  $PY src/analyze_phase2.py
  $PY src/analyze_phase3.py
  $PY src/robustness.py
}

stage_figures() {
  $PY src/make_figures.py
}

if [ "$#" -eq 0 ]; then
  sed -n '2,/^set -u/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
  exit 1
fi

for stage in "$@"; do
  case "$stage" in
    prepare|phase1|phase1b|phase2|phase3|analyze|figures)
      echo "== $stage"; mkdir -p logs; "stage_$stage" ;;
    *)
      echo "unknown stage: $stage" >&2; exit 2 ;;
  esac
done
