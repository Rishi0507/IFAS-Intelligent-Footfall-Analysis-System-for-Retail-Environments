#!/usr/bin/env bash
# Finish RQ2 on any machine with a CUDA GPU, from the repo root:
#
#   bash scripts/research/finish_rq2.sh
#
#   1. retrain baseline seed 0 with --keep-checkpoint (its first run kept no
#      weights; the other conditions' seed-0 runs are compared with it on CUHK)
#   2. score every checkpoint in outputs/rq2_ckpts on CUHK, clean and under the
#      17 degradations -> outputs/rq2_cuhk/<run>.json, .preds.gz
#   3. aggregate -> paper/results/rq2_cuhk.json (and rq2_adaptation.json, when
#      outputs/rq2_runs holds the 12 PETA runs)
#   4. python paper/figures/make_figures.py -> paper/figures/rq2_numbers.tex
#
# Needs, copied from the laptop that trained the models:
#   outputs/rq2_ckpts/<condition>_seed<k>/   config.json + pytorch_model.bin (~330 MB each)
#   data/PETA/                               PETA images, and peta_split.csv (on Drive)
# Safe to restart: finished steps are skipped. Logs: outputs/finish_rq2.log.
# GRAD_ACCUM (default 4) splits each 64-image step into passes, so a 6 GB GPU
# trains the same recipe; use 2 on 16 GB, 1 on 24 GB or more.
set -u
cd "$(dirname "$0")/../.."
if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
else PY=python; fi
GRAD_ACCUM=${GRAD_ACCUM:-4}
LOG=outputs/finish_rq2.log
mkdir -p outputs/rq2_ckpts outputs/rq2_cuhk outputs/rq2_retrain

step() { echo "$(date +%T) $*" | tee -a "$LOG"; }
run() {                                    # run "<label>" <log> <command...>
  local label=$1 log=$2; shift 2
  step "$label: start"
  if "$@" >> "$log" 2>&1; then step "$label: done"; else step "$label: FAILED, see $log"; return 1; fi
}

[ -f data/PETA/peta_split.csv ] || { step "missing data/PETA/peta_split.csv (copy it from Drive)"; exit 1; }
[ -f data/PETA/split_identity_all.csv ] || run "list the CUHK images" outputs/finish_rq2_split.log \
  "$PY" scripts/research/make_peta_split.py --peta-root data/PETA --unidentified keep \
  --out data/PETA/split_identity_all.csv || exit 1

# 1
if [ ! -d outputs/rq2_ckpts/baseline_seed0 ]; then
  run "baseline seed 0: retrain to keep its checkpoint" outputs/rq2_retrain/baseline_seed0.log \
    "$PY" -u -m src.research.rq2 train --condition baseline --seed 0 \
    --split data/PETA/peta_split.csv --peta-root data/PETA --out outputs/rq2_retrain \
    --grad-accum "$GRAD_ACCUM" --keep-checkpoint || exit 1
  cp -r outputs/rq2_retrain/_ckpt_baseline_seed0/best outputs/rq2_ckpts/baseline_seed0
fi

# 2
for d in outputs/rq2_ckpts/*/; do
  name=$(basename "$d"); seed=${name##*_seed}; cond=${name%_seed*}; cond=${cond/fda_degrade/fda+degrade}
  [ -f "outputs/rq2_cuhk/$name.json" ] && continue
  run "CUHK $cond seed $seed" "outputs/rq2_cuhk/$name.log" \
    "$PY" -u -m src.research.rq2 evaluate --ckpt "$d" --condition "$cond" --seed "$seed" \
    --images data/PETA/split_identity_all.csv --peta-root data/PETA --subsets CUHK --out outputs/rq2_cuhk
done

# 3
run "aggregate CUHK" "$LOG" "$PY" -m src.research.rq2 aggregate --runs outputs/rq2_cuhk \
  --out paper/results/rq2_cuhk.json
if [ "$(ls outputs/rq2_runs/*_seed[0-9].json 2>/dev/null | wc -l)" -ge 12 ]; then
  run "aggregate PETA" "$LOG" "$PY" -m src.research.rq2 aggregate --runs outputs/rq2_runs \
    --split data/PETA/peta_split.csv --out paper/results/rq2_adaptation.json
fi

# 4
run "paper numbers and figures" "$LOG" "$PY" paper/figures/make_figures.py
step "ALL DONE: commit paper/results/rq2_*.json and paper/figures/, then write the RQ2 answer"
