#!/usr/bin/env bash
# On titan (detached): non-periodic baselines / ablations for the paper.
# Same recipe and budget as v1_a0 at 40k (new layers only, lr 1e-4 constant, bs 4), so each
# run compares directly with runs/v1_a0/ckpt_step040000.pt (circular conv + circulant attn).
#   GPU 0: v1_zero_abs  (zero-pad conv + sinusoidal abs PE  = AnimateDiff-style baseline)
#          v1_circ_abs  (circular conv + abs PE)
#   GPU 1: v1_zero_lin  (zero-pad conv + non-wrapping relative bias)
#          v1_zero_circ (zero-pad conv + circulant attention)
#   setsid nohup bash scripts/titan_train_baselines.sh > logs/baselines.log 2>&1 < /dev/null &
set -u
cd "$HOME/LoopSprites"
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
STEPS=${STEPS:-40000}

run() {  # gpu name pad pos
  echo "=== [$(date)] start $2 on GPU $1 ($3 + $4)"
  CUDA_VISIBLE_DEVICES=$1 $PY -m loopsprites.train --cache data/cache/v1.pt --run "$2" \
    --steps "$STEPS" --time-pad "$3" --time-pos "$4" --sample-every 2000 > "runs/$2.log" 2>&1
  echo "=== [$(date)] end $2 (exit $?)"
}

(run 0 v1_zero_abs zeros abs; run 0 v1_circ_abs circular abs) &
(run 1 v1_zero_lin zeros linear; run 1 v1_zero_circ zeros circulant) &
wait
echo "=== [$(date)] ALL DONE"
