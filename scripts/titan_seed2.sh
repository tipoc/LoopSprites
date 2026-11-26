#!/usr/bin/env bash
# On titan (detached): second seed of the two key paper runs (same recipe/budget as the
# originals: new layers only, 40k steps, constant lr), then evaluation on the same 512 clips.
#   GPU 0: v1_a0_s2       circular conv + circulant attention (ours)
#   GPU 1: v1_zero_abs_s2 zero pad + sinusoidal abs PE (AnimateDiff-style)
#   setsid nohup bash scripts/titan_seed2.sh > logs/seed2.log 2>&1 < /dev/null &
set -u
cd "$HOME/LoopSprites"
export HF_HUB_OFFLINE=1
PY=.venv/bin/python

job() {  # gpu run pad pos evalname
  echo "=== [$(date)] train $2 on GPU $1"
  CUDA_VISIBLE_DEVICES=$1 $PY -m loopsprites.train --cache data/cache/v1.pt --run "$2" --seed 2 \
    --steps 40000 --time-pad "$3" --time-pos "$4" --sample-every 4000 > "runs/$2.log" 2>&1 || { echo "train $2 failed"; return; }
  echo "=== [$(date)] eval $2"
  CUDA_VISIBLE_DEVICES=$1 $PY -m loopsprites.evaluate --n 512 --out runs/eval \
    --models "$5=runs/$2/ckpt_last.pt" > "logs/eval_$5.log" 2>&1 || echo "eval $2 failed"
  echo "=== [$(date)] done $2"
}
job 0 v1_a0_s2 circular circulant ours_40k_s2 &
job 1 v1_zero_abs_s2 zeros abs zero_abs_s2 &
wait
echo "=== [$(date)] ALL DONE"
