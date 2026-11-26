#!/usr/bin/env bash
# On titan (detached): build the v1 latent cache, then train two variants in parallel.
#   GPU 0  v1_a0  only new layers train (same recipe as mvp_a0 -> isolates the data effect)
#   GPU 1  v1_a1  + pretrained UNet fine-tuned at 1e-5 (gradient checkpointing)
#
#   setsid nohup bash scripts/titan_train_v1.sh > logs/v1_train.log 2>&1 < /dev/null &
set -u
cd "$HOME/LoopSprites"
export PATH="$HOME/.local/bin:$PATH" HF_HUB_OFFLINE=1
PY=.venv/bin/python
STEPS=${STEPS:-40000}

if [ ! -f data/cache/v1.pt ]; then
  echo "=== [$(date)] cache v1"
  CUDA_VISIBLE_DEVICES=0 $PY -m loopsprites.data data/processed/v1 --name v1 || exit 1
fi
echo "=== [$(date)] cache ready: $(du -h data/cache/v1.pt | cut -f1)"

CUDA_VISIBLE_DEVICES=0 $PY -m loopsprites.train --cache data/cache/v1.pt --run v1_a0 \
  --steps "$STEPS" > runs/v1_a0.log 2>&1 &
echo $! > runs/v1_a0.pid
CUDA_VISIBLE_DEVICES=1 $PY -m loopsprites.train --cache data/cache/v1.pt --run v1_a1 \
  --steps "$STEPS" --spatial-lr 1e-5 --grad-ckpt > runs/v1_a1.log 2>&1 &
echo $! > runs/v1_a1.pid
echo "=== [$(date)] started v1_a0 (pid $(cat runs/v1_a0.pid)) and v1_a1 (pid $(cat runs/v1_a1.pid))"
wait
echo "=== [$(date)] ALL DONE"
