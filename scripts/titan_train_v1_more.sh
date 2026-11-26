#!/usr/bin/env bash
# On titan (detached): continue v1_a0 / v1_a1 from ckpt_last.pt with a cosine lr decay.
#   ~6 h: a0 40k -> 220k (8.2 it/s), a1 40k -> 130k (4.2 it/s)
#   setsid nohup bash scripts/titan_train_v1_more.sh > logs/v1_more.log 2>&1 < /dev/null &
set -u
cd "$HOME/LoopSprites"
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
A0=${A0:-220000}
A1=${A1:-130000}

for r in v1_a0 v1_a1; do  # keep the 40k weights; ckpt_last.pt gets overwritten
  [ -f runs/$r/ckpt_step040000.pt ] || cp runs/$r/ckpt_last.pt runs/$r/ckpt_step040000.pt
done

CUDA_VISIBLE_DEVICES=0 $PY -m loopsprites.train --cache data/cache/v1.pt --run v1_a0 \
  --resume runs/v1_a0/ckpt_step040000.pt --steps "$A0" --cosine \
  --sample-every 2000 --keep-every 60000 >> runs/v1_a0.log 2>&1 &
echo $! > runs/v1_a0.pid
CUDA_VISIBLE_DEVICES=1 $PY -m loopsprites.train --cache data/cache/v1.pt --run v1_a1 \
  --resume runs/v1_a1/ckpt_step040000.pt --steps "$A1" --cosine --spatial-lr 1e-5 --grad-ckpt \
  --sample-every 2000 --keep-every 30000 >> runs/v1_a1.log 2>&1 &
echo $! > runs/v1_a1.pid
echo "=== [$(date)] resumed v1_a0 -> $A0 (pid $(cat runs/v1_a0.pid)), v1_a1 -> $A1 (pid $(cat runs/v1_a1.pid))"
wait
echo "=== [$(date)] ALL DONE"
