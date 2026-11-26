#!/usr/bin/env bash
# On titan (detached): paper evaluation of all checkpoints on 512 held-out clips, 2 GPUs.
#   setsid nohup bash scripts/titan_eval.sh > logs/eval.log 2>&1 < /dev/null &
set -u
cd "$HOME/LoopSprites"
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
OUT=${OUT:-runs/eval}
N=${N:-512}
E="$PY -m loopsprites.evaluate --n $N --out $OUT"
# GPU 0 computes the GT cache first; GPU 1 waits for it
CUDA_VISIBLE_DEVICES=0 $E --models ours_40k=runs/v1_a0/ckpt_step040000.pt \
  zero_abs=runs/v1_zero_abs/ckpt_last.pt zero_lin=runs/v1_zero_lin/ckpt_last.pt \
  mvp_a0=runs/mvp_a0/ckpt_last.pt --xfade zero_abs > logs/eval_gpu0.log 2>&1 &
while [ ! -f "$OUT/_gt_$N.pt" ]; do sleep 20; done
CUDA_VISIBLE_DEVICES=1 $E --models zero_circ=runs/v1_zero_circ/ckpt_last.pt \
  circ_abs=runs/v1_circ_abs/ckpt_last.pt a0_220k=runs/v1_a0/ckpt_last.pt \
  a1_130k=runs/v1_a1/ckpt_last.pt > logs/eval_gpu1.log 2>&1 &
wait
$PY - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
res = {p.stem: json.loads(p.read_text()) for p in sorted(out.glob("*.json")) if p.name != "summary.json"}
cols = ["seam", "seam_median", "seam_rel", "seam_acc", "seam_gt15", "motion", "equiv", "psnr", "ssim",
        "clip_gt", "clip_ref", "fd_clip", "eps_mse"]
lines = ["| model | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
for n, r in res.items():
    lines.append(f"| {n} | " + " | ".join(f"{r[c]:.4g}" if c in r else "" for c in cols) + " |")
(out / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY
echo "=== [$(date)] EVAL DONE"
