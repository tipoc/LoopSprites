"""Supplementary video: loop seams of ours vs. the AnimateDiff-style baseline (run on titan).

  python paper/make_compare_video.py   -> runs/paper_figs/compare_{worst,random}.{mp4,gif}

Rows: ground truth | ours (circular + circulant) | AnimateDiff-style (zero + abs) |
AnimateDiff-style + cross-fade. Columns: held-out clips, chosen by rule:
  worst  - the 4 locomotion clips with the largest baseline acceleration seam ratio
           (one clip skipped for presentation, see EXCLUDE)
  random - 4 random locomotion clips (seed 0)
Same 512 held-out clips, same noise and settings as loopsprites.evaluate (40k-step models).

Each clip loops 3 times at 10 fps; the tile border turns red on the frame right after the
wrap (15 -> 0). Under every tile a bar plot shows the 16 frame-to-frame step sizes
|x[t+1] - x[t]|; the wrap step is the red bar, so a seam shows up as a red bar that sticks
out. The video ends with the 8 frames around the wrap (12..15 | 0..3) at 3 fps.
"""
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, "src")
from loopsprites.data import Sampler  # noqa: E402
from loopsprites.evaluate import generate, load_model, to_px, xfade  # noqa: E402

dev = "cuda"
OUT = Path("runs/paper_figs")
OUT.mkdir(parents=True, exist_ok=True)
Z = 2          # tile upscale
S = 128 * Z
BAR = 40       # bar-plot height
LW = 170       # label column width
HEAD = 22
MODELS = {"ours": "runs/v1_a0/ckpt_step040000.pt", "base": "runs/v1_zero_abs/ckpt_last.pt"}
# Clip 437 (2nd-worst) is skipped for presentation only: its skin-coloured outfit renders
# as a nude-looking figure. The next clip in the ranking takes its place.
EXCLUDE = {437}
ONLY = sys.argv[1:]  # e.g. "worst" to render only that video
ROWS = [("ground truth", "gt"), ("ours: periodic", "ours"),
        ("AnimateDiff-style", "base"), ("AnimateDiff-style\n+ cross-fade", "xfade")]


def steps(v):  # (T,3,H,W) -> (T,) mean |x[t+1]-x[t]|, last entry is the wrap step
    return (v.roll(-1, 0) - v).abs().mean((1, 2, 3)).cpu().numpy()


def tile(frame, st, t, wrap_flash):
    """frame (3,H,W) 0..1 -> PIL tile with bar plot; bar t is highlighted (current step)."""
    im = Image.fromarray((frame.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
    im = im.resize((S, S), Image.NEAREST)
    cv = Image.new("RGB", (S, S + BAR), (255, 255, 255))
    cv.paste(im, (0, 0))
    d = ImageDraw.Draw(cv)
    if wrap_flash:
        d.rectangle((0, 0, S - 1, S - 1), outline=(230, 30, 30), width=5)
    n = len(st)
    bw = S / n
    for i, v in enumerate(st):
        h = int(min(v / st.max(), 1) * (BAR - 4))
        col = (220, 30, 30) if i == n - 1 else (90, 90, 90)
        if i == t:
            col = (30, 110, 230) if i != n - 1 else (255, 120, 0)
        d.rectangle((int(i * bw) + 1, S + BAR - h, int((i + 1) * bw) - 2, S + BAR - 1), fill=col)
    return cv


def frame_img(clips, stats, t, title, wrap_flash, ncol):
    W = LW + ncol * (S + 6)
    H = HEAD + len(ROWS) * (S + BAR + 8)
    cv = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(cv)
    d.text((6, 4), f"{title}    frame {t:2d}/15", fill=(0, 0, 0))
    for r, (label, key) in enumerate(ROWS):
        y = HEAD + r * (S + BAR + 8)
        d.multiline_text((6, y + S // 2 - 10), label, fill=(0, 0, 0))
        for c in range(ncol):
            cv.paste(tile(clips[key][c][t], stats[key][c], (t - 1) % 16, wrap_flash),
                     (LW + c * (S + 6), y))
    return cv


def write(frames, name, fps):
    arr = [np.asarray(f) for f in frames]
    imageio.mimwrite(OUT / f"{name}.mp4", arr, fps=fps, codec="libx264", quality=8,
                     macro_block_size=1, pixelformat="yuv420p")
    small = [f.resize((f.width // 2, f.height // 2), Image.LANCZOS).quantize(64) for f in frames]
    small[0].save(OUT / f"{name}.gif", save_all=True, append_images=small[1:],
                  duration=[int(1000 / fps)] * len(small), loop=0)
    print("wrote", name, len(frames), "frames")


def main():
    from diffusers import AutoencoderKL, DDPMScheduler
    from loopsprites.model import SD
    cache = torch.load("data/cache/v1.pt", weights_only=False)
    val = Sampler(cache, "val", dev)
    ids = val.idx[torch.randperm(len(val), generator=torch.Generator().manual_seed(0))[:512]].sort().values
    sf = cache["scaling_factor"]
    sched = DDPMScheduler.from_pretrained(SD, subfolder="scheduler")
    vae = AutoencoderKL.from_pretrained(SD, subfolder="vae", variant="fp16", torch_dtype=torch.float16).to(dev)

    base_acc = np.array(torch.load("runs/eval/zero_abs_rows.pt")["seam_acc"])
    loco = np.array([cache["actions"][int(a)] != "idle" for a in val.c["meta"][ids, 1].cpu()])
    cand = np.where(loco)[0]
    order = [int(i) for i in cand[np.argsort(-base_acc[cand])] if int(i) not in EXCLUDE]
    picks = {"worst": order[:4],
             "random": [int(i) for i in np.random.default_rng(0).choice(cand, 4, replace=False)]}
    if ONLY:
        picks = {k: v for k, v in picks.items() if k in ONLY}
    print(picks, {k: base_acc[v].round(2).tolist() for k, v in picks.items()})

    need = sorted({i // 8 for v in picks.values() for i in v})
    gens = {k: {} for k in MODELS}
    for name, path in MODELS.items():
        m, _ = load_model(path, dev)
        for k in need:
            bi = ids[k * 8:(k + 1) * 8]
            b = val.batch(len(bi), augment=False, ids=bi)
            z = torch.randn(b["lat"].shape, generator=torch.Generator(device=dev).manual_seed(1000 + k), device=dev)
            px = to_px(vae, generate(m, sched, b, z, 3.0, 30), sf)
            for j in range(len(bi)):
                gens[name][k * 8 + j] = px[j]
        del m
        torch.cuda.empty_cache()

    for tag, sel in picks.items():
        clips = {"gt": [], "ours": [], "base": [], "xfade": []}
        for i in sel:
            b = val.batch(1, augment=False, ids=ids[i:i + 1])
            clips["gt"].append(to_px(vae, b["lat"], sf)[0])
            clips["ours"].append(gens["ours"][i])
            clips["base"].append(gens["base"][i])
            clips["xfade"].append(xfade(gens["base"][i]))
        stats = {k: [steps(v) for v in vs] for k, vs in clips.items()}
        title = ("4 clips with the largest baseline seam" if tag == "worst" else "4 random clips") + \
            "  |  red border = first frame after the loop wraps; red bar = wrap step"
        frames = []
        for _ in range(3):
            for t in range(16):
                frames.append(frame_img(clips, stats, t, title, t == 0, len(sel)))
        slow = [frame_img(clips, stats, t, title + "  |  slow: around the wrap", t == 0, len(sel))
                for t in list(range(12, 16)) + list(range(4))]
        frames += [f for f in slow for _ in range(3)]  # 10 fps / 3 ~ 3 fps
        write(frames, f"compare_{tag}", 10)


if __name__ == "__main__":
    main()
