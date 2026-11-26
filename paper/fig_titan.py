"""Paper figures that need the GPU (run on titan from the repo root):
  python paper/fig_titan.py            -> runs/paper_figs/{seam,equiv,teaser}.png

Clips come from the same 512 held-out clips as loopsprites.evaluate (same ids, same noise).
Seam examples are chosen by rule, not by hand: the clips at the 90th percentile of the
baseline's seam ratio."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, "src")
from loopsprites.data import DIRS, Sampler  # noqa: E402
from loopsprites.evaluate import generate, load_model, to_px  # noqa: E402

dev = "cuda"
OUT = Path("runs/paper_figs")
OUT.mkdir(parents=True, exist_ok=True)
S = 128


def u8(x):  # (3,H,W) 0..1 -> PIL
    return Image.fromarray((x.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))


def grid(rows, labels_l, labels_t, gap_after=None, scale=1):
    nr, nc = len(rows), len(rows[0])
    lw, th = 110, 16
    W = lw + nc * S + (6 if gap_after is not None else 0)
    cv = Image.new("RGB", (W, th + nr * S), (255, 255, 255))
    d = ImageDraw.Draw(cv)
    for j, t in enumerate(labels_t):
        x = lw + j * S + (6 if gap_after is not None and j > gap_after else 0)
        d.text((x + 4, 2), t, fill=(0, 0, 0))
    for i, r in enumerate(rows):
        d.text((4, th + i * S + S // 2 - 6), labels_l[i], fill=(0, 0, 0))
        for j, im in enumerate(r):
            x = lw + j * S + (6 if gap_after is not None and j > gap_after else 0)
            cv.paste(im, (x, th + i * S))
    if gap_after is not None:
        x = lw + (gap_after + 1) * S + 1
        d.rectangle((x, th, x + 3, th + nr * S), fill=(220, 40, 40))
    if scale != 1:
        cv = cv.resize((cv.width * scale, cv.height * scale), Image.NEAREST)
    return cv


def main():
    from diffusers import AutoencoderKL, DDPMScheduler
    from loopsprites.model import SD
    cache = torch.load("data/cache/v1.pt", weights_only=False)
    val = Sampler(cache, "val", dev)
    ids = val.idx[torch.randperm(len(val), generator=torch.Generator().manual_seed(0))[:512]].sort().values
    sf = cache["scaling_factor"]
    T = cache["lat"].shape[1]
    sched = DDPMScheduler.from_pretrained(SD, subfolder="scheduler")
    vae = AutoencoderKL.from_pretrained(SD, subfolder="vae", variant="fp16", torch_dtype=torch.float16).to(dev)

    base_rows = torch.load("runs/eval/zero_abs_rows.pt")
    seam = np.array(base_rows["seam"])
    # locomotion clips only (idle barely moves, so its step ratios are noise-dominated)
    loco = np.array([cache["actions"][int(a)] != "idle" for a in val.c["meta"][ids, 1].cpu()])
    s_loco = np.where(loco, seam, np.nan)
    picks = [int(np.nanargmin(np.abs(s_loco - np.nanpercentile(s_loco, q)))) for q in (90, 95)]
    print("seam picks", picks, seam[picks])

    def noise(k, shape):  # same rule as evaluate.noise_for: batch k of size 8
        return torch.randn(shape, generator=torch.Generator(device=dev).manual_seed(1000 + k), device=dev)

    def gen_clip(model, i, roll=0):
        k = i // 8
        bi = ids[k * 8:(k + 1) * 8]
        b = val.batch(len(bi), augment=False, ids=bi)
        z = noise(k, b["lat"].shape).roll(roll, 1)
        return to_px(vae, generate(model, sched, b, z, 3.0, 30), sf)[i % 8], b, i % 8

    models = {"ours": "runs/v1_a0/ckpt_step040000.pt", "baseline": "runs/v1_zero_abs/ckpt_last.pt"}
    gens, eq = {}, {}
    for name, path in models.items():
        m, _ = load_model(path, dev)
        gens[name] = [gen_clip(m, i)[0] for i in picks]
        g0, b, j = gen_clip(m, picks[0])
        g1, _, _ = gen_clip(m, picks[0], roll=T // 2)
        eq[name] = (g0, g1)
        del m
        torch.cuda.empty_cache()

    # --- seam figure: frames T-4..T-1 | 0..3, rows ours / baseline / GT per clip
    fr = list(range(T - 4, T)) + list(range(4))
    rows, labels = [], []
    for c, i in enumerate(picks):
        b = val.batch(1, augment=False, ids=ids[i:i + 1])
        gt = to_px(vae, b["lat"], sf)[0]
        for name, clip in (("ours", gens["ours"][c]), ("AnimDiff-PE", gens["baseline"][c]), ("GT", gt)):
            rows.append([u8(clip[t]) for t in fr])
            labels.append(name)
    grid(rows, labels, [f"t={t}" for t in fr], gap_after=3).save(OUT / "seam.png")

    # --- equivariance: G(z)[t] vs G(roll z)[t + T/2], and |difference| x4
    cols = [0, 4, 8, 12]
    rows, labels = [], []
    for name in ("ours", "baseline"):
        g0, g1 = eq[name]
        rows.append([u8(g0[t]) for t in cols])
        rows.append([u8(g1[(t + T // 2) % T]) for t in cols])
        rows.append([u8(((g1[(t + T // 2) % T] - g0[t]).abs() * 4).clamp(0, 1)) for t in cols])
        nm = "ours" if name == "ours" else "AnimDiff-PE"
        labels += [f"{nm}: G(z)", f"{nm}: G(Sz)", "|diff| x4"]
    grid(rows, labels, [f"t={t}" for t in cols]).save(OUT / "equiv.png")

    # --- teaser: one held-out character, all styles x 8 directions, a1 130k, walking
    m, info = load_model("runs/v1_a1/ckpt_last.pt", dev)
    meta = val.c["meta"]
    ch = int(meta[ids[picks[0]], 0])
    act = cache["actions"].index("mx_walking")
    rows, labels = [], []
    for s_i, sname in enumerate(cache["styles"]):
        sel = torch.nonzero((meta[:, 0] == ch) & (meta[:, 1] == act) & (meta[:, 3] == s_i)).flatten()
        sel = sel[meta[sel, 2].argsort()]  # S, SE, ... order
        b = val.batch(len(sel), augment=False, ids=sel)
        z = torch.randn(b["lat"].shape, generator=torch.Generator(device=dev).manual_seed(7), device=dev)
        px = to_px(vae, generate(m, sched, b, z, 3.0, 30), sf)
        ref = to_px(vae, b["ref_lat"][:1, None], sf)[0, 0]
        rows.append([u8(ref)] + [u8(px[d, 0]) for d in range(len(sel))])
        labels.append(sname)
    grid(rows, labels, ["reference"] + DIRS).save(OUT / "teaser.png")
    print("done", [p.name for p in OUT.iterdir()])


if __name__ == "__main__":
    main()
