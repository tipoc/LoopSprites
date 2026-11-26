"""Paper evaluation: generate held-out clips with every checkpoint and score them.

Same val clips, same reference, same initial noise for every model (paired comparison).
Only weights already used by the project are needed (SD1.5 VAE/UNet, CLIP ViT-L/14).

Per clip (decoded 128px RGB on the training grey):
  seam        d(T-1 -> 0) / median d(t -> t+1) over interior steps; d = mean |pixel diff|.
              1 = the wrap step looks like any other step; >1 jump, <1 freeze at the seam
  seam_acc    same with the 2nd difference (velocity break at the wrap)
  seam_rel    wrap step relative to the GT step at the same gait phase (after cyclic
              alignment), each normalised by its clip's mean step: 1 = as smooth as the data
              there; removes the bias that GT steps are not uniform over the gait
  seam>1.5    fraction of clips with a visible jump
  motion      interior step size / GT interior step size (1 = same amount of motion)
  psnr, ssim  vs ground truth after the best cyclic phase alignment (phase is arbitrary)
  clip_gt     CLIP ViT-L/14 image-embedding cosine to the aligned GT frames
  clip_ref    CLIP cosine of generated frames to the reference image (identity)
  fd_clip     Frechet distance between CLIP embeddings of all generated and all GT frames
  eps_mse     held-out denoising loss (same noise/timesteps for every model)
Per model, on a subset:
  equiv       |G(roll(z, s)) - roll(G(z), s)| / |G(z) - G(z')|: 0 = no preferred first
              frame (exactly shift-equivariant), ~1 = rolling the noise changes the clip as
              much as drawing new noise
A post-hoc "+xfade" row cross-fades the last K frames of a model's clips into the first K.

  python -m loopsprites.evaluate --models ours=runs/v1_a0/ckpt_step040000.pt \
      zero_abs=runs/v1_zero_abs/ckpt_last.pt --xfade zero_abs --n 512 --out runs/eval
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from loopsprites.data import Sampler
from loopsprites.model import CLIP, SD, build_from_checkpoint


# ------------------------------------------------------------------ metrics (torch, float 0..1)
def steps(v):  # v (T,3,H,W) -> d(t -> t+1 mod T), (T,)
    return (v.roll(-1, 0) - v).abs().mean((1, 2, 3))


def seam_ratios(v):
    d = steps(v)
    r1 = d[-1] / d[:-1].median().clamp_min(1e-6)
    a = (v.roll(-1, 0) - 2 * v + v.roll(1, 0)).abs().mean((1, 2, 3))  # a[t] centred at t
    r2 = torch.maximum(a[0], a[-1]) / a[1:-1].median().clamp_min(1e-6)
    return r1.item(), r2.item(), d[:-1].median().item()


def _gauss(k=11, s=1.5, dev="cpu"):
    x = torch.arange(k, device=dev).float() - k // 2
    g = torch.exp(-x ** 2 / (2 * s * s))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(3, 1, k, k)


def ssim(a, b):  # (N,3,H,W) in 0..1
    w = _gauss(dev=a.device)
    mu = lambda x: F.conv2d(x, w, padding=5, groups=3)  # noqa: E731
    ma, mb = mu(a), mu(b)
    va, vb, cov = mu(a * a) - ma ** 2, mu(b * b) - mb ** 2, mu(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))).mean((1, 2, 3))


def align(gen, gt):  # best cyclic shift of gen to gt by MSE -> (aligned, shift)
    T = len(gen)
    errs = torch.stack([((gen.roll(s, 0) - gt) ** 2).mean() for s in range(T)])
    s = int(errs.argmin())
    return gen.roll(s, 0), s


def seam_rel(gen, gt, s):
    """gen's wrap step (T-1 -> 0) sits at step j=(T-1+s)%T of the aligned clip."""
    T = len(gen)
    j = (T - 1 + s) % T
    dg, dt = steps(gen.roll(s, 0)), steps(gt)
    return ((dg[j] / dg.mean().clamp_min(1e-6)) / (dt[j] / dt.mean().clamp_min(1e-6)).clamp_min(1e-6)).item()


def frechet(x, y):
    x, y = x.double(), y.double()
    mx, my = x.mean(0), y.mean(0)
    cx, cy = torch.cov(x.T), torch.cov(y.T)
    ev = torch.linalg.eigvals(cx @ cy).real.clamp_min(0)
    return ((mx - my).pow(2).sum() + cx.trace() + cy.trace() - 2 * ev.sqrt().sum()).item()


def xfade(v, K=4):  # (T,...) blend the last K frames towards the first K
    v = v.clone()
    T = len(v)
    for i in range(K):
        w = (i + 1) / (K + 1)
        v[T - K + i] = (1 - w) * v[T - K + i] + w * v[i]
    return v


# ------------------------------------------------------------------ generation
@torch.no_grad()
def generate(model, sched, b, noise, cfg, steps_):
    from diffusers import DDIMScheduler
    ddim = DDIMScheduler.from_config(sched.config)
    ddim.set_timesteps(steps_)
    x = noise.clone()
    ctx = model.context(b["ref_clip"], b["action"], b["direction"], b["style"])
    ctx0 = model.context(torch.zeros_like(b["ref_clip"]), b["action"], b["direction"], b["style"])
    ref0 = torch.zeros_like(b["ref_lat"])
    for t in ddim.timesteps:
        tt = t.repeat(len(x)).to(x.device)
        with torch.autocast("cuda", torch.bfloat16):
            e_c = model(x, tt, b["ref_lat"], ctx).float()
            e_u = model(x, tt, ref0, ctx0).float()
        x = ddim.step(e_u + cfg * (e_c - e_u), t, x).prev_sample
    return x


@torch.no_grad()
def to_px(vae, lat, sf):  # (B,T,4,h,w) -> (B,T,3,H,W) 0..1
    B, T = lat.shape[:2]
    img = torch.cat([vae.decode((l / sf).half()).sample.float() for l in lat.flatten(0, 1).split(32)])
    return ((img.clamp(-1, 1) + 1) / 2).view(B, T, *img.shape[1:])


class ClipEmb:
    def __init__(self, dev):
        from transformers import CLIPVisionModelWithProjection
        self.m = CLIPVisionModelWithProjection.from_pretrained(CLIP, torch_dtype=torch.float16).to(dev).eval()
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x):  # (N,3,H,W) 0..1 -> (N,768) unit
        x = F.interpolate(x, size=224, mode="bicubic", align_corners=False)
        x = ((x - self.mean) / self.std).half()
        e = torch.cat([self.m(pixel_values=c).image_embeds for c in x.split(128)]).float()
        return F.normalize(e, dim=-1)


def load_model(path, dev):
    m, meta, step, _, _ = build_from_checkpoint(path)
    info = dict(step=step, time_pad=meta.get("time_pad", "circular"),
                time_pos=meta.get("time_pos", "circulant"), actions=meta["actions"], styles=meta["styles"])
    return m.to(dev).eval(), info


# ------------------------------------------------------------------ main
def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cache", type=Path, default=Path("data/cache/v1.pt"))
    a.add_argument("--models", nargs="+", required=True, help="name=ckpt")
    a.add_argument("--xfade", nargs="*", default=[], help="model names to also score with cross-fade")
    a.add_argument("--n", type=int, default=512, help="val clips")
    a.add_argument("--n-equiv", type=int, default=32)
    a.add_argument("--bs", type=int, default=8)
    a.add_argument("--cfg", type=float, default=3.0)
    a.add_argument("--steps", type=int, default=30)
    a.add_argument("--out", type=Path, default=Path("runs/eval"))
    args = a.parse_args()
    dev = "cuda"
    args.out.mkdir(parents=True, exist_ok=True)

    from diffusers import AutoencoderKL, DDPMScheduler
    cache = torch.load(args.cache, weights_only=False)
    val = Sampler(cache, "val", dev)
    g = torch.Generator().manual_seed(0)
    ids = val.idx[torch.randperm(len(val), generator=g)[:args.n]].sort().values
    T = cache["lat"].shape[1]
    sf = cache["scaling_factor"]
    sched = DDPMScheduler.from_pretrained(SD, subfolder="scheduler")
    vae = AutoencoderKL.from_pretrained(SD, subfolder="vae", variant="fp16", torch_dtype=torch.float16).to(dev)
    clip = ClipEmb(dev)
    acp = sched.alphas_cumprod.to(dev)
    batches = [ids[i:i + args.bs] for i in range(0, len(ids), args.bs)]

    def noise_for(k, shape):  # fixed per batch index -> identical noise for all models
        return torch.randn(shape, generator=torch.Generator(device=dev).manual_seed(1000 + k), device=dev)

    # ground truth (once)
    gt_cache = args.out / f"_gt_{args.n}.pt"
    if gt_cache.exists():
        gt = torch.load(gt_cache)
    else:
        gt = dict(px=[], emb=[], ref_emb=[], seam=[], motion=[])
        for k, bi in enumerate(batches):
            b = val.batch(len(bi), augment=False, ids=bi)
            px = to_px(vae, b["lat"], sf)
            ref = to_px(vae, b["ref_lat"][:, None], sf)[:, 0]
            gt["px"].append(px.half().cpu())
            gt["emb"].append(clip(px.flatten(0, 1)).view(len(bi), T, -1).cpu())
            gt["ref_emb"].append(clip(ref).cpu())
        gt = {k: torch.cat(v) for k, v in gt.items() if v}
        torch.save(gt, str(gt_cache) + ".tmp")
        Path(str(gt_cache) + ".tmp").replace(gt_cache)  # atomic: two GPU workers may race
    gt_seam = [seam_ratios(v.float()) for v in gt["px"]]
    gt_motion = torch.tensor([s[2] for s in gt_seam])
    results = {"GT": dict(seam=float(np.mean([s[0] for s in gt_seam])), seam_rel=1.0,
                          seam_acc=float(np.mean([s[1] for s in gt_seam])),
                          seam_gt15=float(np.mean([s[0] > 1.5 for s in gt_seam])), motion=1.0,
                          clip_ref=(gt["emb"] * gt["ref_emb"][:, None]).sum(-1).mean().item())}

    def score(name, gen_px, eps_mse=None, equiv=None, info=None):
        rows = dict(seam=[], seam_rel=[], seam_acc=[], seam_gt15=[], motion=[], psnr=[], ssim=[], clip_gt=[], clip_ref=[])
        embs = []
        for i, v in enumerate(gen_px):
            v = v.float().to(dev)
            g_ = gt["px"][i].float().to(dev)
            r1, r2, mot = seam_ratios(v)
            rows["seam"].append(r1)
            rows["seam_acc"].append(r2)
            rows["seam_gt15"].append(float(r1 > 1.5))
            rows["motion"].append(mot / max(gt_motion[i].item(), 1e-6))
            va, sh = align(v, g_)
            rows["seam_rel"].append(seam_rel(v, g_, sh))
            mse = ((va - g_) ** 2).mean().clamp_min(1e-10)
            rows["psnr"].append((10 * torch.log10(1 / mse)).item())
            rows["ssim"].append(ssim(va, g_).mean().item())
            e = clip(va)
            embs.append(e.cpu())
            rows["clip_gt"].append((e * gt["emb"][i].to(dev)).sum(-1).mean().item())
            rows["clip_ref"].append((e * gt["ref_emb"][i].to(dev)).sum(-1).mean().item())
        res = {k: float(np.mean(v)) for k, v in rows.items()}
        res["seam_median"] = float(np.median(rows["seam"]))
        res["fd_clip"] = frechet(torch.cat(embs), gt["emb"].flatten(0, 1))
        if eps_mse is not None:
            res["eps_mse"] = eps_mse
        if equiv is not None:
            res["equiv"] = equiv
        if info:
            res.update(step=info["step"], time_pad=info["time_pad"], time_pos=info["time_pos"])
        results[name] = res
        (args.out / f"{name}.json").write_text(json.dumps(res, indent=1))
        torch.save(rows, args.out / f"{name}_rows.pt")
        print(f"[eval] {name}: " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                                            for k, v in res.items()), flush=True)

    for spec in args.models:
        name, path = spec.split("=", 1)
        model, info = load_model(path, dev)
        assert info["actions"] == cache["actions"] and info["styles"] == cache["styles"], name
        gen_px, mses = [], []
        for k, bi in enumerate(batches):
            b = val.batch(len(bi), augment=False, ids=bi)
            lat = generate(model, sched, b, noise_for(k, b["lat"].shape), args.cfg, args.steps)
            gen_px.append(to_px(vae, lat, sf).half().cpu())
            with torch.no_grad():  # held-out eps-MSE, fixed t / noise
                gg = torch.Generator(device=dev).manual_seed(5000 + k)
                t = torch.randint(0, 1000, (len(bi),), device=dev, generator=gg)
                n = torch.randn(b["lat"].shape, device=dev, generator=gg)
                ab = acp[t].view(-1, 1, 1, 1, 1)
                with torch.autocast("cuda", torch.bfloat16):
                    p = model(ab.sqrt() * b["lat"] + (1 - ab).sqrt() * n, t, b["ref_lat"],
                              model.context(b["ref_clip"], b["action"], b["direction"], b["style"]))
                mses.append(((p.float() - n) ** 2).mean((1, 2, 3, 4)).cpu())
        gen_px = torch.cat(gen_px)

        # shift-equivariance of the whole sampler: roll the initial noise by T/2
        num, den = [], []
        for k, bi in enumerate(batches[: max(1, args.n_equiv // args.bs)]):
            b = val.batch(len(bi), augment=False, ids=bi)
            z = noise_for(k, b["lat"].shape)
            z2 = noise_for(10_000 + k, b["lat"].shape)
            base = gen_px[k * args.bs:k * args.bs + len(bi)].float().to(dev)
            rolled = to_px(vae, generate(model, sched, b, z.roll(T // 2, 1), args.cfg, args.steps), sf)
            other = to_px(vae, generate(model, sched, b, z2, args.cfg, args.steps), sf)
            num.append((rolled - base.roll(T // 2, 1)).abs().mean().item())
            den.append((other - base).abs().mean().item())
        equiv = float(np.mean(num) / max(np.mean(den), 1e-8))

        score(name, gen_px, torch.cat(mses).mean().item(), equiv, info)
        if name in args.xfade:
            score(name + "+xfade", torch.stack([xfade(v.float()) for v in gen_px]).half())
        del model
        torch.cuda.empty_cache()

    # summary table
    for p in sorted(args.out.glob("*.json")):  # merge rows written by other workers
        if p.name != "summary.json" and p.stem not in results:
            results[p.stem] = json.loads(p.read_text())
    cols = ["seam", "seam_median", "seam_rel", "seam_acc", "seam_gt15", "motion", "equiv", "psnr", "ssim",
            "clip_gt", "clip_ref", "fd_clip", "eps_mse"]
    lines = ["| model | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for name, r in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{r[c]:.4g}" if c in r else "" for c in cols) + " |")
    table = "\n".join(lines)
    (args.out / "summary.md").write_text(table + "\n")
    (args.out / "summary.json").write_text(json.dumps(results, indent=1))
    print(table, flush=True)


if __name__ == "__main__":
    main()
