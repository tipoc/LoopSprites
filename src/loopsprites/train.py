"""Train LoopUNet (variant A): SD1.5 + periodic temporal blocks + character reference.

  # 1) cache latents once (needs the styled dataset + index.json)
  uv run python -m loopsprites.data data/processed/mvp --name mvp
  # 2) train
  uv run python -m loopsprites.train --cache data/cache/mvp.pt --run mvp_a0
  # smoke test without data (random latents), checks memory/speed:
  uv run python -m loopsprites.train --fake --steps 20 --run smoke

Outputs runs/<run>/: args.json, tb/ (tensorboard), samples/stepNNNNNN.gif, ckpt_*.pt
By default only the new (temporal/conditioning) weights train; --spatial-lr > 0 also
fine-tunes the pretrained UNet. Checkpoints store only trained parameters.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from loopsprites.data import BG, Sampler
from loopsprites.model import SD, LoopUNet


def args():
    a = argparse.ArgumentParser()
    a.add_argument("--cache", type=Path)
    a.add_argument("--fake", action="store_true", help="random data, for smoke tests")
    a.add_argument("--run", default="a0")
    a.add_argument("--steps", type=int, default=20000)
    a.add_argument("--bs", type=int, default=4, help="clips per batch (x T frames)")
    a.add_argument("--lr", type=float, default=1e-4, help="new layers")
    a.add_argument("--spatial-lr", type=float, default=0.0, help="pretrained UNet (0 = frozen)")
    a.add_argument("--p-uncond", type=float, default=0.1)
    a.add_argument("--grad-ckpt", action="store_true")
    a.add_argument("--log-every", type=int, default=50)
    a.add_argument("--sample-every", type=int, default=1000)
    a.add_argument("--ckpt-every", type=int, default=2000)
    a.add_argument("--n-sample", type=int, default=4)
    a.add_argument("--cfg", type=float, default=3.0)
    a.add_argument("--sample-steps", type=int, default=30)
    a.add_argument("--resume", type=Path)
    a.add_argument("--cosine", action="store_true",
                   help="cosine-decay lr from the start/resume step down to 10%% at --steps")
    a.add_argument("--time-pad", default="circular", choices=["circular", "zeros"],
                   help="temporal conv padding (zeros = non-periodic baseline)")
    a.add_argument("--time-pos", default="circulant", choices=["circulant", "abs", "linear"],
                   help="temporal attention positions (abs/linear = non-periodic baselines)")
    a.add_argument("--keep-every", type=int, default=0, help="also keep ckpt_stepN.pt every N steps")
    a.add_argument("--seed", type=int, default=None, help="seed for init of new layers and batches")
    return a.parse_args()


def fake_cache(T=16, n_chars=4, n_styles=2):
    n, m = 64, n_chars * n_styles * 8
    meta = torch.stack([torch.randint(n_chars, (n,)), torch.randint(4, (n,)), torch.randint(8, (n,)),
                        torch.randint(n_styles, (n,)), (torch.arange(n) % 8 == 0).long()], 1)
    key = torch.tensor([[c, s, d] for c in range(n_chars) for s in range(n_styles) for d in range(8)])
    r = lambda *s: torch.randn(*s, dtype=torch.float16)  # noqa: E731
    return dict(lat=r(n, T, 4, 16, 16), lat_f=r(n, T, 4, 16, 16), meta=meta,
                ref_lat=r(m, 4, 16, 16), ref_lat_f=r(m, 4, 16, 16), ref_clip=r(m, 257, 1024),
                ref_clip_f=r(m, 257, 1024), ref_key=key, chars=[f"c{i}" for i in range(n_chars)],
                actions=["a0", "a1", "a2", "a3"], styles=[f"s{i}" for i in range(n_styles)],
                dirs=list(range(8)), scaling_factor=0.18215)


# ------------------------------------------------------------------ sampling
@torch.no_grad()
def sample(model, sched, b, cfg=3.0, steps=30, seed=0):
    from diffusers import DDIMScheduler
    ddim = DDIMScheduler.from_config(sched.config)
    ddim.set_timesteps(steps)
    g = torch.Generator(device=b["lat"].device).manual_seed(seed)
    x = torch.randn(b["lat"].shape, generator=g, device=b["lat"].device)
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
def decode(vae, lat, sf):
    B, T = lat.shape[:2]
    img = torch.cat([vae.decode((l / sf).half()).sample.float() for l in lat.flatten(0, 1).split(32)])
    img = ((img.clamp(-1, 1) + 1) / 2).view(B, T, 3, *img.shape[-2:])
    return (img.permute(0, 1, 3, 4, 2).cpu().numpy() * 255).astype(np.uint8)


def seam(frames):
    x = frames.astype(np.float32)
    steps = [np.abs(x[(t + 1) % len(x)] - x[t]).mean() for t in range(len(x))]
    return float(steps[-1] / max(0.5 * (steps[-2] + steps[0]), 1e-6))


def save_samples(path, gen, gt, ref):
    """GIF grid: rows = samples; cols = reference | generated | ground truth."""
    B, T, H, W, _ = gen.shape
    frames = []
    for t in range(T):
        canvas = np.full((B * H, 3 * W, 3), int(BG * 255), np.uint8)
        for i in range(B):
            canvas[i * H:(i + 1) * H, :W] = ref[i]
            canvas[i * H:(i + 1) * H, W:2 * W] = gen[i, t]
            canvas[i * H:(i + 1) * H, 2 * W:] = gt[i, t]
        frames.append(Image.fromarray(canvas).resize((3 * W * 2, B * H * 2), Image.NEAREST))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=1000 // 12, loop=0)


# ------------------------------------------------------------------ main
def main():
    a = args()
    dev = "cuda"
    run = Path("runs") / a.run
    (run / "samples").mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    torch.backends.cuda.matmul.allow_tf32 = True
    if a.seed is not None:
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)

    cache = fake_cache() if a.fake else torch.load(a.cache, weights_only=False)
    T = cache["lat"].shape[1]
    train, val = Sampler(cache, "train", dev), Sampler(cache, "val", dev)
    print(f"[data] train {len(train)} clips, val {len(val)} clips, T={T}, "
          f"{len(cache['chars'])} chars, actions {cache['actions']}, styles {cache['styles']}", flush=True)

    from diffusers import AutoencoderKL, DDPMScheduler
    from torch.utils.tensorboard import SummaryWriter
    model = LoopUNet(T=T, n_actions=len(cache["actions"]), n_styles=len(cache["styles"]),
                     time_pad=a.time_pad, time_pos=a.time_pos).to(dev)
    if a.grad_ckpt:
        model.unet.enable_gradient_checkpointing()
    sched = DDPMScheduler.from_pretrained(SD, subfolder="scheduler")
    vae = None if a.fake else AutoencoderKL.from_pretrained(
        SD, subfolder="vae", variant="fp16", torch_dtype=torch.float16).to(dev)

    for p in model.parameters():
        p.requires_grad_(False)
    new = list(model.new_parameters())
    groups = [dict(params=new, lr=a.lr)]
    if a.spatial_lr > 0:
        sp = model.spatial_parameters()
        groups.append(dict(params=sp, lr=a.spatial_lr))
    trained = [p for g in groups for p in g["params"]]
    for p in trained:
        p.requires_grad_(True)
    names = {id(p): n for n, p in model.named_parameters()}
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    print(f"[model] trainable {sum(p.numel() for p in trained)/1e6:.1f}M / "
          f"{sum(p.numel() for p in model.parameters())/1e6:.1f}M params", flush=True)

    step = 0
    if a.resume:
        ck = torch.load(a.resume, weights_only=False)
        model.load_state_dict(ck["params"], strict=False)
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"[resume] step {step}")

    def save_ckpt(tag):
        sd = {names[id(p)]: p.detach().cpu() for p in trained}
        torch.save(dict(params=sd, opt=opt.state_dict(), step=step, args=vars(a),
                        meta=dict(actions=cache["actions"], styles=cache["styles"], T=T,
                                  time_pad=a.time_pad, time_pos=a.time_pos)),
                   run / f"ckpt_{tag}.pt")

    tb = SummaryWriter(run / "tb")
    acp = sched.alphas_cumprod.to(dev)
    warm = 500
    step0 = step

    def lr_factor(s):
        f = min(1.0, (s + 1) / warm)
        if a.cosine:
            u = (s - step0) / max(a.steps - step0, 1)
            f *= 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(u, 1.0)))
        return f

    t0, losses = time.time(), []
    val_ids = val.idx[torch.linspace(0, len(val) - 1, min(a.n_sample, len(val))).long()] if len(val) else None
    while step < a.steps:
        model.train()
        b = train.batch(a.bs)
        x0 = b["lat"]
        B = len(x0)
        t = torch.randint(0, sched.config.num_train_timesteps, (B,), device=dev)
        noise = torch.randn_like(x0)
        ab = acp[t].view(B, 1, 1, 1, 1)
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
        drop = torch.rand(B, device=dev) < a.p_uncond
        ref_lat = torch.where(drop[:, None, None, None], 0.0, b["ref_lat"])
        ref_clip = torch.where(drop[:, None, None], 0.0, b["ref_clip"])
        with torch.autocast("cuda", torch.bfloat16):
            ctx = model.context(ref_clip, b["action"], b["direction"], b["style"])
            pred = model(xt, t, ref_lat, ctx)
        loss = F.mse_loss(pred.float(), noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trained, 1.0)
        for g, base in zip(opt.param_groups, [a.lr, a.spatial_lr]):
            g["lr"] = base * lr_factor(step)
        opt.step()
        step += 1
        losses.append(loss.item())

        if step % a.log_every == 0 or step == 1:
            dt = time.time() - t0
            l = float(np.mean(losses))
            print(f"[train] step {step} loss {l:.4f} | {a.log_every / max(dt, 1e-6):.2f} it/s "
                  f"| mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
            tb.add_scalar("loss", l, step)
            t0, losses = time.time(), []
        if vae is not None and val_ids is not None and (step % a.sample_every == 0 or step == a.steps):
            model.eval()
            vb = val.batch(len(val_ids), augment=False, ids=val_ids)
            lat = sample(model, sched, vb, a.cfg, a.sample_steps)
            gen = decode(vae, lat, cache["scaling_factor"])
            gt = decode(vae, vb["lat"], cache["scaling_factor"])
            ref = decode(vae, vb["ref_lat"][:, None], cache["scaling_factor"])[:, 0]
            save_samples(run / "samples" / f"step{step:06d}.gif", gen, gt, ref)
            s = float(np.mean([seam(g) for g in gen]))
            tb.add_scalar("val/seam", s, step)
            print(f"[sample] step {step} seam {s:.3f} -> samples/step{step:06d}.gif", flush=True)
        if step % a.ckpt_every == 0 or step == a.steps:
            save_ckpt("last")
        if a.keep_every and step % a.keep_every == 0:
            save_ckpt(f"step{step:06d}")
    print("[train] DONE", flush=True)


if __name__ == "__main__":
    main()
