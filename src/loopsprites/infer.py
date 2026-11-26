"""Generate looping sprites for arbitrary reference images with a trained checkpoint.

A reference is a 128x128 RGBA PNG framed like the training refs (figure ~104 px tall, feet
at y~118, centred); it is composited on the training grey. Output per reference:
  <out>/<name>.gif   rows = actions, cols = ref | 8 directions
  <out>/<name>.png   frames 0 and T/2 of the same grid (static preview)
  <out>/<name>/<action>/<dir>/fNN.png   raw frames (on grey, alpha not modelled)

  python -m loopsprites.infer --ckpt runs/v1_a1/ckpt_last.pt \
      --refs data/raw/wild/ref/1.png:pixel data/raw/wild/ref/2.png:toon --out runs/wild
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from loopsprites.data import BG, DIRS, load_rgb
from loopsprites.model import CLIP, SD, build_from_checkpoint
from loopsprites.train import decode, sample


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ckpt", type=Path, required=True)
    a.add_argument("--refs", nargs="+", required=True, help="path.png[:style]")
    a.add_argument("--actions", default=None, help="comma list; default all")
    a.add_argument("--out", type=Path, default=Path("runs/infer"))
    a.add_argument("--cfg", type=float, default=3.0)
    a.add_argument("--steps", type=int, default=30)
    a.add_argument("--seed", type=int, default=0)
    args = a.parse_args()
    dev = "cuda"

    from diffusers import AutoencoderKL, DDPMScheduler
    from transformers import CLIPImageProcessor, CLIPVisionModel

    model, meta, step, n, res = build_from_checkpoint(args.ckpt)
    print(f"[ckpt] step {step}, loaded {n} tensors ({len(res.unexpected_keys)} unexpected)", flush=True)
    model = model.to(dev).eval()
    sched = DDPMScheduler.from_pretrained(SD, subfolder="scheduler")
    vae = AutoencoderKL.from_pretrained(SD, subfolder="vae", variant="fp16", torch_dtype=torch.float16).to(dev)
    sf = vae.config.scaling_factor
    clip_proc = CLIPImageProcessor.from_pretrained(CLIP)
    clip = CLIPVisionModel.from_pretrained(CLIP, torch_dtype=torch.float16).to(dev)

    actions = args.actions.split(",") if args.actions else meta["actions"]
    args.out.mkdir(parents=True, exist_ok=True)
    T, S = meta["T"], 128
    for spec in args.refs:
        path, _, style = spec.partition(":")
        style = style or "default"
        name = Path(path).stem
        rgb = load_rgb(path)
        with torch.no_grad():
            x = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(dev, torch.float16) * 2 - 1
            ref_lat = (vae.encode(x).latent_dist.mean * sf).float()
            px = clip_proc(images=[Image.fromarray((rgb * 255).astype(np.uint8))],
                           return_tensors="pt").pixel_values.to(dev, torch.float16)
            ref_clip = clip(pixel_values=px).last_hidden_state.float()

        grid = []  # per action: (8, T, H, W, 3)
        for act in actions:
            n = len(DIRS)
            b = dict(lat=torch.zeros(n, T, 4, S // 8, S // 8, device=dev),
                     ref_lat=ref_lat.expand(n, -1, -1, -1), ref_clip=ref_clip.expand(n, -1, -1),
                     action=torch.full((n,), meta["actions"].index(act), device=dev),
                     direction=torch.arange(n, device=dev),
                     style=torch.full((n,), meta["styles"].index(style), device=dev))
            vid = decode(vae, sample(model, sched, b, args.cfg, args.steps, args.seed), sf)
            grid.append(vid)
            for d, clipv in zip(DIRS, vid):
                fd = args.out / name / act / d
                fd.mkdir(parents=True, exist_ok=True)
                for t, f in enumerate(clipv):
                    Image.fromarray(f).save(fd / f"f{t:02d}.png")
            print(f"[infer] {name} ({style}) {act} done", flush=True)

        ref_u8 = (rgb * 255).astype(np.uint8)
        head, lw = 14, 96
        frames = []
        for t in range(T):
            cv = Image.new("RGB", (lw + (1 + len(DIRS)) * S, head + len(actions) * S), (40, 40, 40))
            d = ImageDraw.Draw(cv)
            for j, dn in enumerate(["ref"] + DIRS):
                d.text((lw + j * S + 4, 1), dn, fill=(255, 255, 255))
            for i, act in enumerate(actions):
                y = head + i * S
                d.text((4, y + S // 2 - 6), act.replace("mx_", ""), fill=(255, 255, 255))
                cv.paste(Image.fromarray(ref_u8), (lw, y))
                for j in range(len(DIRS)):
                    cv.paste(Image.fromarray(grid[i][j, t]), (lw + (j + 1) * S, y))
            frames.append(cv)
        q = [f.quantize(128) for f in frames]
        q[0].save(args.out / f"{name}.gif", save_all=True, append_images=q[1:], duration=1000 // 12, loop=0)
        prev = Image.new("RGB", (frames[0].width, 2 * frames[0].height))
        prev.paste(frames[0], (0, 0))
        prev.paste(frames[T // 2], (0, frames[0].height))
        prev.save(args.out / f"{name}.png")


if __name__ == "__main__":
    main()
