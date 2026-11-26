"""Dataset: encode clips once (SD VAE latents + CLIP tokens of references), then sample
batches from the cache on the GPU.

Cache (one file per dataset/styles):  data/cache/<name>.pt
  lat      (N, T, 4, h, w)  fp16   clip latents         lat_f: horizontally flipped
  meta     (N, 5) long             char_id, action_id, dir_id, style_id, split(0 train/1 val)
  ref_lat  (M, 4, h, w)     fp16   ref latents (char x style x dir)   ref_lat_f: flipped
  ref_clip (M, 257, 1024)   fp16   CLIP ViT-L/14 tokens of refs        ref_clip_f
  ref_key  (M, 3) long             char_id, style_id, dir_id
Sprites are RGBA; they are composited on a flat grey background before encoding (the
VAE is RGB-only). Alpha is not modelled yet.

  uv run python -m loopsprites.data data/processed/mvp --name mvp
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DIRS = ["S", "SE", "E", "NE", "N", "NW", "W", "SW"]
FLIP_DIR = {"S": "S", "N": "N", "E": "W", "W": "E", "SE": "SW", "SW": "SE", "NE": "NW", "NW": "NE"}
FLIP_IDX = torch.tensor([DIRS.index(FLIP_DIR[d]) for d in DIRS])
BG = 0.5


def load_rgb(path, bg=BG, size=128):
    im = Image.open(path).convert("RGBA")
    if im.size != (size, size):  # 'pixel' style is 64px: nearest-upscale keeps the blocks
        im = im.resize((size, size), Image.NEAREST)
    a = np.asarray(im, dtype=np.float32) / 255
    return a[..., :3] * a[..., 3:] + bg * (1 - a[..., 3:])


@torch.no_grad()
def build_cache(root: Path, name: str, styles=None, device="cuda", bs=64):
    from diffusers import AutoencoderKL
    from transformers import CLIPImageProcessor, CLIPVisionModel

    from loopsprites.model import CLIP, SD

    idx = json.loads((root / "index.json").read_text())
    clips = [c for c in idx["clips"] if styles is None or c["style"] in styles]
    chars = sorted({c["char"] for c in clips})
    actions = sorted({c["action"] for c in clips})
    style_names = sorted({c["style"] for c in clips})
    vae = AutoencoderKL.from_pretrained(SD, subfolder="vae", variant="fp16", torch_dtype=torch.float16).to(device)
    sf = vae.config.scaling_factor
    clip_proc = CLIPImageProcessor.from_pretrained(CLIP)
    clip = CLIPVisionModel.from_pretrained(CLIP, torch_dtype=torch.float16).to(device)

    def enc(imgs):  # list of HxWx3 float -> latents (n,4,h,w), flipped latents
        x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).to(device, torch.float16) * 2 - 1
        out = []
        for xx in (x, x.flip(-1)):
            out.append(torch.cat([vae.encode(xx[i:i + bs]).latent_dist.mean * sf
                                  for i in range(0, len(xx), bs)]).cpu())
        return out

    def clip_tok(imgs):
        out = []
        for flip in (False, True):
            ims = [Image.fromarray((np.fliplr(i) if flip else i).__mul__(255).astype(np.uint8)) for i in imgs]
            px = clip_proc(images=ims, return_tensors="pt").pixel_values.to(device, torch.float16)
            out.append(torch.cat([clip(pixel_values=px[i:i + bs]).last_hidden_state
                                  for i in range(0, len(px), bs)]).cpu())
        return out

    lat, lat_f, meta = [], [], []
    for n, c in enumerate(clips):
        frames = [load_rgb(p) for p in sorted((root / c["path"]).glob("f*.png"))]
        l, lf = enc(frames)
        lat.append(l)
        lat_f.append(lf)
        meta.append([chars.index(c["char"]), actions.index(c["action"]), DIRS.index(c["dir"]),
                     style_names.index(c["style"]), int(c["split"] == "val")])
        if n % 200 == 0:
            print(f"[cache] clips {n}/{len(clips)}", flush=True)

    ref_imgs, ref_key = [], []
    for ch in chars:
        for s in style_names:
            for d in DIRS:
                p = root / ch / s / "ref" / f"{d}.png"
                if p.exists():
                    ref_imgs.append(load_rgb(p))
                    ref_key.append([chars.index(ch), style_names.index(s), DIRS.index(d)])
    rl, rlf = enc(ref_imgs)
    rc, rcf = clip_tok(ref_imgs)
    cache = dict(lat=torch.stack(lat), lat_f=torch.stack(lat_f), meta=torch.tensor(meta),
                 ref_lat=rl, ref_lat_f=rlf, ref_clip=rc, ref_clip_f=rcf, ref_key=torch.tensor(ref_key),
                 chars=chars, actions=actions, styles=style_names, dirs=DIRS, scaling_factor=sf)
    out = Path("data/cache") / f"{name}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, out)
    print(f"[cache] {len(clips)} clips, {len(ref_imgs)} refs -> {out}")
    return out


class Sampler:
    """Random training batches from the cache, all on `device`.

    Augmentations: random cyclic time shift (free, the model is equivariant anyway but it
    decorrelates), random horizontal flip with direction relabelling, random reference
    direction (the reference is the same character+style, but any of the 8 views)."""

    def __init__(self, cache: dict, split: str, device="cuda"):
        m = cache["meta"]
        keep = m[:, 4] == (1 if split == "val" else 0)
        self.idx = torch.nonzero(keep).flatten()
        self.dev = device
        # ref CLIP tokens are big (refs x 257 x 1024, ~6 GB per copy for 300 chars): keep them
        # in host RAM and move only the batch; everything else lives on the GPU.
        host = {"ref_clip", "ref_clip_f"}
        self.c = {k: (v.to(device) if torch.is_tensor(v) and k not in host else v)
                  for k, v in cache.items()}
        # (char, style, dir) -> ref row
        rk = cache["ref_key"]
        self.ref_index = torch.full((rk[:, 0].max() + 1, rk[:, 1].max() + 1, 8), -1, dtype=torch.long)
        self.ref_index[rk[:, 0], rk[:, 1], rk[:, 2]] = torch.arange(len(rk))
        self.ref_index = self.ref_index.to(device)

    def __len__(self):
        return len(self.idx)

    def batch(self, B, augment=True, ids=None):
        c, dev = self.c, self.dev
        i = ids.to(dev) if ids is not None else self.idx[torch.randint(len(self.idx), (B,))].to(dev)
        B = len(i)
        meta = c["meta"][i]
        flip = (torch.rand(B, device=dev) < 0.5) if augment else torch.zeros(B, dtype=torch.bool, device=dev)
        lat = torch.where(flip[:, None, None, None, None], c["lat_f"][i], c["lat"][i]).float()
        if augment:
            shift = torch.randint(lat.shape[1], (B,), device=dev)
            ar = (torch.arange(lat.shape[1], device=dev)[None] - shift[:, None]) % lat.shape[1]
            lat = lat[torch.arange(B, device=dev)[:, None], ar]
        direction = torch.where(flip, FLIP_IDX.to(dev)[meta[:, 2]], meta[:, 2])
        ref_dir = torch.randint(8, (B,), device=dev) if augment else torch.zeros(B, dtype=torch.long, device=dev)
        r = self.ref_index[meta[:, 0], meta[:, 3], ref_dir]
        f4 = flip[:, None, None, None]
        ref_lat = torch.where(f4, c["ref_lat_f"][r], c["ref_lat"][r]).float()
        rc = r.cpu()
        ref_clip = torch.where(flip[:, None, None], c["ref_clip_f"][rc].to(dev, non_blocking=True),
                               c["ref_clip"][rc].to(dev, non_blocking=True)).float()
        return dict(lat=lat, ref_lat=ref_lat, ref_clip=ref_clip, action=meta[:, 1],
                    direction=direction, style=meta[:, 3], char=meta[:, 0])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("--name", required=True)
    a.add_argument("--styles", default=None, help="comma list; default all")
    args = a.parse_args()
    build_cache(args.root, args.name, args.styles.split(",") if args.styles else None)
