"""Generate out-of-distribution reference characters with plain SD 1.5 text-to-image.

The images are produced by the same base model (CreativeML OpenRAIL-M), so they carry no
third-party copyright and can be shown in the paper. Each image is cut out from its plain
background by a flood fill from the border, cropped, scaled to the training framing
(figure ~104 px tall, feet at y~118, centred) and saved as a 128x128 RGBA PNG.

  python scripts/gen_ood_refs.py --out data/raw/ood --n 4
"""
import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROMPTS = {
    "knight": "single full body 2d game character, armored knight with a sword, standing, front view, game character concept art, simple flat solid grey background",
    "mage": "single full body 2d game character, wizard in a long blue robe and pointed hat, standing, front view, game character concept art, simple flat solid grey background",
    "robot": "single full body 2d game character, small orange robot with two legs, standing, front view, game character concept art, simple flat solid grey background",
    "ranger": "single full body 2d game character, green hooded archer, standing, front view, game character concept art, simple flat solid grey background",
    "pirate": "single full body 2d game character, pirate with a red bandana and black boots, standing, front view, game character concept art, simple flat solid grey background",
    "girl": "single full body 2d game character, girl in a yellow jacket and jeans, standing, front view, game character concept art, simple flat solid grey background",
}
NEG = "isometric map, tiles, scene, many characters, cropped, cut off, multiple characters, text, watermark, frame, shadow, scenery, background objects"


def cutout(rgb, tol=40):
    """Background = pixels connected to the border whose colour is within tol of the border median."""
    h, w, _ = rgb.shape
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bgc = np.median(border, 0)
    close = np.abs(rgb.astype(int) - bgc).max(-1) < tol
    bg = np.zeros((h, w), bool)
    q = deque((y, x) for y in range(h) for x in (0, w - 1) if close[y, x])
    q.extend((y, x) for x in range(w) for y in (0, h - 1) if close[y, x])
    for y, x in q:
        bg[y, x] = True
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and close[ny, nx] and not bg[ny, nx]:
                bg[ny, nx] = True
                q.append((ny, nx))
    return ~bg


def frame(rgb, mask, size=128, height=104, feet=118):
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgba = np.dstack([rgb, mask.astype(np.uint8) * 255])[y0:y1, x0:x1]
    im = Image.fromarray(rgba)
    s = height / (y1 - y0)
    if (x1 - x0) * s > size - 8:
        s = (size - 8) / (x1 - x0)
    im = im.resize((max(1, round((x1 - x0) * s)), max(1, round((y1 - y0) * s))), Image.LANCZOS)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(im, ((size - im.width) // 2, feet - im.height), im)
    return out, (y1 - y0) / rgb.shape[0]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", type=Path, default=Path("data/raw/ood"))
    a.add_argument("--n", type=int, default=4, help="candidates per prompt")
    a.add_argument("--seed", type=int, default=0)
    args = a.parse_args()
    from diffusers import StableDiffusionPipeline
    from loopsprites.model import SD
    pipe = StableDiffusionPipeline.from_pretrained(SD, variant="fp16", torch_dtype=torch.float16,
                                                   safety_checker=None, requires_safety_checker=False).to("cuda")
    (args.out / "raw").mkdir(parents=True, exist_ok=True)
    (args.out / "ref").mkdir(parents=True, exist_ok=True)
    for name, p in PROMPTS.items():
        g = torch.Generator("cuda").manual_seed(args.seed)
        ims = pipe([p] * args.n, negative_prompt=[NEG] * args.n, num_inference_steps=30,
                   guidance_scale=7.5, generator=g).images
        for k, im in enumerate(ims):
            rgb = np.array(im.convert("RGB"))
            im.save(args.out / "raw" / f"{name}_{k}.png")
            mask = cutout(rgb)
            if mask.sum() < 2000:
                print(name, k, "empty mask")
                continue
            ref, frac = frame(rgb, mask)
            ref.save(args.out / "ref" / f"{name}_{k}.png")
            print(name, k, f"fg {mask.mean():.2f} height {frac:.2f}", flush=True)


if __name__ == "__main__":
    main()
