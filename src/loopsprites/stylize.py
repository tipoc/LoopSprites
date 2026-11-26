"""Turn multilayer-EXR render passes into styled RGBA sprites.

One Blender render (Combined, Diffuse Color, Diffuse Direct, Depth, Normal) -> many styles:

  default       Combined pass (Eevee lit render)
  flat          albedo only (Diffuse Color)
  toon          albedo x banded diffuse light
  toon_outline  toon + 1px dark outline from alpha / depth / normal edges
  pixel         toon_outline at half resolution, binary alpha, shared palette per character

uv run python -m loopsprites.stylize data/raw/renders/char0007 data/processed/test [styles...]
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import OpenEXR
from PIL import Image

STYLES = ("default", "flat", "toon", "toon_outline", "pixel")


# ---------------------------------------------------------------- io
def load_passes(path: Path) -> dict:
    out = {}
    with OpenEXR.File(str(path), separate_channels=True) as f:
        for part in f.parts:
            for name, ch in part.channels.items():
                layer, c = name.rsplit(".", 1)
                out.setdefault(layer.split(".", 1)[1], {})[c] = ch.pixels.astype(np.float32)

    def stack(layer, chans):
        return np.stack([out[layer][c] for c in chans], -1)

    rgba = stack("Combined", "RGBA")
    return dict(
        rgba=rgba,
        alpha=rgba[..., 3],
        albedo=stack("Diffuse Color", "RGB"),
        light=stack("Diffuse Direct", "RGB"),
        depth=out["Depth"]["Z"],
        normal=stack("Normal", "XYZ"),
    )


def lin2srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def to_image(rgb_lin, alpha) -> Image.Image:
    rgb = (lin2srgb(rgb_lin) * 255 + 0.5).astype(np.uint8)
    a = (np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, a]), "RGBA")


# ---------------------------------------------------------------- styles
def lum(x):
    return x @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def unpremul(rgb, a):
    return rgb / np.maximum(a, 1e-4)[..., None]


def toon_shade(p, levels=(0.3, 0.65, 1.05), cuts=(0.25, 0.6), light_ref=1.1):
    """Banded diffuse light. light_ref = diffuse-direct luminance that counts as 'fully lit'
    (fixed constant, not per-frame, so bands don't flicker over the loop)."""
    L = lum(unpremul(p["light"], p["alpha"])) / light_ref
    idx = np.digitize(L, cuts)
    return np.asarray(levels, np.float32)[idx]


def edges(p, depth_thr=0.15, alpha_thr=0.5):
    """1px outline mask: foreground pixels whose 4-neighbour is background (silhouette) or
    much farther away (limb in front of body). Normal-based edges were tried and dropped:
    hair cards and cloth folds turn them into interior speckle noise."""
    fg = p["alpha"] > alpha_thr
    d = np.where(fg, np.minimum(p["depth"], 1e3), 1e3)
    e = np.zeros_like(fg)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        d2 = np.roll(d, (dy, dx), (0, 1))
        fg2 = np.roll(fg, (dy, dx), (0, 1))
        e |= fg & ~fg2
        e |= fg & fg2 & (d2 - d > depth_thr)  # neighbour farther -> I'm the front edge
    return e


def stylize(p, style):
    a = p["alpha"]
    if style == "default":
        return unpremul(p["rgba"][..., :3], a), a
    alb = unpremul(p["albedo"], a)
    if style == "flat":
        return alb, a
    rgb = alb * toon_shade(p)[..., None]
    if style == "toon":
        return rgb, a
    if style in ("toon_outline", "pixel"):
        e = edges(p)
        rgb = np.where(e[..., None], alb * 0.25, rgb)
        return rgb, a
    raise ValueError(style)


def downsample2(rgb, a):
    """Alpha-aware 2x box downsample, then binary alpha (crisp pixel-art silhouette)."""
    H, W = a.shape
    pr = (rgb * a[..., None]).reshape(H // 2, 2, W // 2, 2, 3).mean((1, 3))
    aa = a.reshape(H // 2, 2, W // 2, 2).mean((1, 3))
    rgb2 = pr / np.maximum(aa, 1e-4)[..., None]
    return rgb2, (aa > 0.5).astype(np.float32)


# ---------------------------------------------------------------- driver
def frames_of(char_dir: Path):
    meta = json.loads((char_dir / "meta.json").read_text())
    items = [(Path("ref") / f"{d}", char_dir / "ref" / f"{d}.exr") for d in meta["dirs"]]
    for act in meta["actions"]:
        for d in meta["dirs"]:
            for f in sorted((char_dir / act / d).glob("f*.exr")):
                items.append((Path(act) / d / f.stem, f))
    return meta, items


def process_char(char_dir: Path, out_root: Path, styles=STYLES, n_colors=24):
    meta, items = frames_of(char_dir)
    passes = {rel: load_passes(f) for rel, f in items}
    for style in styles:
        dst = out_root / char_dir.name / style
        imgs = {}
        for rel, p in passes.items():
            rgb, a = stylize(p, style)
            if style == "pixel":
                rgb, a = downsample2(rgb, a)
            imgs[rel] = to_image(rgb, a)
        if style == "pixel":  # one palette for the whole character -> no colour flicker
            fg = np.concatenate([np.asarray(im)[..., :3][np.asarray(im)[..., 3] > 0]
                                 for im in imgs.values()])
            pal = Image.fromarray(fg[None]).quantize(n_colors, method=Image.Quantize.MEDIANCUT)
            for rel, im in imgs.items():
                q = im.convert("RGB").quantize(palette=pal, dither=Image.Dither.NONE).convert("RGB")
                imgs[rel] = Image.merge("RGBA", (*q.split(), im.getchannel("A")))
        for rel, im in imgs.items():
            path = dst / rel.with_suffix(".png")
            path.parent.mkdir(parents=True, exist_ok=True)
            im.save(path)
        m = dict(meta, style=style, res=meta["res"] // (2 if style == "pixel" else 1))
        (dst / "meta.json").write_text(json.dumps(m, indent=1))
        print("styled", dst)


if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    styles = sys.argv[3:] or STYLES
    process_char(src, out, styles)
