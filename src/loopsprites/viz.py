"""Contact sheets, GIFs and loop-seam stats for rendered clips.

uv run python -m loopsprites.viz <char_dir>   # e.g. data/processed/test/char0007/default
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

BG = (40, 44, 52, 255)


def load_clip(d: Path) -> list[Image.Image]:
    return [Image.open(p).convert("RGBA") for p in sorted(d.glob("f*.png"))]


def on_bg(im: Image.Image, scale: int = 2) -> Image.Image:
    bg = Image.new("RGBA", im.size, BG)
    out = Image.alpha_composite(bg, im)
    return out.resize((im.width * scale, im.height * scale), Image.NEAREST)


def seam_score(frames) -> float:
    """Wrap-around step ||x_0 - x_{T-1}|| relative to its neighbouring steps
    (x_{T-1}-x_{T-2} and x_1-x_0). ~1.0 = no seam; a jump at the loop point gives >> 1.
    Comparing to neighbours (not the cycle mean) keeps smooth-but-uneven motion at ~1."""
    x = np.stack([np.asarray(f, dtype=np.float32) for f in frames])
    steps = [np.abs(x[(t + 1) % len(x)] - x[t]).mean() for t in range(len(x))]
    neighbours = 0.5 * (steps[-2] + steps[0])
    return float(steps[-1] / max(neighbours, 1e-6))


def sheet(rows: list[list[Image.Image]], scale=2) -> Image.Image:
    w, h = rows[0][0].width * scale, rows[0][0].height * scale
    cols = max(len(r) for r in rows)
    out = Image.new("RGBA", (cols * w, len(rows) * h), BG)
    for i, r in enumerate(rows):
        for j, im in enumerate(r):
            out.paste(on_bg(im, scale), (j * w, i * h))
    return out


def process(char_dir: Path, scale=2):
    meta = json.loads((char_dir / "meta.json").read_text())
    vis = char_dir / "_vis"
    vis.mkdir(exist_ok=True)
    refs = [Image.open(char_dir / "ref" / f"{d}.png").convert("RGBA") for d in meta["dirs"]]
    sheet([refs], scale).save(vis / "ref.png")
    stats = {}
    for action in meta["actions"]:
        clips = [load_clip(char_dir / action / d) for d in meta["dirs"]]
        sheet(clips, scale).save(vis / f"{action}_sheet.png")
        # all directions side by side, animated
        gif_frames = [sheet([[c[t] for c in clips]], scale).convert("RGB") for t in range(len(clips[0]))]
        gif_frames[0].save(vis / f"{action}.gif", save_all=True, append_images=gif_frames[1:],
                           duration=1000 // 12, loop=0)
        stats[action] = {d: round(seam_score(c), 3) for d, c in zip(meta["dirs"], clips)}
    (vis / "seam.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))
    return vis


def preview_char(char_dir: Path, out_dir: Path, styles=None, scale=1):
    """Small per-character preview for eyeballing remote datasets (~100-300 KB):
      <char>.png  rows = styles, cols = 8 directions (frame 0 of the first action) + ref
      <char>.gif  default style, first action, all 8 directions animated
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    styles = styles or [s.name for s in sorted(char_dir.iterdir()) if (s / "meta.json").exists()]
    meta = json.loads((char_dir / styles[0] / "meta.json").read_text())
    act, dirs = meta["actions"][0], meta["dirs"]
    res = 128
    rows = []
    for s in styles:
        sd = char_dir / s
        row = [Image.open(sd / act / d / "f00.png").convert("RGBA").resize((res, res), Image.NEAREST)
               for d in dirs]
        row.append(Image.open(sd / "ref" / f"{dirs[0]}.png").convert("RGBA").resize((res, res), Image.NEAREST))
        rows.append(row)
    sheet(rows, scale).convert("RGB").save(out_dir / f"{char_dir.name}.png", optimize=True)
    base = char_dir / ("default" if "default" in styles else styles[0])
    clips = [load_clip(base / act / d) for d in dirs]
    frames = [sheet([[c[t] for c in clips]], scale).convert("RGB")
              .quantize(64, method=Image.Quantize.MEDIANCUT) for t in range(len(clips[0]))]
    frames[0].save(out_dir / f"{char_dir.name}.gif", save_all=True, append_images=frames[1:],
                   duration=1000 // 12, loop=0, optimize=True)


def compare_styles(root: Path, action="walk", d="SE", t=4, cell=128):
    """Grid: rows = styles, columns = characters (one frame each), saved to root/_compare.png."""
    chars = sorted(p for p in root.glob("char*") if p.is_dir())
    styles = sorted({s.name for c in chars for s in c.iterdir() if s.is_dir()},
                    key=lambda s: ("default", "flat", "toon", "toon_outline", "pixel").index(s)
                    if s in ("default", "flat", "toon", "toon_outline", "pixel") else 99)
    rows = []
    for s in styles:
        row = []
        for c in chars:
            f = c / s / action / d / f"f{t:02d}.png"
            im = Image.open(f).convert("RGBA") if f.exists() else Image.new("RGBA", (cell, cell))
            row.append(im.resize((cell, cell), Image.NEAREST))
        rows.append(row)
    out = sheet(rows, 2)
    out.save(root / "_compare.png")
    return root / "_compare.png", styles, [c.name for c in chars]


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        print(compare_styles(Path(sys.argv[2])))
    elif sys.argv[1] == "preview":  # preview <char_dir> <out_dir>
        preview_char(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        for p in sys.argv[1:]:
            print(process(Path(p)))
