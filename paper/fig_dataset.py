"""Dataset figure (CPU, run on titan from the repo root): python paper/fig_dataset.py
(a) diversity: 10 characters, reference pose, 'default' style, direction S
(b) one character, Mixamo walking, direction SE, every 2nd of 16 frames, all 5 styles"""
import json
from pathlib import Path

from PIL import Image, ImageDraw

root = Path("data/processed/v1")
idx = json.loads((root / "index.json").read_text())
chars = sorted({c["char"] for c in idx["clips"]})
S, BG = 128, (128, 128, 128)
styles = ["default", "flat", "toon", "toon_outline", "pixel"]


def tile(p):
    im = Image.open(p).convert("RGBA")
    if im.size != (S, S):
        im = im.resize((S, S), Image.NEAREST)
    bg = Image.new("RGBA", (S, S), BG + (255,))
    bg.alpha_composite(im)
    return bg.convert("RGB")


pick = chars[::30][:10]
a = Image.new("RGB", (10 * S, S + 16), (255, 255, 255))
d = ImageDraw.Draw(a)
for j, ch in enumerate(pick):
    a.paste(tile(root / ch / "default" / "ref" / "S.png"), (j * S, 16))
d.text((4, 2), "(a) random characters (reference pose, direction S)", fill=(0, 0, 0))

ch = pick[3]
lw = 90
b = Image.new("RGB", (lw + 8 * S, 16 + len(styles) * S), (255, 255, 255))
d = ImageDraw.Draw(b)
d.text((4, 2), "(b) Mixamo 'Walking', direction SE, frames 0,2,...,14", fill=(0, 0, 0))
for i, s in enumerate(styles):
    d.text((4, 16 + i * S + S // 2 - 6), s, fill=(0, 0, 0))
    for j, t in enumerate(range(0, 16, 2)):
        b.paste(tile(root / ch / s / "mx_walking" / "SE" / f"f{t:02d}.png"), (lw + j * S, 16 + i * S))
out = Image.new("RGB", (max(a.width, b.width), a.height + b.height + 8), (255, 255, 255))
out.paste(a, (0, 0))
out.paste(b, (0, a.height + 8))
Path("runs/paper_figs").mkdir(parents=True, exist_ok=True)
out.save("runs/paper_figs/dataset.png")
print("dataset.png", out.size, ch)
