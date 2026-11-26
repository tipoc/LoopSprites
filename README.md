# LoopSprites: Seamless Looping Sprite Animation with Time-Periodic Video Diffusion

This repository contains the code and materials for the paper

> **Seamless Looping Sprite Animation with Time-Periodic Video Diffusion and Character Reference Conditioning**
> Olzhas Turar, Al-Farabi Kazakh National University.
> *Paper link: coming soon.*

LoopSprites generates looping walk / run / idle cycles for isometric 2D games. The inputs
are a single reference image of a character, an action label, one of the 8 isometric
directions and a rendering style. The output is a 16-frame, 128×128 cycle whose last frame
flows into the first without a seam.

![Loop seams: ground truth, ours, AnimateDiff-style, AnimateDiff-style + cross-fade](docs/media/loop_seam_comparison.gif)

*Held-out clips with the largest seams of the AnimateDiff-style baseline. Rows, top to
bottom: ground truth, ours (periodic), AnimateDiff-style, AnimateDiff-style + cross-fade.
The red border marks the first frame after the loop wraps. The bars under each clip show
the 16 frame-to-frame steps; the wrap step is red. The animation is made with
[`paper/make_compare_video.py`](paper/make_compare_video.py).*

## Key idea

All temporal layers of the video diffusion model are **periodic**:

- temporal convolutions use **circular padding**;
- temporal self-attention uses a learned **circulant relative bias** `b[(j - i) mod T]`.

With these layers the denoiser and the whole DDIM + classifier-free-guidance sampler are
**exactly equivariant to cyclic time shifts**. The paper proves this. As a result, the
generated clips have no preferred first frame, and the wrap-around step is statistically
the same as every other step. The periodic blocks are inserted as zero-initialised residual
layers into a pretrained Stable Diffusion 1.5 UNet, in the same way as an AnimateDiff-style
motion module.

The implementation is in [`src/loopsprites/periodic.py`](src/loopsprites/periodic.py). The
equivariance property is checked in [`tests/test_periodic.py`](tests/test_periodic.py).

## Main results

The table shows results on 512 held-out clips of unseen characters. All models use the
same data and the same budget: 40k steps with only the new layers trained. Seam ratios
closer to 1 are better.

| Temporal conv | Temporal attention | seam `r_acc` | visible seams | shift-equivariance error ↓ | PSNR ↑ |
|---|---|---|---|---|---|
| zero pad | absolute PE (AnimateDiff-style) | 1.213 | 7.0 % | 0.396 | 23.02 |
| zero pad | linear relative bias | 1.207 | 6.4 % | 0.346 | 23.10 |
| zero pad | circulant bias | 1.183 | 5.5 % | 0.281 | 22.84 |
| circular | absolute PE | 1.101 | 2.5 % | 0.362 | 22.95 |
| **circular** | **circulant bias (ours)** | **1.092** | **1.8 %** | **0.026** | **23.52** |

A second training seed confirms the direction of the result. With longer training and a
fine-tuned UNet, the model reaches 26.1 dB PSNR. See the paper for the full evaluation,
bootstrap confidence intervals and limitations.

## Repository layout

```
src/loopsprites/
  periodic.py       circular temporal conv, circulant attention, temporal block
  model.py          LoopUNet: SD 1.5 UNet + periodic temporal blocks + conditioning
  build_dataset.py  dataset pipeline: parallel Blender rendering -> stylisation -> index
  stylize.py        5 rendering styles (default, flat, pixel, toon, toon_outline)
  data.py           latent / CLIP cache and GPU batch sampler
  train.py          training (new layers only, or + full UNet fine-tuning)
  evaluate.py       seam, equivariance, PSNR/SSIM, CLIP metrics on held-out clips
  infer.py          sprite sheets for arbitrary reference images
blender/            Blender scripts: MPFB characters, Mixamo retargeting, isometric render
scripts/            run scripts used for the paper experiments (2x RTX 5090 server)
paper/fig_*.py      scripts that produce the paper figures
tests/              unit tests (shift equivariance of the temporal block)
docs/STACK.md       design notes (in Russian)
```

## Installation

Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/) are required. PyTorch is installed
from the CUDA 12.8 index.

```bash
uv sync
uv run pytest tests
```

The dataset pipeline also needs [Blender](https://www.blender.org) 5.1 with the
[MPFB](https://static.makehumancommunity.org/mpfb.html) extension and the CC0 MakeHuman
asset packs. [`scripts/titan_fetch_mpfb.sh`](scripts/titan_fetch_mpfb.sh) installs them.

## Pretrained weights

The trained checkpoints are attached to the
[GitHub Releases](../../releases) of this repository.

| File | Contents |
|---|---|
| `loopsprites_a1.safetensors` | best model: full UNet fine-tuned, 130k steps |
| `loopsprites_a0.safetensors` | periodic temporal layers only (frozen SD 1.5 UNet), 220k steps |

Generate sprites for your own character. The reference is a 128×128 RGBA PNG with the
figure about 104 px tall and the feet near y = 118. The available styles are `default`,
`flat`, `pixel`, `toon` and `toon_outline`.

```bash
uv run python -m loopsprites.infer --ckpt loopsprites_a1.safetensors \
    --refs my_character.png:default --out runs/my_character
```

The output is a GIF and a PNG grid for each reference, plus the raw frames for every
action and direction.

## Reproducing the experiments

1. **Motion data.** Download the looping clips *Walking*, *Standard Walk* and *Running* as
   FBX files from [Mixamo](https://www.mixamo.com) with your own account. Put them in
   `data/raw/mixamo/`. Mixamo motion cannot be redistributed, so the rendered dataset is not
   published.
2. **Render and stylise** 300 procedural characters × 4 actions × 8 directions × 5 styles:
   ```bash
   uv run python -m loopsprites.build_dataset --name v1 --n-chars 300 --jobs 12 \
       --blender /path/to/blender
   ```
   The characters are generated deterministically from their seeds, so the same command
   reproduces the dataset.
3. **Encode the latent cache:**
   `uv run python -m loopsprites.data data/processed/v1 --name v1`
4. **Train** the periodic model and the baselines.
   [`scripts/titan_train_v1.sh`](scripts/titan_train_v1.sh) and
   [`scripts/titan_train_baselines.sh`](scripts/titan_train_baselines.sh) have the exact
   settings. The baselines use `--time-pad zeros` and `--time-pos abs|linear`:
   ```bash
   uv run python -m loopsprites.train --cache data/cache/v1.pt --run v1_a0 --steps 40000
   ```
5. **Evaluate** on the 512 held-out clips. [`scripts/titan_eval.sh`](scripts/titan_eval.sh)
   has the full set of models:
   ```bash
   uv run python -m loopsprites.evaluate --models ours=runs/v1_a0/ckpt_last.pt --n 512
   ```

## Citation

The citation will be added once the paper is published.

```bibtex
@article{turar_loopsprites,
  author  = {Turar, Olzhas},
  title   = {Seamless Looping Sprite Animation with Time-Periodic Video Diffusion and
             Character Reference Conditioning},
  year    = {2026},
  note    = {under review}
}
```

## Licence

- **Code:** MIT, see [LICENSE](LICENSE).
- **Model weights:** derived from Stable Diffusion v1.5 and distributed under the
  [CreativeML Open RAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license)
  licence, including its use-based restrictions.
- **Third-party assets:** the MakeHuman / MPFB assets used for rendering are CC0. Mixamo
  animations are subject to Adobe's terms and are not included.
