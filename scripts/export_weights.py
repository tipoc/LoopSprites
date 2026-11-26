"""Export a training checkpoint to a release file: fp16 params only (no optimizer state),
with meta and step in the safetensors header.

  python scripts/export_weights.py runs/v1_a1/ckpt_last.pt release/loopsprites_a1.safetensors
  python scripts/export_weights.py runs/v1_a0/ckpt_last.pt release/loopsprites_a0.safetensors

Checkpoints store only the trained tensors (a0: temporal blocks, conv_in, conditioning;
a1: also the whole UNet); everything else is loaded from SD 1.5 when the model is built.
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def main():
    a = argparse.ArgumentParser()
    a.add_argument("src", type=Path)
    a.add_argument("dst", type=Path)
    args = a.parse_args()
    ck = torch.load(args.src, weights_only=False, map_location="cpu")
    params = ck["params"]
    out = {k: v.detach().to(torch.float16).contiguous() for k, v in params.items()}
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(args.dst), metadata={"meta": json.dumps(ck["meta"]), "step": str(ck["step"])})
    n = sum(v.numel() for v in out.values())
    print(f"{args.dst}: {len(out)} tensors, {n / 1e6:.1f}M params, "
          f"{args.dst.stat().st_size / 2**30:.2f} GiB, step {ck['step']}")


if __name__ == "__main__":
    main()
