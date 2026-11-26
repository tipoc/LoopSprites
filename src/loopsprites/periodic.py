"""Time-periodic temporal layers: time lives on the circle Z_T (frame T == frame 0).

Everything here is equivariant to a cyclic shift in time: rolling the input by s frames
rolls the output by s frames. So a network built from these + per-frame spatial layers
has no preferred "first frame" and no loop seam by construction.

- circular padding along T only (spatial dims untouched)
- temporal self-attention with a *relative* circulant bias b[h, (j - i) mod T]
  (an absolute positional encoding, even a periodic one, would break equivariance)

Non-periodic variants exist only as baselines/ablations for the paper:
  pad="zeros"  ordinary zero-padded temporal conv
  pos="abs"    sinusoidal absolute PE added to the tokens (AnimateDiff-style)
  pos="linear" relative bias b[h, j - i] without wrap-around (T5-style, 2T-1 values)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CircularTimeConv(nn.Module):
    """Conv over time at every pixel, kernel k, circular padding in T. x: (B, C, T, H, W)."""

    def __init__(self, c_in, c_out=None, k=3, pad="circular"):
        super().__init__()
        assert pad in ("circular", "zeros")
        self.k, self.pad = k, pad
        self.conv = nn.Conv3d(c_in, c_out or c_in, (k, 1, 1))

    def forward(self, x):
        p = self.k // 2
        mode = "circular" if self.pad == "circular" else "constant"
        return self.conv(F.pad(x, (0, 0, 0, 0, p, p), mode=mode))


class CircularTimeAttention(nn.Module):
    """Self-attention along T with a learnable circulant relative bias. x: (N, T, C)."""

    def __init__(self, c, heads=8, T=16, pos="circulant"):
        super().__init__()
        assert pos in ("circulant", "abs", "linear")
        self.h, self.T, self.pos = heads, T, pos
        self.qkv = nn.Linear(c, 3 * c, bias=False)
        self.out = nn.Linear(c, c)
        if pos == "circulant":
            self.rel_bias = nn.Parameter(torch.zeros(heads, T))
        elif pos == "linear":
            self.rel_bias = nn.Parameter(torch.zeros(heads, 2 * T - 1))
        else:  # fixed sinusoidal table, as in AnimateDiff's motion module
            t = torch.arange(T)[:, None].float()
            f = torch.exp(-math.log(10000.0) * torch.arange(0, c, 2).float() / c)
            pe = torch.zeros(T, c)
            pe[:, 0::2] = torch.sin(t * f)
            pe[:, 1::2] = torch.cos(t * f)[:, : c // 2]
            self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        N, T, C = x.shape
        assert T == self.T, f"model built for T={self.T}, got {T}"
        if self.pos == "abs":
            x = x + self.pe.to(x.dtype)
        q, k, v = self.qkv(x).view(N, T, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        ar = torch.arange(T, device=x.device)
        bias = None
        if self.pos == "circulant":
            bias = self.rel_bias[:, (ar[None, :] - ar[:, None]) % T]  # (h, T, T), circulant
        elif self.pos == "linear":
            bias = self.rel_bias[:, ar[None, :] - ar[:, None] + T - 1]  # Toeplitz, no wrap
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None if bias is None else bias.to(q.dtype))
        return self.out(y.transpose(1, 2).reshape(N, T, C))


class TemporalBlock(nn.Module):
    """Residual temporal mixing inserted after a per-frame 2D block.

    in/out: (B*T, C, H, W). Zero-initialised output -> identity at start, so a pretrained
    image UNet keeps its behaviour until the temporal weights learn something.
    """

    def __init__(self, c, T=16, heads=8, groups=32, pad="circular", pos="circulant"):
        super().__init__()
        self.T = T
        self.norm = nn.GroupNorm(math.gcd(groups, c), c)
        self.conv = CircularTimeConv(c, pad=pad)
        self.ln = nn.LayerNorm(c)
        self.attn = CircularTimeAttention(c, heads=heads if c % heads == 0 else 1, T=T, pos=pos)
        self.proj = nn.Linear(c, c)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        BT, C, H, W = x.shape
        T = self.T
        B = BT // T
        h = x.view(B, T, C, H, W).permute(0, 2, 1, 3, 4)  # B C T H W
        h = self.conv(F.silu(self.norm(h)))
        tok = h.permute(0, 3, 4, 2, 1).reshape(B * H * W, T, C)
        tok = tok + self.attn(self.ln(tok))
        tok = self.proj(tok)
        out = tok.view(B, H, W, T, C).permute(0, 3, 4, 1, 2).reshape(BT, C, H, W)
        return x + out
