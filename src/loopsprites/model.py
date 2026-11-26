"""LoopUNet: SD1.5 image UNet + time-periodic temporal blocks + character conditioning.

Input  noisy latents     (B, T, 4, h, w)
Cond   reference latent  (B, 4, h, w)        concatenated to every frame (conv_in 4 -> 8)
       reference CLIP    (B, 257, 1024)      ViT-L/14 patch tokens -> cross-attention
       action/dir/style  (B,) ids            3 extra cross-attention tokens
Output eps prediction    (B, T, 4, h, w)

A TemporalBlock (periodic, zero-init) runs after every ResnetBlock2D via a forward hook,
so the pretrained UNet code is untouched and the model starts as "SD per frame".
"""
import torch
import torch.nn as nn
from diffusers import UNet2DConditionModel
from diffusers.models.resnet import ResnetBlock2D

from loopsprites.periodic import TemporalBlock

SD = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CLIP = "openai/clip-vit-large-patch14"


class LoopUNet(nn.Module):
    def __init__(self, T=16, n_actions=8, n_dirs=8, n_styles=8, clip_dim=1024, pretrained=SD,
                 time_pad="circular", time_pos="circulant"):
        super().__init__()
        self.T = T
        unet = UNet2DConditionModel.from_pretrained(pretrained, subfolder="unet", variant="fp16",
                                                    torch_dtype=torch.float32)
        old = unet.conv_in
        new = nn.Conv2d(8, old.out_channels, old.kernel_size, padding=old.padding)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, :4] = old.weight
            new.bias.copy_(old.bias)
        unet.conv_in = new
        unet.register_to_config(in_channels=8)
        self.unet = unet

        ctx = unet.config.cross_attention_dim  # 768
        self.ctx_proj = nn.Linear(clip_dim, ctx)
        self.act_emb = nn.Embedding(n_actions, ctx)
        self.dir_emb = nn.Embedding(n_dirs, ctx)
        self.style_emb = nn.Embedding(n_styles, ctx)

        self.temporal = nn.ModuleList()
        for m in unet.modules():
            if isinstance(m, ResnetBlock2D):
                tb = TemporalBlock(m.out_channels, T=T, pad=time_pad, pos=time_pos)
                self.temporal.append(tb)
                m.register_forward_hook(lambda mod, inp, out, tb=tb: tb(out))

    # ---- parameter groups
    def new_parameters(self):
        """Everything that is not a pretrained spatial UNet weight."""
        yield from self.temporal.parameters()
        yield from self.unet.conv_in.parameters()
        for m in (self.ctx_proj, self.act_emb, self.dir_emb, self.style_emb):
            yield from m.parameters()

    def spatial_parameters(self):
        new = {id(p) for p in self.new_parameters()}
        return [p for p in self.unet.parameters() if id(p) not in new]

    def context(self, clip_tokens, action, direction, style):
        tok = self.ctx_proj(clip_tokens)
        extra = torch.stack([self.act_emb(action), self.dir_emb(direction), self.style_emb(style)], 1)
        return torch.cat([tok, extra], 1)

    def forward(self, noisy, t, ref_lat, ctx):
        B, T = noisy.shape[:2]
        assert T == self.T
        x = torch.cat([noisy, ref_lat[:, None].expand(-1, T, -1, -1, -1)], 2).flatten(0, 1)
        out = self.unet(x, t.repeat_interleave(T), encoder_hidden_states=ctx.repeat_interleave(T, 0)).sample
        return out.view(B, T, *out.shape[1:])


def load_checkpoint(path):
    """-> (params, meta, step) from a training checkpoint (.pt) or a released .safetensors
    file (fp16 params; meta and step stored in the safetensors header)."""
    import json
    path = str(path)
    if path.endswith(".safetensors"):
        from safetensors import safe_open
        from safetensors.torch import load_file
        with safe_open(path, "pt") as f:
            hdr = f.metadata()
        params = {k: v.float() for k, v in load_file(path).items()}
        return params, json.loads(hdr["meta"]), int(hdr["step"])
    ck = torch.load(path, weights_only=False, map_location="cpu")
    return ck["params"], ck["meta"], ck["step"]


def build_from_checkpoint(path):
    params, meta, step = load_checkpoint(path)
    m = LoopUNet(T=meta["T"], n_actions=len(meta["actions"]), n_styles=len(meta["styles"]),
                 time_pad=meta.get("time_pad", "circular"), time_pos=meta.get("time_pos", "circulant"))
    res = m.load_state_dict(params, strict=False)
    return m, meta, step, len(params), res
