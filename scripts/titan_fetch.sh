#!/usr/bin/env bash
# One-time downloads on titan (slow internet): python env + pretrained weights.
# Run detached:  nohup bash scripts/titan_fetch.sh > logs/fetch.log 2>&1 &
set -u
export PATH="$HOME/.local/bin:$PATH"
export HF_HUB_ENABLE_HF_TRANSFER=0
cd "$HOME/LoopSprites"

echo "=== [$(date)] uv sync"
uv sync && uv run python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())"

echo "=== [$(date)] HF weights"
uv run python - <<'EOF'
from huggingface_hub import snapshot_download

# SD 1.5 in diffusers format, fp16 safetensors only (~2 GB)
snapshot_download(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    allow_patterns=[
        "model_index.json", "scheduler/*", "tokenizer/*", "feature_extractor/*",
        "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
        "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
        "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
    ],
)
print("SD1.5 done", flush=True)

# CLIP ViT-L/14 (image encoder for character reference embedding, ~1.7 GB)
snapshot_download(
    "openai/clip-vit-large-patch14",
    allow_patterns=["*.json", "*.txt", "model.safetensors"],
)
print("CLIP done", flush=True)
EOF

echo "=== [$(date)] ALL DONE"
