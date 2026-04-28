"""
Inference script (v2): generate a radiology report from two chest X-ray images.

Loads a Stage 2 checkpoint (projector + LoRA adapters) and runs generation
on a pair of images supplied via CLI.

Usage:
    # With Stage 2 checkpoint (projector + LoRA)
    python scripts/infer_v2.py \\
        --img1 data/images/CXR1_1.png \\
        --img2 data/images/CXR1_2.png \\
        --stage2_ckpt_dir checkpoints/stage2/stage2_best

    # Stage 1 only (no LoRA)
    python scripts/infer_v2.py \\
        --img1 data/images/CXR1_1.png \\
        --img2 data/images/CXR1_2.png \\
        --stage1_ckpt checkpoints/stage1/stage1_best.pt \\
        --stage 1

    # Single image (lateral not available — img2 will be zero-padded)
    python scripts/infer_v2.py \\
        --img1 data/images/CXR1_1.png \\
        --stage2_ckpt_dir checkpoints/stage2/stage2_best

    # Override generation parameters
    python scripts/infer_v2.py \\
        --img1 foo.png --img2 bar.png \\
        --stage2_ckpt_dir checkpoints/stage2/stage2_best \\
        --max_new_tokens 256 --temperature 0.8 --top_p 0.95
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoTokenizer

from src.data.iu_xray_dual import get_image_transform
from src.models.vlm_llama import VLMLlama, VLMLlamaConfig


# ── Prompt templates ──────────────────────────────────────────────────────────

DUAL_IMAGE_PROMPT = (
    "Frontal View: <image>\nLateral View: <image>\n"
    "Based on these chest X-rays, describe the radiological findings."
)
SINGLE_IMAGE_PROMPT = (
    "Frontal View: <image>\n"
    "Based on this chest X-ray, describe the radiological findings."
)


# ── Image loading ─────────────────────────────────────────────────────────────

def load_image(path: str, transform) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    return transform(img)   # [3, 224, 224]


# ── Model loading ─────────────────────────────────────────────────────────────

def load_stage1_model(
    stage1_ckpt: str,
    lm_name: str,
    device: torch.device,
) -> VLMLlama:
    """Load a Stage 1 model (projector only, no LoRA)."""
    cfg   = VLMLlamaConfig(lm_name=lm_name, num_images=2)
    model = VLMLlama(cfg, device=str(device))
    model.freeze_vision_encoder()
    model.freeze_llm()
    ckpt_path = Path(stage1_ckpt)
    if ckpt_path.exists():
        model.load_connector(str(ckpt_path))
    else:
        print(f"[infer] WARNING: checkpoint not found at {ckpt_path} — using random weights.")
    model.connector = model.connector.to(device)
    model.eval()
    return model


def load_stage2_model(
    stage2_ckpt_dir: str,
    lm_name: str,
    device: torch.device,
) -> VLMLlama:
    """Load a Stage 2 model (projector + LoRA adapters)."""
    lora_target = ["q_proj", "k_proj", "v_proj", "o_proj",
                   "gate_proj", "up_proj", "down_proj"]
    cfg   = VLMLlamaConfig(lm_name=lm_name, num_images=2,
                           lora_target_modules=lora_target)
    model = VLMLlama(cfg, device=str(device))
    model.freeze_vision_encoder()
    model.freeze_llm()

    ckpt_dir = Path(stage2_ckpt_dir)

    # Load projector
    connector_pt = ckpt_dir / "connector.pt"
    if connector_pt.exists():
        model.load_connector(str(connector_pt))
    else:
        print(f"[infer] WARNING: connector not found at {connector_pt}")

    # Apply + load LoRA
    model.apply_lora(target_modules=lora_target)
    lora_dir = ckpt_dir / "lora_adapters"
    if lora_dir.exists():
        from peft import PeftModel
        base = model.llm.base_model.model
        model.llm = PeftModel.from_pretrained(base, str(lora_dir))
        print(f"[infer] LoRA adapters loaded from {lora_dir}")
    else:
        print(f"[infer] WARNING: LoRA adapters not found at {lora_dir} — using random LoRA.")

    model.connector = model.connector.to(device)
    model.eval()
    return model


# ── Inference ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def generate_report(
    model: VLMLlama,
    image1: torch.Tensor,
    image2: torch.Tensor,
    tokenizer: AutoTokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    """
    Generate a radiology report for the given image pair.

    Args:
        image1, image2 : [3, 224, 224] tensors (image2 = zeros if single-image)
        prompt         : instruction string with <image> placeholders
        device         : inference device

    Returns:
        Generated report string.
    """
    model.eval()
    connector_device = next(model.connector.parameters()).device

    # ── Visual tokens ─────────────────────────────────────────────────────────
    i1 = image1.unsqueeze(0).to(model.clip_encoder.device)
    i2 = image2.unsqueeze(0).to(model.clip_encoder.device)
    feat1 = model.clip_encoder(i1)
    feat2 = model.clip_encoder(i2)
    stacked       = torch.stack([feat1, feat2], dim=1).to(connector_device)
    visual_tokens = model.connector(stacked)   # [1, 2, D]

    # ── Tokenise prompt ───────────────────────────────────────────────────────
    enc       = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    input_ids = enc["input_ids"].to(connector_device)
    attn_mask = enc["attention_mask"].to(connector_device)

    # ── Build inputs_embeds ───────────────────────────────────────────────────
    embed_fn = (
        model.llm.base_model.model.model.embed_tokens
        if model._lora_applied
        else model.llm.model.embed_tokens
    )
    tok_emb       = embed_fn(input_ids).to(visual_tokens.dtype)
    inputs_embeds = torch.cat([visual_tokens, tok_emb], dim=1)

    vis_mask   = torch.ones(1, visual_tokens.shape[1],
                            device=connector_device, dtype=torch.long)
    full_attn  = torch.cat([vis_mask, attn_mask], dim=1)

    # ── Generate ──────────────────────────────────────────────────────────────
    out_ids = model.llm.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=full_attn,
        max_new_tokens=max_new_tokens,
        do_sample=(temperature > 0),
        temperature=temperature if temperature > 0 else 1.0,
        top_p=top_p,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_ids = out_ids[0][inputs_embeds.shape[1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a radiology report from chest X-ray images."
    )
    # Images
    parser.add_argument("--img1", type=str, required=True,
                        help="Path to frontal (PA) chest X-ray image.")
    parser.add_argument("--img2", type=str, default=None,
                        help="Path to lateral chest X-ray image. "
                             "Omit or leave blank for single-image mode.")
    # Checkpoint
    parser.add_argument("--stage", type=int, default=2, choices=[1, 2],
                        help="Which stage checkpoint to load (default: 2).")
    parser.add_argument("--stage1_ckpt", type=str,
                        default="checkpoints/stage1/stage1_best.pt",
                        help="Stage 1 checkpoint path (used when --stage 1).")
    parser.add_argument("--stage2_ckpt_dir", type=str,
                        default="checkpoints/stage2/stage2_best",
                        help="Stage 2 checkpoint directory (used when --stage 2).")
    # Model
    parser.add_argument("--lm_name", type=str,
                        default="meta-llama/Llama-3.2-1B-Instruct")
    # Generation
    parser.add_argument("--max_new_tokens", type=int,   default=128)
    parser.add_argument("--temperature",    type=float, default=0.7)
    parser.add_argument("--top_p",          type=float, default=0.9)
    args = parser.parse_args()

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = get_image_transform(image_size=224, augment=False)

    # ── Images ────────────────────────────────────────────────────────────────
    print(f"[infer] Loading image1: {args.img1}")
    image1 = load_image(args.img1, transform)

    if args.img2:
        print(f"[infer] Loading image2: {args.img2}")
        image2 = load_image(args.img2, transform)
        prompt = DUAL_IMAGE_PROMPT
        n_images = 2
    else:
        print("[infer] No image2 provided — using zero padding (single-image mode).")
        image2   = torch.zeros(3, 224, 224)
        prompt   = SINGLE_IMAGE_PROMPT
        n_images = 1

    print(f"[infer] num_images={n_images}  device={device}")

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    print(f"[infer] Loading tokenizer: {args.lm_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.lm_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Model ─────────────────────────────────────────────────────────────────
    if args.stage == 1:
        print(f"[infer] Loading Stage 1 model from {args.stage1_ckpt}")
        model = load_stage1_model(args.stage1_ckpt, args.lm_name, device)
    else:
        print(f"[infer] Loading Stage 2 model from {args.stage2_ckpt_dir}")
        model = load_stage2_model(args.stage2_ckpt_dir, args.lm_name, device)

    # ── Generate ──────────────────────────────────────────────────────────────
    print("\n[infer] Generating report ...\n")
    print(f"Prompt:\n  {prompt}\n")
    print("-" * 60)

    report = generate_report(
        model=model,
        image1=image1,
        image2=image2,
        tokenizer=tokenizer,
        prompt=prompt,
        device=device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    print(f"\nGenerated Report:\n  {report}")
    print("-" * 60)


if __name__ == "__main__":
    main()
