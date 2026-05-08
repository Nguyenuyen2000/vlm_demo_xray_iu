"""
Inference script (v1): generate a radiology report from two chest X-ray images.

Loads a Stage 2 checkpoint (projector + LoRA adapters) and runs generation
on a pair of images supplied via CLI.

Usage:
    # With Stage 2 checkpoint (projector + LoRA)
    python scripts/infer_v1.py \\
        --img1 data/images/CXR1_1.png \\
        --img2 data/images/CXR1_2.png \\
        --stage2_ckpt_dir checkpoints/stage2/stage2_best

    # Stage 1 only (no LoRA)
    python scripts/infer_v1.py \\
        --img1 data/images/CXR1_1.png \\
        --img2 data/images/CXR1_2.png \\
        --stage1_ckpt checkpoints/stage1/stage1_best.pt \\
        --stage 1

    # Single image (lateral not available — img2 will be zero-padded)
    python scripts/infer_v1.py \\
        --img1 data/images/CXR1_1.png \\
        --stage2_ckpt_dir checkpoints/stage2/stage2_best

    # Override generation parameters
    python scripts/infer_v1.py \\
        --img1 foo.png --img2 bar.png \\
        --stage2_ckpt_dir checkpoints/stage2/stage2_best \\
        --max_new_tokens 256 --temperature 0.8 --top_p 0.95
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoTokenizer

from src.data.iu_xray_dual import get_image_transform
from src.models.vlm_llama import VLMLlama, VLMLlamaConfig


# ── Prompt templates ──────────────────────────────────────────────────────────

DUAL_IMAGE_PROMPT = "Analyze the provided chest X-rays (frontal and lateral) and describe the radiological findings."
SINGLE_IMAGE_PROMPT = "Analyze the provided chest X-ray and describe the radiological findings."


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
    """
    model.eval()
    connector_device = next(model.connector.parameters()).device

    # ── 1. Visual tokens — patch tokens pooled to num_visual_tokens per image ──
    i1 = image1.unsqueeze(0).to(model.clip_encoder.device)
    i2 = image2.unsqueeze(0).to(model.clip_encoder.device)
    feat1 = model.clip_encoder.encode_patches(i1)              # [1, 49, 512]
    feat2 = model.clip_encoder.encode_patches(i2)              # [1, 49, 512]
    feat1 = model._pool_patches(feat1)                         # [1, 16, 512]
    feat2 = model._pool_patches(feat2)                         # [1, 16, 512]
    stacked       = torch.cat([feat1, feat2], dim=1).to(connector_device)  # [1, 32, 512]
    visual_tokens = model.connector(stacked)                   # [1, 32, D]

    # ── 2. Tokenise prompt ────────────────────────────────────────────────────
    enc       = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    input_ids = enc["input_ids"].to(connector_device)
    attn_mask = enc["attention_mask"].to(connector_device)

    # ── Create inputs_embeds ────────────────────
    inputs_embeds, full_attn = model._inject_visual_tokens(
        input_ids=input_ids,
        attention_mask=attn_mask,
        visual_tokens=visual_tokens,
        num_images=None
    )

    # ── Determine EOS token ───────────────────────────────────
    eos_token_id = tokenizer.eos_token_id
    if "<|eot_id|>" in tokenizer.vocab:
        eos_token_id = tokenizer.vocab["<|eot_id|>"]

    # ── Generate response ──────────────────────────────
    out_ids = model.llm.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=full_attn,
        max_new_tokens=max_new_tokens,
        do_sample=(temperature > 0),
        temperature=temperature if temperature > 0 else 1.0,
        top_p=top_p,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=eos_token_id,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
    )
    
    prefix_length = inputs_embeds.shape[1]
    # When inputs_embeds is used, generate() returns only the newly generated
    # token IDs — the input is not echoed back as token IDs.
    # Do NOT slice by prefix_length; decode the full output directly.
    return tokenizer.decode(out_ids[0], skip_special_tokens=True)


# ── Ground-truth lookup ───────────────────────────────────────────────────────

def find_groundtruth(jsonl_path: str, img1: str, img2: str | None) -> str | None:
    """
    Search a JSONL file for a record whose image paths match the given inputs.
    Matching is done on the resolved absolute paths (or basenames as fallback).
    Returns the 'output' field (ground truth report) if found, else None.
    """
    p1 = Path(img1).resolve()
    p2 = Path(img2).resolve() if img2 else None

    try:
        with open(jsonl_path) as f:
            records = [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        print(f"[infer] WARNING: JSONL file not found: {jsonl_path}")
        return None

    for rec in records:
        r1 = Path(rec.get("image1_path", "")).resolve()
        r2_raw = rec.get("image2_path")
        r2 = Path(r2_raw).resolve() if r2_raw else None

        # Match on resolved absolute path; fall back to basename comparison
        match1 = (r1 == p1) or (r1.name == p1.name)
        if p2 is not None:
            match2 = r2 is not None and ((r2 == p2) or (r2.name == p2.name))
        else:
            match2 = True  # single-image mode — ignore img2

        if match1 and match2:
            return rec.get("output")

    return None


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
    parser.add_argument("--max_new_tokens", type=int,   default=256)
    parser.add_argument("--temperature",    type=float, default=0.7)
    parser.add_argument("--top_p",          type=float, default=0.9)
    # Ground truth lookup
    parser.add_argument("--jsonl", type=str, default=None,
                        help="Path to a JSONL file (e.g. data/instruction_test.jsonl) "
                             "used to look up the ground-truth report for the given images.")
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

    # ── Input Prompt ─────────────────────────────────────────────────────────────
    # Must match the training prompt in iu_xray_dual.py exactly.
    user_text = "Analyze the provided chest X-rays and describe the radiological findings."
    chat_messages = [
        {"role": "system", "content": "You are a helpful and precise radiology assistant."},
        {"role": "user", "content": user_text}
    ]

    try:
        prompt = tokenizer.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True
        )
    except Exception:
        prompt = (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            "You are a helpful and precise radiology assistant.<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"{user_text}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )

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

    if args.jsonl:
        groundtruth = find_groundtruth(args.jsonl, args.img1, args.img2)
        if groundtruth:
            print(f"\nGround Truth:\n  {groundtruth}")
        else:
            print("\n[infer] Ground truth not found for the given image paths in the JSONL file.")
        print("-" * 60)

    print(f"\nGenerated Report:\n  {report}")
    print("-" * 60)


if __name__ == "__main__":
    main()
