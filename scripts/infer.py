"""
Inference script: load any stage checkpoint, run on a new X-ray image,
print the generated radiology report.

Usage:
    python scripts/infer.py --checkpoint checkpoints/pretrain/best.pt --image data/images/CXR1_1_IM-0001-3001.png
    python scripts/infer.py --checkpoint checkpoints/instruction/best.pt --image myimage.jpg --top_k 0 --temperature 0.8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from PIL import Image
from transformers import AutoTokenizer

from src.models.vlm import VLMModel
from src.data.iu_xray import get_image_transform


def infer(
    checkpoint: str,
    image_path: str,
    tokenizer_name: str = "bert-base-uncased",
    max_new_tokens: int = 128,
    temperature: float = 1.0,
    top_k: int = 50,
    device: str | None = None,
) -> str:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[Infer] Loading checkpoint: {checkpoint}")
    model = VLMModel.load(checkpoint, device=device).to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    transform = get_image_transform(image_size=224, augment=False)

    print(f"[Infer] Processing image: {image_path}")
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)  # [1, 3, 224, 224]

    with torch.no_grad():
        gen_ids = model.generate(
            image_tensor,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )

    report = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VLM inference on a chest X-ray image")
    parser.add_argument("--checkpoint",     required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--image",          required=True, help="Path to input image (PNG/JPG)")
    parser.add_argument("--tokenizer",      default="bert-base-uncased")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--temperature",    type=float, default=1.0)
    parser.add_argument("--top_k",          type=int, default=50)
    parser.add_argument("--device",         default=None)
    args = parser.parse_args()

    report = infer(
        checkpoint=args.checkpoint,
        image_path=args.image,
        tokenizer_name=args.tokenizer,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        device=args.device,
    )

    print("\n" + "="*60)
    print("GENERATED RADIOLOGY REPORT")
    print("="*60)
    print(report)
    print("="*60)


if __name__ == "__main__":
    main()
