"""
Preference dataset builder for Stage 3 (RLHF/PPO).

Generates chosen/rejected report pairs using:
1. Stage 2 model to generate 2 candidate reports per image (different temperatures)
2. Rule-based scoring:
   - Length score: prefer reports with 10–80 words
   - Keyword coverage: fraction of medical keywords found
   - Repetition penalty: penalize repeated n-grams

The higher-scored candidate → "chosen", lower → "rejected".

Output JSONL fields:
  - uid          : sample UID
  - image_path   : path to image
  - prompt       : instruction prompt
  - chosen       : better report text
  - rejected     : worse report text
  - chosen_score : rule-based score of chosen
  - rejected_score: rule-based score of rejected

Usage:
    python -m src.data.preference_dataset \
        --checkpoint checkpoints/instruction/best.pt \
        --data_root data/ \
        --output data/preference_pairs.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from transformers import AutoTokenizer

from src.data.iu_xray import load_dataset_index, split_dataset, DATA_ROOT, get_image_transform


# ── Medical keyword list (IU X-Ray domain) ───────────────────────────────────

MEDICAL_KEYWORDS = [
    "normal", "abnormal", "clear", "opacity", "effusion", "cardiomegaly",
    "pneumonia", "atelectasis", "pleural", "infiltrate", "consolidation",
    "nodule", "mass", "fracture", "calcification", "edema", "pneumothorax",
    "mediastinum", "hilar", "vascular", "aorta", "diaphragm", "rib",
    "heart", "lung", "lobe", "bilateral", "unilateral", "chest",
    "impression", "findings", "stable", "acute", "chronic", "mild",
    "moderate", "severe", "no acute", "unremarkable",
]


# ── Scoring function ──────────────────────────────────────────────────────────

def score_report(text: str) -> float:
    """
    Rule-based quality score for a radiology report.
    Higher = better.
    """
    words = text.lower().split()
    n = len(words)

    if n == 0:
        return 0.0

    # Length score: prefer 15–60 words
    if n < 5:
        length_score = 0.1
    elif n < 15:
        length_score = 0.5
    elif n <= 60:
        length_score = 1.0
    elif n <= 100:
        length_score = 0.8
    else:
        length_score = 0.5

    # Medical keyword coverage (fraction of keywords present)
    text_lower = text.lower()
    hits = sum(1 for kw in MEDICAL_KEYWORDS if kw in text_lower)
    keyword_score = min(hits / 5.0, 1.0)  # saturates at 5 keywords

    # Repetition penalty: fraction of unique bigrams
    bigrams = [tuple(words[i : i + 2]) for i in range(len(words) - 1)]
    unique_bigrams = len(set(bigrams))
    total_bigrams = max(len(bigrams), 1)
    repetition_score = unique_bigrams / total_bigrams

    # Coherence: not too many OOV-like token repeats (e.g., "[UNK] [UNK]")
    unk_fraction = words.count("[unk]") / max(n, 1)
    coherence_score = max(0.0, 1.0 - unk_fraction * 5)

    return (
        0.3 * length_score
        + 0.4 * keyword_score
        + 0.2 * repetition_score
        + 0.1 * coherence_score
    )


# ── Generate candidate pairs ──────────────────────────────────────────────────

def generate_preference_pairs(
    model,
    samples: list[dict],
    tokenizer: AutoTokenizer,
    device: torch.device,
    temperature_high: float = 1.2,
    temperature_low: float = 0.7,
    max_new_tokens: int = 128,
    batch_size: int = 8,
    min_score_gap: float = 0.05,
) -> list[dict]:
    """
    Generate chosen/rejected pairs for each sample.

    Args:
        model          : VLMModel (Stage 2 checkpoint)
        samples        : list of IU X-Ray sample dicts
        tokenizer      : tokenizer for decoding
        temperature_high: higher temperature → more diverse (usually lower quality)
        temperature_low : lower temperature → more conservative (usually higher quality)
        min_score_gap  : minimum quality gap between chosen and rejected

    Returns:
        list of preference pair dicts
    """
    from src.data.iu_xray import get_image_transform

    transform = get_image_transform(image_size=224, augment=False)
    model.eval()

    pairs = []
    for i in range(0, len(samples), batch_size):
        batch_samples = samples[i : i + batch_size]
        images = []
        for s in batch_samples:
            img = Image.open(s["image_path"]).convert("RGB")
            images.append(transform(img))

        image_batch = torch.stack(images).to(device)

        with torch.no_grad():
            # Candidate A: lower temperature (conservative)
            ids_a = model.generate(
                image_batch,
                bos_token_id=tokenizer.bos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                max_new_tokens=max_new_tokens,
                temperature=temperature_low,
                top_k=50,
            )
            # Candidate B: higher temperature (diverse)
            ids_b = model.generate(
                image_batch,
                bos_token_id=tokenizer.bos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                max_new_tokens=max_new_tokens,
                temperature=temperature_high,
                top_k=50,
            )

        for j, sample in enumerate(batch_samples):
            text_a = tokenizer.decode(ids_a[j], skip_special_tokens=True)
            text_b = tokenizer.decode(ids_b[j], skip_special_tokens=True)

            score_a = score_report(text_a)
            score_b = score_report(text_b)

            if abs(score_a - score_b) < min_score_gap:
                continue  # skip ambiguous pairs

            if score_a >= score_b:
                chosen, rejected = text_a, text_b
                chosen_score, rejected_score = score_a, score_b
            else:
                chosen, rejected = text_b, text_a
                chosen_score, rejected_score = score_b, score_a

            pairs.append(
                {
                    "uid": sample["uid"],
                    "image_path": sample["image_path"],
                    "prompt": "Describe the findings in this chest X-ray.",
                    "chosen": chosen,
                    "rejected": rejected,
                    "chosen_score": round(chosen_score, 4),
                    "rejected_score": round(rejected_score, 4),
                    "reference": sample["report"],
                }
            )

        if (i // batch_size + 1) % 10 == 0:
            print(f"[PreferenceDataset] Processed {i + len(batch_samples)}/{len(samples)} samples, {len(pairs)} pairs so far...")

    return pairs


# ── PyTorch Dataset for reward model training ─────────────────────────────────

class PreferenceDataset(torch.utils.data.Dataset):
    """
    Dataset for reward model training.
    Each sample returns a (chosen, rejected) pair with image.
    """

    def __init__(
        self,
        records: list[dict],
        tokenizer: AutoTokenizer,
        max_token_len: int = 256,
        image_size: int = 224,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_token_len = max_token_len
        self.transform = get_image_transform(image_size=image_size)

    def __len__(self) -> int:
        return len(self.records)

    def _encode(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_token_len,
            return_tensors="pt",
        )
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        image = Image.open(rec["image_path"]).convert("RGB")
        image_tensor = self.transform(image)

        chosen_ids, chosen_mask   = self._encode(rec["chosen"])
        rejected_ids, rejected_mask = self._encode(rec["rejected"])

        return {
            "image":          image_tensor,
            "chosen_ids":     chosen_ids,
            "chosen_mask":    chosen_mask,
            "rejected_ids":   rejected_ids,
            "rejected_mask":  rejected_mask,
        }


def load_preference_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to Stage 2 checkpoint (best.pt)")
    parser.add_argument("--data_root", type=str, default="data/")
    parser.add_argument("--output",    type=str, default="data/preference_pairs.jsonl")
    parser.add_argument("--tokenizer", type=str, default="bert-base-uncased")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from src.models.vlm import VLMModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VLMModel.load(args.checkpoint, device=str(device)).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    samples = load_dataset_index(Path(args.data_root))
    # Use all train + val for preference pair generation
    train_s, val_s, _ = split_dataset(samples, seed=args.seed)
    all_samples = train_s + val_s

    pairs = generate_preference_pairs(
        model, all_samples, tokenizer, device, batch_size=args.batch_size
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for pair in pairs:
            f.write(json.dumps(pair) + "\n")

    print(f"\n[PreferenceDataset] Saved {len(pairs)} pairs → {out_path}")
    if len(pairs) < 500:
        print(f"  WARNING: Only {len(pairs)} pairs generated. "
              "Consider lowering min_score_gap or using more diverse generation.")
