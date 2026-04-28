"""
Alignment evaluation script.

Compares Stage 2 (instruction-tuned) vs Stage 3 (PPO-aligned) models using:
  1. Reward model win-rate (main metric for Stage 3 success)
  2. BLEU-4 + CIDEr vs ground-truth references
  3. Qualitative side-by-side report comparison

Usage:
    python scripts/evaluate_alignment.py \
        --stage2_ckpt checkpoints/instruction/best.pt \
        --stage3_ckpt checkpoints/ppo/final.pt \
        --reward_ckpt  checkpoints/reward_model/best.pt \
        --data_root    data/ \
        --output       results/alignment_eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from PIL import Image
from transformers import AutoTokenizer

from src.data.iu_xray import load_dataset_index, split_dataset, get_image_transform
from src.models.vlm import VLMModel
from src.models.reward_model import RewardModel
from src.evaluation.metrics import compute_all_metrics, print_metrics


def evaluate_alignment(
    stage2_ckpt: str,
    stage3_ckpt: str,
    reward_ckpt: str,
    data_root: str = "data/",
    tokenizer_name: str = "bert-base-uncased",
    max_new_tokens: int = 128,
    max_samples: int = 200,
    batch_size: int = 4,
    output: str = "results/alignment_eval.json",
    seed: int = 42,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    transform = get_image_transform(image_size=224)

    print(f"[AlignEval] Loading models on {device}...")
    model2 = VLMModel.load(stage2_ckpt, device=str(device)).to(device)
    model3 = VLMModel.load(stage3_ckpt, device=str(device)).to(device)
    reward_model = RewardModel.load(reward_ckpt, device=str(device)).to(device)
    model2.eval(); model3.eval(); reward_model.eval()

    # Test split only
    samples = load_dataset_index(Path(data_root))
    _, _, test_samples = split_dataset(samples, seed=seed)
    test_samples = test_samples[:max_samples]
    print(f"[AlignEval] Evaluating on {len(test_samples)} test samples")

    all_gen2, all_gen3, all_refs = [], [], []
    reward2_list, reward3_list = [], []

    for i in range(0, len(test_samples), batch_size):
        batch = test_samples[i : i + batch_size]
        images = torch.stack([
            transform(Image.open(s["image_path"]).convert("RGB"))
            for s in batch
        ]).to(device)

        with torch.no_grad():
            ids2 = model2.generate(images, tokenizer.bos_token_id, tokenizer.eos_token_id, max_new_tokens=max_new_tokens)
            ids3 = model3.generate(images, tokenizer.bos_token_id, tokenizer.eos_token_id, max_new_tokens=max_new_tokens)

        texts2 = [tokenizer.decode(ids, skip_special_tokens=True) for ids in ids2]
        texts3 = [tokenizer.decode(ids, skip_special_tokens=True) for ids in ids3]
        refs   = [s["report"] for s in batch]

        # Score with reward model
        def reward_score(texts: list[str]) -> list[float]:
            enc = tokenizer(texts, padding="max_length", truncation=True,
                            max_length=256, return_tensors="pt")
            with torch.no_grad():
                r = reward_model(images, enc["input_ids"].to(device), enc["attention_mask"].to(device))
            return r.squeeze(-1).tolist()

        reward2_list.extend(reward_score(texts2))
        reward3_list.extend(reward_score(texts3))

        all_gen2.extend(texts2)
        all_gen3.extend(texts3)
        all_refs.extend(refs)

    # Win-rate: fraction of samples where stage3 reward > stage2 reward
    wins = sum(r3 > r2 for r2, r3 in zip(reward2_list, reward3_list))
    win_rate = wins / len(reward2_list)

    metrics2 = compute_all_metrics(all_gen2, all_refs)
    metrics3 = compute_all_metrics(all_gen3, all_refs)

    print("\n" + "="*60)
    print("ALIGNMENT EVALUATION RESULTS")
    print("="*60)
    print(f"Win-rate (Stage 3 > Stage 2): {win_rate:.3f}  {'✓ PASS' if win_rate > 0.55 else '✗ FAIL (target > 0.55)'}")
    print(f"Mean reward — Stage 2: {sum(reward2_list)/len(reward2_list):.4f}")
    print(f"Mean reward — Stage 3: {sum(reward3_list)/len(reward3_list):.4f}")
    print()
    print_metrics(metrics2, prefix="Stage 2 (Instruction)")
    print_metrics(metrics3, prefix="Stage 3 (PPO-Aligned)")
    print()

    # Qualitative samples
    print("── Qualitative Comparison (5 samples) ──")
    for idx in range(min(5, len(all_gen2))):
        print(f"\n[Sample {idx+1}]")
        print(f"  Reference : {all_refs[idx][:100]}...")
        print(f"  Stage 2   : {all_gen2[idx][:100]}...")
        print(f"  Stage 3   : {all_gen3[idx][:100]}...")
        print(f"  Reward 2  : {reward2_list[idx]:.4f}  |  Reward 3: {reward3_list[idx]:.4f}")

    results = {
        "win_rate": win_rate,
        "mean_reward_stage2": sum(reward2_list) / len(reward2_list),
        "mean_reward_stage3": sum(reward3_list) / len(reward3_list),
        "stage2_metrics": metrics2,
        "stage3_metrics": metrics3,
        "n_samples": len(all_gen2),
    }

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[AlignEval] Results saved → {out_path}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate alignment (Stage 2 vs Stage 3)")
    parser.add_argument("--stage2_ckpt", required=True)
    parser.add_argument("--stage3_ckpt", required=True)
    parser.add_argument("--reward_ckpt", required=True)
    parser.add_argument("--data_root",   default="data/")
    parser.add_argument("--tokenizer",   default="bert-base-uncased")
    parser.add_argument("--max_samples", type=int, default=200)
    parser.add_argument("--batch_size",  type=int, default=4)
    parser.add_argument("--output",      default="results/alignment_eval.json")
    args = parser.parse_args()

    evaluate_alignment(
        stage2_ckpt=args.stage2_ckpt,
        stage3_ckpt=args.stage3_ckpt,
        reward_ckpt=args.reward_ckpt,
        data_root=args.data_root,
        tokenizer_name=args.tokenizer,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        output=args.output,
    )


if __name__ == "__main__":
    main()
