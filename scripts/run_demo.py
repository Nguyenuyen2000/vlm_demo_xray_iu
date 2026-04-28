"""
End-to-end demo script — runs all 3 VLM training stages sequentially.

Usage:
    python scripts/run_demo.py --data_root data/ --connector mlp
    python scripts/run_demo.py --data_root data/ --connector qformer --quick
    
    --quick: uses small LM config (fewer layers) and reduced epochs for a fast demo
    --connector: "mlp" (default, fast) or "qformer" (optional, slower)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Ensure project root is on the path so `src` is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


BANNER = """
╔══════════════════════════════════════════════════════════════╗
║           VLM DEMO — 3-Stage Training on IU X-Ray           ║
║                                                              ║
║  Stage 1: Pretraining    (connector + LM decoder)           ║
║  Stage 2: Instruction Tuning  (instruction-masked loss)      ║
║  Stage 3: Alignment Tuning   (RLHF / PPO with reward model)  ║
╚══════════════════════════════════════════════════════════════╝
"""


def stage_banner(n: int, title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  STAGE {n}: {title}")
    print(f"{'='*60}\n")


def run_demo(
    data_root: str = "data/",
    connector: str = "mlp",
    quick: bool = False,
) -> None:
    import torch
    print(BANNER)
    print(f"Device  : {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"Connector: {connector}")
    print(f"Quick mode: {quick}")
    print(f"Data root: {data_root}\n")

    # ── Patch configs for quick/connector overrides ───────────────────────────
    import yaml

    def load_and_patch(path: str, overrides: dict) -> dict:
        with open(path) as f:
            cfg = yaml.safe_load(f)
        cfg.update(overrides)
        if quick:
            cfg["epochs"]        = 3
            cfg["log_every"]     = 10
            cfg["save_every"]    = 1
            cfg["patience"]      = 2
            cfg["lm_name"]       = "distilgpt2"  # smaller pretrained model for quick runs
            cfg["max_token_len"] = 128
            cfg["batch_size"]    = 4
        return cfg

    # ══════════════════════════════════════════════════════════════════════════
    # STAGE 1: Pretraining
    # ══════════════════════════════════════════════════════════════════════════
    stage_banner(1, "PRETRAINING")
    from src.training.pretrain import train as pretrain_train

    pretrain_cfg = load_and_patch(
        "configs/pretrain.yaml",
        {"connector_type": connector, "data_root": data_root},
    )
    t0 = time.time()
    pretrain_train(pretrain_cfg)
    print(f"\n✓ Stage 1 complete in {time.time()-t0:.1f}s")

    # Check best checkpoint was saved
    stage1_ckpt = Path(pretrain_cfg["checkpoint_dir"]) / "best.pt"
    if not stage1_ckpt.exists():
        stage1_ckpt = Path(pretrain_cfg["checkpoint_dir"]) / "final.pt"
    assert stage1_ckpt.exists(), f"Stage 1 checkpoint not found: {stage1_ckpt}"
    print(f"  Checkpoint: {stage1_ckpt}")

    # ══════════════════════════════════════════════════════════════════════════
    # STAGE 2: Instruction Tuning
    # ══════════════════════════════════════════════════════════════════════════
    stage_banner(2, "INSTRUCTION TUNING")
    from src.training.instruction_tune import train as instruct_train
    from src.data.instruction_dataset import (
        load_dataset_index, split_dataset, build_instruction_pairs, save_jsonl
    )

    # Build instruction JSONL if not already present
    data_path = Path(data_root)
    if not (data_path / "instruction_train.jsonl").exists():
        print("[Demo] Building instruction JSONL files...")
        from src.data.iu_xray import load_dataset_index, split_dataset
        samples = load_dataset_index(data_path)
        train_s, val_s, test_s = split_dataset(samples)
        save_jsonl(build_instruction_pairs(train_s), data_path / "instruction_train.jsonl")
        save_jsonl(build_instruction_pairs(val_s),   data_path / "instruction_val.jsonl")
        save_jsonl(build_instruction_pairs(test_s),  data_path / "instruction_test.jsonl")

    instruct_cfg = load_and_patch(
        "configs/instruction_tune.yaml",
        {
            "connector_type": connector,
            "data_root": data_root,
            "pretrain_checkpoint": str(stage1_ckpt),
        },
    )
    t0 = time.time()
    instruct_train(instruct_cfg)
    print(f"\n✓ Stage 2 complete in {time.time()-t0:.1f}s")

    stage2_ckpt = Path(instruct_cfg["checkpoint_dir"]) / "best.pt"
    if not stage2_ckpt.exists():
        stage2_ckpt = Path(instruct_cfg["checkpoint_dir"]) / "final.pt"
    assert stage2_ckpt.exists(), f"Stage 2 checkpoint not found: {stage2_ckpt}"
    print(f"  Checkpoint: {stage2_ckpt}")

    # ══════════════════════════════════════════════════════════════════════════
    # STAGE 3: Build preference pairs + train reward model + PPO
    # ══════════════════════════════════════════════════════════════════════════
    stage_banner(3, "ALIGNMENT TUNING (RLHF/PPO)")

    preference_jsonl = data_path / "preference_pairs.jsonl"
    if not preference_jsonl.exists():
        print("[Demo] Generating preference pairs (this may take a few minutes)...")
        from src.data.preference_dataset import (
            generate_preference_pairs, load_dataset_index, split_dataset
        )
        from src.models.vlm import VLMModel
        from transformers import AutoTokenizer
        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        policy = VLMModel.load(str(stage2_ckpt), device=str(device)).to(device)
        tok    = AutoTokenizer.from_pretrained("bert-base-uncased")
        samples = load_dataset_index(data_path)
        train_s, val_s, _ = split_dataset(samples)

        import json
        pairs = generate_preference_pairs(policy, train_s + val_s, tok, device, batch_size=4)
        with open(preference_jsonl, "w") as f:
            for p in pairs:
                f.write(json.dumps(p) + "\n")
        print(f"  Generated {len(pairs)} preference pairs → {preference_jsonl}")

    # Train reward model
    print("\n[Demo] Training reward model...")
    from src.training.train_reward_model import train_reward_model
    train_reward_model(
        preference_jsonl=str(preference_jsonl),
        checkpoint_dir="checkpoints/reward_model",
        epochs=5 if quick else 10,
        batch_size=4 if quick else 8,
        fp16=torch.cuda.is_available(),
    )

    reward_ckpt = Path("checkpoints/reward_model/best.pt")
    if not reward_ckpt.exists():
        reward_ckpt = Path("checkpoints/reward_model/final.pt")

    # PPO alignment
    print("\n[Demo] Running PPO alignment training...")
    from src.training.ppo_train import train as ppo_train
    ppo_cfg = load_and_patch(
        "configs/ppo.yaml",
        {
            "data_root": data_root,
            "sft_checkpoint": str(stage2_ckpt),
            "reward_model_checkpoint": str(reward_ckpt),
        },
    )
    if quick:
        ppo_cfg["total_steps"] = 100
    t0 = time.time()
    ppo_train(ppo_cfg)
    print(f"\n✓ Stage 3 complete in {time.time()-t0:.1f}s")

    stage3_ckpt = Path(ppo_cfg["checkpoint_dir"]) / "final.pt"

    # ══════════════════════════════════════════════════════════════════════════
    # ALIGNMENT EVALUATION
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("  FINAL ALIGNMENT EVALUATION")
    print("="*60)
    from scripts.evaluate_alignment import evaluate_alignment
    results = evaluate_alignment(
        stage2_ckpt=str(stage2_ckpt),
        stage3_ckpt=str(stage3_ckpt),
        reward_ckpt=str(reward_ckpt),
        data_root=data_root,
        max_samples=50 if quick else 200,
        batch_size=4,
        output="results/alignment_eval.json",
    )

    print("\n" + "="*60)
    print("  DEMO COMPLETE")
    print("="*60)
    print(f"  Win-rate       : {results['win_rate']:.3f}  {'✓' if results['win_rate'] > 0.55 else '✗'}")
    print(f"  Stage 3 BLEU-4 : {results['stage3_metrics'].get('bleu4', 0):.4f}")
    print(f"  Stage 3 CIDEr  : {results['stage3_metrics'].get('cider', 0):.4f}")
    print("\nTo run inference on a new image:")
    print(f"  python scripts/infer.py --checkpoint {stage3_ckpt} --image <path/to/image.png>")


def main() -> None:
    parser = argparse.ArgumentParser(description="VLM Demo — 3-stage training pipeline")
    parser.add_argument("--data_root",  default="data/",     help="Path to IU X-Ray data directory")
    parser.add_argument("--connector",  default="mlp",       choices=["mlp", "qformer"])
    parser.add_argument("--quick",      action="store_true", help="Fast mode: small model, 3 epochs, fewer PPO steps")
    args = parser.parse_args()

    run_demo(
        data_root=args.data_root,
        connector=args.connector,
        quick=args.quick,
    )


if __name__ == "__main__":
    main()
