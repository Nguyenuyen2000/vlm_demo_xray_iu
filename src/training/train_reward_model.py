"""
Train the reward model on preference pairs (Stage 3, step 1).

Usage:
    python -m src.training.train_reward_model \
        --preference_jsonl data/preference_pairs.jsonl \
        --data_root data/ \
        --epochs 10
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer

from src.data.preference_dataset import PreferenceDataset, load_preference_jsonl
from src.models.reward_model import RewardModel, RewardModelConfig, ranking_loss, ranking_accuracy


def train_reward_model(
    preference_jsonl: str,
    checkpoint_dir: str = "checkpoints/reward_model",
    tokenizer_name: str = "bert-base-uncased",
    epochs: int = 10,
    batch_size: int = 8,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    fp16: bool = True,
    val_fraction: float = 0.1,
    patience: int = 3,
    seed: int = 42,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[RewardModel] Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    records   = load_preference_jsonl(Path(preference_jsonl))
    print(f"[RewardModel] Loaded {len(records)} preference pairs")

    # Train/val split
    n_val   = max(1, int(len(records) * val_fraction))
    n_train = len(records) - n_val
    gen = torch.Generator().manual_seed(seed)
    full_ds = PreferenceDataset(records, tokenizer)
    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=gen)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = RewardModel().to(device)
    print(f"[RewardModel] Parameters: {model.num_parameters():,}")

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    scaler = GradScaler(enabled=fp16)

    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc  = 0.0
    patience_ctr  = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_acc  = 0.0
        t0 = time.time()

        for batch in train_loader:
            images         = batch["image"].to(device)
            chosen_ids     = batch["chosen_ids"].to(device)
            chosen_mask    = batch["chosen_mask"].to(device)
            rejected_ids   = batch["rejected_ids"].to(device)
            rejected_mask  = batch["rejected_mask"].to(device)

            optimizer.zero_grad()
            with autocast(enabled=fp16):
                r_chosen   = model(images, chosen_ids,   chosen_mask)
                r_rejected = model(images, rejected_ids, rejected_mask)
                loss = ranking_loss(r_chosen, r_rejected)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            epoch_acc  += ranking_accuracy(r_chosen, r_rejected)

        n = len(train_loader)
        print(
            f"[Epoch {epoch:3d}/{epochs}] "
            f"loss={epoch_loss/n:.4f}  acc={epoch_acc/n:.4f}  "
            f"time={time.time()-t0:.1f}s"
        )

        # Validation
        model.eval()
        val_acc_total = 0.0
        with torch.no_grad():
            for batch in val_loader:
                images       = batch["image"].to(device)
                chosen_ids   = batch["chosen_ids"].to(device)
                chosen_mask  = batch["chosen_mask"].to(device)
                rejected_ids  = batch["rejected_ids"].to(device)
                rejected_mask = batch["rejected_mask"].to(device)

                with autocast(enabled=fp16):
                    r_c = model(images, chosen_ids,   chosen_mask)
                    r_r = model(images, rejected_ids, rejected_mask)
                val_acc_total += ranking_accuracy(r_c, r_r)

        val_acc = val_acc_total / max(len(val_loader), 1)
        print(f"  Val accuracy: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model.save(ckpt_dir / "best.pt")
            print(f"  → Saved best model (val_acc={best_val_acc:.4f})")
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print("[RewardModel] Early stopping.")
                break

    model.save(ckpt_dir / "final.pt")
    print(f"\n[RewardModel] Training complete. Best val accuracy: {best_val_acc:.4f}")
    if best_val_acc < 0.65:
        print("  WARNING: Best accuracy < 0.65 — reward model may not be reliable enough for PPO.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train reward model on preference pairs")
    parser.add_argument("--preference_jsonl", type=str, default="data/preference_pairs.jsonl")
    parser.add_argument("--data_root",        type=str, default="data/")
    parser.add_argument("--checkpoint_dir",   type=str, default="checkpoints/reward_model")
    parser.add_argument("--tokenizer",        type=str, default="bert-base-uncased")
    parser.add_argument("--epochs",           type=int, default=10)
    parser.add_argument("--batch_size",       type=int, default=8)
    parser.add_argument("--lr",               type=float, default=1e-4)
    parser.add_argument("--fp16",             action="store_true")
    parser.add_argument("--seed",             type=int, default=42)
    args = parser.parse_args()

    train_reward_model(
        preference_jsonl=args.preference_jsonl,
        checkpoint_dir=args.checkpoint_dir,
        tokenizer_name=args.tokenizer,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        fp16=args.fp16,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
