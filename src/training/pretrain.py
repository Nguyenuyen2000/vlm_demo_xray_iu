"""
Stage 1 — Pretraining script.

Trains the Connector + Language Decoder from scratch.
CLIP encoder remains frozen throughout.

Usage:
    python -m src.training.pretrain --config configs/pretrain.yaml
    python -m src.training.pretrain --config configs/pretrain.yaml --connector qformer
    python -m src.training.pretrain --config configs/pretrain.yaml --overfit_batch
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import yaml
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from transformers import AutoTokenizer

from src.data.iu_xray import build_dataloaders, DATA_ROOT
from src.models.vlm import VLMModel, VLMConfig
from src.evaluation.metrics import compute_all_metrics, print_metrics


# ── Config loading ─────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def config_to_vlm(cfg: dict) -> VLMConfig:
    return VLMConfig(
        connector_type=cfg.get("connector_type", "mlp"),
        lm_name=cfg.get("lm_name", "gpt2"),
        qformer_num_queries=cfg.get("qformer_num_queries", 8),
        qformer_num_layers=cfg.get("qformer_num_layers", 2),
        clip_cache_dir=cfg.get("clip_cache_dir"),
        dropout=cfg.get("dropout", 0.1),
    )


# ── Tokenizer helpers ─────────────────────────────────────────────────────────

def build_tokenizer(tokenizer_name: str, max_len: int) -> AutoTokenizer:
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    tok.model_max_length = max_len
    # GPT-2 and similar models have no pad token; use EOS as pad
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def tokenize_batch(
    reports: list[str],
    tokenizer: AutoTokenizer,
    max_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Tokenize a list of report strings.

    Returns:
        input_ids     : [B, T]
        attention_mask: [B, T]
    """
    enc = tokenizer(
        reports,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


# ── Loss ─────────────────────────────────────────────────────────────────────

def compute_lm_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Teacher-forcing cross-entropy loss (next-token prediction).

    Shifts logits/labels by 1 to predict next token.
    Loss is only computed on non-padding positions.
    """
    # Shift: predict token t+1 from tokens 0..t
    shift_logits = logits[:, :-1, :].contiguous()           # [B, T-1, V]
    shift_labels = input_ids[:, 1:].contiguous()            # [B, T-1]
    shift_mask   = attention_mask[:, 1:].contiguous()       # [B, T-1]

    loss = nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    )  # [B*(T-1)]

    # Mask padding tokens
    loss = (loss * shift_mask.view(-1)).sum() / shift_mask.sum().clamp(min=1)
    return loss


# ── Validation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def validate(
    model: VLMModel,
    val_loader,
    tokenizer: AutoTokenizer,
    cfg: dict,
    device: torch.device,
    max_batches: int = 50,
) -> dict[str, float]:
    """Run validation: compute loss + BLEU/CIDEr on val set (sampled)."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_hyps, all_refs = [], []

    for batch_idx, (images, reports) in enumerate(val_loader):
        if batch_idx >= max_batches:
            break

        images = images.to(device)
        input_ids, attention_mask = tokenize_batch(
            reports, tokenizer, cfg["max_token_len"], device
        )

        with autocast(enabled=cfg.get("fp16", False)):
            logits = model(images, input_ids, attention_mask)
            loss = compute_lm_loss(logits, input_ids, attention_mask)

        total_loss += loss.item()
        n_batches += 1

        # Generate for metrics (only first 4 samples per batch to keep it fast)
        gen_ids = model.generate(
            images[:4],
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=cfg.get("max_new_tokens", 64),
            temperature=cfg.get("temperature", 1.0),
            top_k=cfg.get("top_k", 50),
        )
        gen_texts = [
            tokenizer.decode(ids, skip_special_tokens=True) for ids in gen_ids
        ]
        all_hyps.extend(gen_texts)
        all_refs.extend(reports[:4])

    val_loss = total_loss / max(n_batches, 1)

    metrics = {"val_loss": round(val_loss, 4)}
    if all_hyps:
        metrics.update(compute_all_metrics(all_hyps, all_refs))

    model.train()
    return metrics


# ── Training loop ─────────────────────────────────────────────────────────────

def train(cfg: dict, overfit_batch: bool = False) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Pretrain] Device: {device}")

    # ── Data ─────────────────────────────────────────────────────────────────
    data_root = Path(cfg.get("data_root", "data"))
    print(f"[Pretrain] Loading data from: {data_root}")
    train_loader, val_loader, test_loader = build_dataloaders(
        data_root=data_root,
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"] if not overfit_batch else 0,
        image_size=cfg.get("image_size", 224),
        seed=cfg.get("seed", 42),
    )

    if overfit_batch:
        # Use a single batch for overfit sanity test
        fixed_batch = next(iter(train_loader))
        train_loader = [fixed_batch] * 50
        val_loader = [fixed_batch]

    # ── Model ─────────────────────────────────────────────────────────────────
    vlm_cfg = config_to_vlm(cfg)
    model = VLMModel(vlm_cfg, device=str(device)).to(device)
    print(
        f"[Pretrain] Model ready — "
        f"connector={vlm_cfg.connector_type}, "
        f"trainable={model.num_trainable_parameters():,} params"
    )

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    tokenizer = build_tokenizer(cfg["tokenizer"], cfg["max_token_len"])

    # ── Optimizer + scheduler ─────────────────────────────────────────────────
    optimizer = AdamW(
        model.trainable_parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg.get("weight_decay", 0.01),
        betas=(0.9, 0.95),
    )

    total_steps = len(train_loader) * cfg["epochs"]
    warmup_steps = min(cfg.get("warmup_steps", 500), total_steps // 10)

    warmup_sched = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, [warmup_sched, cosine_sched], milestones=[warmup_steps])

    scaler = GradScaler(enabled=cfg.get("fp16", False))

    # ── Checkpoint dir ────────────────────────────────────────────────────────
    ckpt_dir = Path(cfg.get("checkpoint_dir", "checkpoints/pretrain"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_metric = float("-inf")
    best_metric_name = cfg.get("best_metric", "bleu4")
    patience = cfg.get("patience", 5)
    patience_counter = 0

    # ── Training ──────────────────────────────────────────────────────────────
    model.train()
    global_step = 0
    log_every = cfg.get("log_every", 50)
    eval_every = cfg.get("eval_every", 1)    # epochs
    save_every = cfg.get("save_every", 5)    # epochs

    for epoch in range(1, cfg["epochs"] + 1):
        epoch_loss = 0.0
        epoch_start = time.time()

        for batch_idx, (images, reports) in enumerate(train_loader):
            images = images.to(device)
            input_ids, attention_mask = tokenize_batch(
                reports, tokenizer, cfg["max_token_len"], device
            )

            optimizer.zero_grad()

            with autocast(enabled=cfg.get("fp16", False)):
                logits = model(images, input_ids, attention_mask)
                loss = compute_lm_loss(logits, input_ids, attention_mask)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                model.trainable_parameters(), cfg.get("max_grad_norm", 1.0)
            )
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_loss += loss.item()
            global_step += 1

            if global_step % log_every == 0:
                lr = scheduler.get_last_lr()[0]
                print(
                    f"[Step {global_step:6d}] loss={loss.item():.4f}  lr={lr:.2e}"
                )

            # Overfit test: check convergence
            if overfit_batch and loss.item() < 0.5:
                print(f"[Pretrain] ✓ Overfit test passed at step {global_step} — loss={loss.item():.4f}")
                return

        avg_loss = epoch_loss / len(train_loader)
        elapsed = time.time() - epoch_start
        print(f"\n[Epoch {epoch:3d}/{cfg['epochs']}] avg_loss={avg_loss:.4f}  time={elapsed:.1f}s")

        # Validate
        if epoch % eval_every == 0:
            val_metrics = validate(model, val_loader, tokenizer, cfg, device)
            print_metrics(val_metrics, prefix=f"Val epoch {epoch}")

            current = val_metrics.get(best_metric_name, -val_metrics.get("val_loss", 999))
            if current > best_metric:
                best_metric = current
                model.save(ckpt_dir / "best.pt")
                print(f"  → New best {best_metric_name}={best_metric:.4f} saved.")
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"[Pretrain] Early stopping triggered (patience={patience}).")
                    break

        # Periodic checkpoint
        if epoch % save_every == 0:
            model.save(ckpt_dir / f"epoch_{epoch:03d}.pt")

    model.save(ckpt_dir / "final.pt")
    print(f"\n[Pretrain] Training complete. Best {best_metric_name}={best_metric:.4f}")

    # ── Final test evaluation ─────────────────────────────────────────────────
    print("\n[Pretrain] Running test set evaluation...")
    test_metrics = validate(model, test_loader, tokenizer, cfg, device, max_batches=100)
    print_metrics(test_metrics, prefix="Test")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Pretrain VLM on IU X-Ray")
    parser.add_argument("--config", type=str, default="configs/pretrain.yaml")
    parser.add_argument(
        "--connector",
        type=str,
        choices=["mlp", "qformer"],
        default=None,
        help="Override connector_type from config",
    )
    parser.add_argument(
        "--overfit_batch",
        action="store_true",
        help="Overfit a single batch (sanity test — exits when loss < 0.5)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.connector:
        cfg["connector_type"] = args.connector
        print(f"[Pretrain] Overriding connector_type → {args.connector}")

    train(cfg, overfit_batch=args.overfit_batch)


if __name__ == "__main__":
    main()
