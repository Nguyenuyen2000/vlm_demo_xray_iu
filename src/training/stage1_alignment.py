"""
Stage 1 — Feature Alignment Training.

Freezes the Vision Encoder (CLIP) and the entire LLM (Llama-3.2-1B-Instruct).
Only the MLP Projector is updated.

Goal: teach the projector to map CLIP visual tokens into a representation
that the frozen LLM can decode into coherent text.

Usage:
    # Full training
    python -m src.training.stage1_alignment --config configs/stage1_alignment.yaml

    # Single-batch overfit check (verifies setup before full run)
    python -m src.training.stage1_alignment --config configs/stage1_alignment.yaml --overfit_batch

    # Override any YAML key from CLI
    python -m src.training.stage1_alignment --config configs/stage1_alignment.yaml --batch_size 4
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.cuda.amp import GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from transformers import AutoTokenizer

from src.data.iu_xray_dual import build_dual_dataloaders
from src.models.vlm_llama import VLMLlama, VLMLlamaConfig
from src.evaluation.metrics import compute_bleu


# ── Config helpers ────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def merge_cli(cfg: dict, args: argparse.Namespace) -> dict:
    """Override YAML keys with any explicitly passed CLI flags."""
    overridable = [
        "batch_size", "learning_rate", "epochs", "warmup_steps",
        "max_token_len", "precision", "overfit_batch",
    ]
    for key in overridable:
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    return cfg


# ── Loss ─────────────────────────────────────────────────────────────────────

def masked_ce_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    response_mask: torch.Tensor,
    pad_token_id: int,
) -> torch.Tensor:
    """
    Cross-entropy loss on response tokens only (instruction-masked).

    Shifts logits/labels by 1 for next-token prediction.
    Only positions where response_mask == 1 contribute to the loss.
    """
    # Predict token at position t+1 from position t
    shift_logits = logits[:, :-1, :].contiguous()          # [B, T-1, V]
    shift_labels = input_ids[:, 1:].contiguous()           # [B, T-1]
    shift_mask   = response_mask[:, 1:].contiguous()       # [B, T-1]  (shifted too)

    valid_token_mask = (shift_labels != pad_token_id)
    shift_mask = shift_mask.bool() & valid_token_mask

    loss = nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
        ignore_index=-100,
    )  # [B*(T-1)]

    denom = shift_mask.float().view(-1).sum().clamp(min=1.0)
    loss  = (loss * shift_mask.float().view(-1)).sum() / denom
    return loss


# ── Autocast context ──────────────────────────────────────────────────────────

def get_autocast(precision: str):
    """Return (autocast_ctx, scaler) for the requested precision."""
    if precision == "bf16":
        from torch.amp import autocast
        ctx = autocast(device_type="cuda", dtype=torch.bfloat16)
        return ctx, None          # bf16 doesn't use GradScaler
    elif precision == "fp16":
        from torch.amp import autocast
        ctx = autocast(device_type="cuda", dtype=torch.float16)
        return ctx, GradScaler()
    else:
        import contextlib
        return contextlib.nullcontext(), None


# ── Validation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def validate(
    model: VLMLlama,
    val_loader,
    device: torch.device,
    cfg: dict,
    autocast_ctx,
    pad_token_id: int,
    max_batches: int = 40,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    n_batches  = 0

    for batch in val_loader:
        if n_batches >= max_batches:
            break

        image1         = batch["image1"].to(device)
        image2         = batch["image2"].to(device)
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        response_mask  = batch["response_mask"].to(device)
        num_images     = batch["num_images"].to(device)

        with autocast_ctx:
            logits = model(image1, image2, input_ids, attention_mask, num_images)
            loss   = masked_ce_loss(logits, input_ids, response_mask, pad_token_id)

        total_loss += loss.item()
        n_batches  += 1

    model.train()
    return {"val_loss": total_loss / max(n_batches, 1)}


# ── Training loop ─────────────────────────────────────────────────────────────

def train(cfg: dict) -> None:
    # ── Device & precision ────────────────────────────────────────────────────
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = cfg.get("precision", "bf16")
    if device.type == "cpu":
        precision = "fp32"
    autocast_ctx, scaler = get_autocast(precision)
    print(f"[Stage 1] device={device}  precision={precision}")

    tokenizer = AutoTokenizer.from_pretrained(cfg["lm_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = tokenizer.pad_token_id

    # ── Data ──────────────────────────────────────────────────────────────────
    jsonl_dir = Path(cfg.get("jsonl_dir", cfg["data_root"]))
    train_loader, val_loader, _ = build_dual_dataloaders(
        jsonl_dir=jsonl_dir,
        tokenizer_name=cfg["lm_name"],
        max_token_len=cfg.get("max_token_len", 256),
        batch_size=cfg["batch_size"],
        num_workers=cfg.get("num_workers", 4),
        image_size=cfg.get("image_size", 224),
    )
    print(f"[Stage 1] train batches: {len(train_loader)}  val batches: {len(val_loader)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    vlm_cfg = VLMLlamaConfig(
        lm_name=cfg["lm_name"],
        num_images=cfg.get("num_images", 2),
        num_visual_tokens=cfg.get("num_visual_tokens", 16),
        dropout=cfg.get("dropout", 0.0),
    )
    model = VLMLlama(vlm_cfg, device=str(device))

    # Stage 1 freezing
    model.freeze_vision_encoder()
    model.freeze_llm()
    model.unfreeze_connector()

    # Move connector to training device (LLM placed by device_map="auto")
    model.connector = model.connector.to(device)

    # Optional gradient checkpointing on the LLM
    if cfg.get("gradient_checkpointing", False):
        model.llm.gradient_checkpointing_enable()
        print("[Stage 1] Gradient checkpointing enabled")

    model.print_parameter_summary()

    # ── Optimiser ─────────────────────────────────────────────────────────────
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(
        trainable_params,
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
    )

    total_steps  = len(train_loader) * cfg["epochs"]
    warmup_steps = min(cfg.get("warmup_steps", 100), total_steps // 2)

    warmup_sched = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=max(total_steps - warmup_steps, 1))
    scheduler    = SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched],
                                milestones=[warmup_steps])

    # ── Checkpoint dir ────────────────────────────────────────────────────────
    ckpt_dir = Path(cfg.get("checkpoint_dir", "checkpoints/stage1"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── Overfit-batch test ────────────────────────────────────────────────────
    if cfg.get("overfit_batch", False):
        _overfit_test(model, train_loader, optimizer, scaler, autocast_ctx,
                      device, cfg, pad_token_id)
        return

    # ── Full training ─────────────────────────────────────────────────────────
    best_val_loss  = float("inf")
    global_step    = 0
    log_every      = cfg.get("log_every", 20)
    max_grad_norm  = float(cfg.get("max_grad_norm", 1.0))
    accum_steps    = int(cfg.get("gradient_accumulation_steps", 1))

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        epoch_loss  = 0.0
        epoch_start = time.time()
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, 1):
            image1         = batch["image1"].to(device)
            image2         = batch["image2"].to(device)
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            response_mask  = batch["response_mask"].to(device)
            num_images     = batch["num_images"].to(device)

            with autocast_ctx:
                logits = model(image1, image2, input_ids, attention_mask, num_images)
                loss   = masked_ce_loss(logits, input_ids, response_mask, pad_token_id=pad_token_id)
                loss   = loss / accum_steps  # scale for accumulation

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if step % accum_steps == 0 or step == len(train_loader):
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                    optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

            epoch_loss += loss.item() * accum_steps  # un-scale for logging

            if global_step % log_every == 0 and step % accum_steps == 0:
                lr = optimizer.param_groups[0]["lr"]
                print(
                    f"  [epoch {epoch}  step {global_step:>6}]  "
                    f"loss={loss.item()*accum_steps:.4f}  lr={lr:.2e}"
                )

        # ── End-of-epoch validation ───────────────────────────────────────────
        avg_train_loss = epoch_loss / max(step, 1)
        val_metrics    = validate(model, val_loader, device, cfg, autocast_ctx, pad_token_id)
        val_loss       = val_metrics["val_loss"]
        elapsed        = time.time() - epoch_start

        print(
            f"\n[Stage 1] Epoch {epoch}/{cfg['epochs']}  "
            f"train_loss={avg_train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"({elapsed:.0f}s)"
        )

        # Save best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path     = ckpt_dir / "stage1_best.pt"
            model.save_checkpoint(best_path)
            print(f"  → New best val_loss={val_loss:.4f}  saved to {best_path}")

        # Save latest
        latest_path = ckpt_dir / f"stage1_epoch{epoch:02d}.pt"
        model.save_checkpoint(latest_path)

    print(f"\n[Stage 1] Training complete. Best val_loss={best_val_loss:.4f}")
    print(f"[Stage 1] Best checkpoint: {ckpt_dir / 'stage1_best.pt'}")


# ── Overfit-batch test ────────────────────────────────────────────────────────

def _overfit_test(
    model: VLMLlama,
    train_loader,
    optimizer: AdamW,
    scaler,
    autocast_ctx,
    device: torch.device,
    cfg: dict,
    pad_token_id: int,
) -> None:
    """
    Run a single-batch overfit test to verify the training setup.

    Repeatedly optimises on one batch; loss should fall below
    cfg['overfit_target_loss'] within cfg['overfit_steps'] steps.
    """
    n_steps     = cfg.get("overfit_steps", 30)
    target_loss = cfg.get("overfit_target_loss", 1.0)
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    print(f"\n[Stage 1] Overfit-batch test: {n_steps} steps, target loss < {target_loss}")

    # Take one fixed batch
    batch = next(iter(train_loader))
    image1         = batch["image1"].to(device)
    image2         = batch["image2"].to(device)
    input_ids      = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    response_mask  = batch["response_mask"].to(device)
    num_images     = batch["num_images"].to(device)

    model.train()
    for step in range(1, n_steps + 1):
        optimizer.zero_grad()

        with autocast_ctx:
            logits = model(image1, image2, input_ids, attention_mask, num_images)
            loss   = masked_ce_loss(logits, input_ids, response_mask, pad_token_id)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            optimizer.step()

        print(f"  step {step:>3}  loss={loss.item():.4f}")

    final_loss = loss.item()
    status = "✓ PASSED" if final_loss < target_loss else "✗ FAILED"
    print(f"\n[Stage 1] Overfit test {status}: final loss={final_loss:.4f}  (target < {target_loss})")
    if final_loss >= target_loss:
        raise RuntimeError(
            f"Overfit test FAILED: loss {final_loss:.4f} did not reach target {target_loss}. "
            "Check model, data loading, and projector connectivity."
        )


# ── CLI entry point ───────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Feature Alignment training.")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to stage1_alignment.yaml")
    parser.add_argument("--overfit_batch", action="store_true",
                        help="Run single-batch overfit test instead of full training")
    parser.add_argument("--batch_size",    type=int,   default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--epochs",        type=int,   default=None)
    parser.add_argument("--warmup_steps",  type=int,   default=None)
    parser.add_argument("--max_token_len", type=int,   default=None)
    parser.add_argument("--precision",     type=str,   default=None,
                        choices=["bf16", "fp16", "fp32"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = merge_cli(cfg, args)

    if args.overfit_batch:
        cfg["overfit_batch"] = True

    print("=" * 60)
    print("  Stage 1 — Feature Alignment")
    print("=" * 60)
    for k, v in cfg.items():
        print(f"  {k:<30}: {v}")
    print("=" * 60)

    train(cfg)


if __name__ == "__main__":
    main()
