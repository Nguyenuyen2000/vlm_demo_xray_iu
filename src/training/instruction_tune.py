"""
Stage 2 — Instruction Tuning script.

Loads a Stage 1 checkpoint and fine-tunes the full model (or LoRA adapters)
on instruction-formatted IU X-Ray data.

Loss is computed only on response tokens (instruction tokens are masked out).

Usage:
    python -m src.training.instruction_tune --config configs/instruction_tune.yaml
    python -m src.training.instruction_tune --config configs/instruction_tune.yaml --use_lora
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from transformers import AutoTokenizer

from src.data.instruction_dataset import build_instruction_dataloaders, InstructionDataset
from src.models.vlm import VLMModel
from src.evaluation.metrics import compute_all_metrics, print_metrics


# ── Config ─────────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── Response-masked loss ───────────────────────────────────────────────────────

def compute_instruction_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Cross-entropy loss computed only on response tokens.

    Args:
        logits       : [B, T, V]
        input_ids    : [B, T]
        response_mask: [B, T] — 1 = response token, 0 = instruction/padding

    Returns:
        scalar loss
    """
    shift_logits = logits[:, :-1, :].contiguous()         # [B, T-1, V]
    shift_labels = input_ids[:, 1:].contiguous()          # [B, T-1]
    shift_mask   = response_mask[:, 1:].contiguous()      # [B, T-1]

    loss = nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    )  # [B*(T-1)]

    masked = (loss * shift_mask.view(-1).float()).sum()
    denom  = shift_mask.sum().clamp(min=1).float()
    return masked / denom


# ── Optional LoRA ─────────────────────────────────────────────────────────────

def apply_lora(model: VLMModel, rank: int, alpha: int, dropout: float) -> VLMModel:
    """Apply LoRA adapters to GPT-2 attention and MLP layers in the language decoder."""
    try:
        from peft import get_peft_model, LoraConfig, TaskType
    except ImportError:
        raise ImportError("peft not installed. Run: pip install peft")

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=["c_attn", "c_proj", "c_fc"],  # GPT-2 Conv1D layer names
        bias="none",
    )
    model.decoder.model = get_peft_model(model.decoder.model, lora_config)
    model.decoder.model.print_trainable_parameters()
    return model


# ── Validation ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def validate(
    model: VLMModel,
    val_loader,
    tokenizer: AutoTokenizer,
    cfg: dict,
    device: torch.device,
    max_batches: int = 50,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_hyps, all_refs = [], []

    for batch_idx, batch in enumerate(val_loader):
        if batch_idx >= max_batches:
            break

        images        = batch["image"].to(device)
        input_ids     = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        response_mask = batch["response_mask"].to(device)

        with autocast(enabled=cfg.get("fp16", False)):
            logits = model(images, input_ids, attention_mask)
            loss   = compute_instruction_loss(logits, input_ids, response_mask)

        total_loss += loss.item()
        n_batches  += 1

        # Generate for metrics
        gen_ids = model.generate(
            images[:4],
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=cfg.get("max_new_tokens", 64),
            temperature=cfg.get("temperature", 1.0),
            top_k=cfg.get("top_k", 50),
        )
        gen_texts = [tokenizer.decode(ids, skip_special_tokens=True) for ids in gen_ids]
        # Reference: decode the response portion from input_ids
        ref_texts = [tokenizer.decode(input_ids[i].tolist(), skip_special_tokens=True) for i in range(min(4, len(input_ids)))]
        all_hyps.extend(gen_texts)
        all_refs.extend(ref_texts)

    val_loss = total_loss / max(n_batches, 1)
    metrics  = {"val_loss": round(val_loss, 4)}
    if all_hyps:
        metrics.update(compute_all_metrics(all_hyps, all_refs))

    model.train()
    return metrics


# ── Training loop ──────────────────────────────────────────────────────────────

def train(cfg: dict) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[InstructTune] Device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────────
    data_root = Path(cfg.get("data_root", "data"))
    jsonl_dir = data_root  # JSONL files expected alongside raw data

    train_loader, val_loader, test_loader = build_instruction_dataloaders(
        data_root=data_root,
        tokenizer_name=cfg["tokenizer"],
        max_token_len=cfg["max_token_len"],
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
        image_size=cfg.get("image_size", 224),
        seed=cfg.get("seed", 42),
        jsonl_dir=jsonl_dir,
    )

    # ── Model (load from Stage 1 checkpoint) ──────────────────────────────────
    ckpt_path = cfg["pretrain_checkpoint"]
    print(f"[InstructTune] Loading Stage 1 checkpoint: {ckpt_path}")
    model = VLMModel.load(ckpt_path, device=str(device))
    model = model.to(device)

    if cfg.get("use_lora", False):
        print("[InstructTune] Applying LoRA adapters...")
        model = apply_lora(
            model,
            rank=cfg.get("lora_rank", 16),
            alpha=cfg.get("lora_alpha", 32),
            dropout=cfg.get("lora_dropout", 0.05),
        )

    print(f"[InstructTune] Trainable params: {model.num_trainable_parameters():,}")

    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Optimizer + scheduler ─────────────────────────────────────────────────
    optimizer = AdamW(
        model.trainable_parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg.get("weight_decay", 0.01),
    )

    total_steps  = len(train_loader) * cfg["epochs"]
    warmup_steps = min(cfg.get("warmup_steps", 200), total_steps // 10)

    warmup_sched  = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
    cosine_sched  = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-6)
    scheduler     = SequentialLR(optimizer, [warmup_sched, cosine_sched], milestones=[warmup_steps])

    scaler = GradScaler(enabled=cfg.get("fp16", False))

    # ── Checkpoint dir ─────────────────────────────────────────────────────────
    ckpt_dir = Path(cfg.get("checkpoint_dir", "checkpoints/instruction"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_metric      = float("-inf")
    best_metric_name = cfg.get("best_metric", "bleu4")
    patience         = cfg.get("patience", 5)
    patience_counter = 0

    # ── Training ───────────────────────────────────────────────────────────────
    model.train()
    global_step = 0
    log_every   = cfg.get("log_every", 50)
    eval_every  = cfg.get("eval_every", 1)
    save_every  = cfg.get("save_every", 5)

    for epoch in range(1, cfg["epochs"] + 1):
        epoch_loss = 0.0
        epoch_start = time.time()

        for batch_idx, batch in enumerate(train_loader):
            images         = batch["image"].to(device)
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            response_mask  = batch["response_mask"].to(device)

            optimizer.zero_grad()

            with autocast(enabled=cfg.get("fp16", False)):
                logits = model(images, input_ids, attention_mask)
                loss   = compute_instruction_loss(logits, input_ids, response_mask)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                model.trainable_parameters(), cfg.get("max_grad_norm", 1.0)
            )
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_loss  += loss.item()
            global_step += 1

            if global_step % log_every == 0:
                lr = scheduler.get_last_lr()[0]
                print(f"[Step {global_step:6d}] loss={loss.item():.4f}  lr={lr:.2e}")

        avg_loss = epoch_loss / len(train_loader)
        elapsed  = time.time() - epoch_start
        print(f"\n[Epoch {epoch:3d}/{cfg['epochs']}] avg_loss={avg_loss:.4f}  time={elapsed:.1f}s")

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
                    print("[InstructTune] Early stopping triggered.")
                    break

        if epoch % save_every == 0:
            model.save(ckpt_dir / f"epoch_{epoch:03d}.pt")

    model.save(ckpt_dir / "final.pt")
    print(f"\n[InstructTune] Training complete. Best {best_metric_name}={best_metric:.4f}")

    # Final test set eval
    print("\n[InstructTune] Test set evaluation...")
    test_metrics = validate(model, test_loader, tokenizer, cfg, device, max_batches=100)
    print_metrics(test_metrics, prefix="Test")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Instruction Tuning")
    parser.add_argument("--config", type=str, default="configs/instruction_tune.yaml")
    parser.add_argument("--use_lora", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.use_lora:
        cfg["use_lora"] = True

    train(cfg)


if __name__ == "__main__":
    main()
