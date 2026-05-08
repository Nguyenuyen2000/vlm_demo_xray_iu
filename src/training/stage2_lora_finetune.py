"""
Stage 2 — Instruction Fine-tuning with LoRA.

Training setup:
  - Vision Encoder (CLIP): frozen
  - LLM base weights (Llama-3.2-1B-Instruct): frozen
  - LoRA adapters on ALL 7 linear layer types: trainable
  - MLP Projector (connector): trainable

Loads the projector weights saved by Stage 1 before applying LoRA.
Best checkpoint is saved by BLEU-4 on the validation set.

Usage:
    # Full training (loads Stage 1 projector, then trains LoRA)
    python -m src.training.stage2_lora_finetune --config configs/stage2_lora.yaml

    # Single-batch overfit check
    python -m src.training.stage2_lora_finetune --config configs/stage2_lora.yaml --overfit_batch

    # Override any YAML key from CLI
    python -m src.training.stage2_lora_finetune --config configs/stage2_lora.yaml --batch_size 2
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from transformers import AutoTokenizer

from src.data.iu_xray_dual import build_dual_dataloaders
from src.models.vlm_llama import VLMLlama, VLMLlamaConfig
from src.evaluation.metrics import compute_all_metrics, print_metrics


# ── Config helpers ────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def merge_cli(cfg: dict, args: argparse.Namespace) -> dict:
    overridable = [
        "batch_size", "learning_rate", "epochs", "warmup_steps",
        "max_token_len", "precision", "overfit_batch", "stage1_checkpoint",
    ]
    for key in overridable:
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    return cfg


# ── Loss (identical to Stage 1 — response-token masking) ─────────────────────

def masked_ce_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    response_mask: torch.Tensor,
    pad_token_id: int,
) -> torch.Tensor:
    """Cross-entropy on response tokens only (shifted for next-token prediction)."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    shift_mask   = response_mask[:, 1:].contiguous()

    valid_token_mask = (shift_labels != pad_token_id)
    shift_mask = shift_mask & valid_token_mask

    loss = nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
        ignore_index=-100,
    )
    denom = shift_mask.float().view(-1).sum().clamp(min=1.0)
    return (loss * shift_mask.float().view(-1)).sum() / denom


# ── Autocast context ──────────────────────────────────────────────────────────

def get_autocast(precision: str):
    if precision == "bf16":
        from torch.amp import autocast
        return autocast(device_type="cuda", dtype=torch.bfloat16), None
    elif precision == "fp16":
        from torch.amp import autocast
        from torch.cuda.amp import GradScaler
        return autocast(device_type="cuda", dtype=torch.float16), GradScaler()
    else:
        import contextlib
        return contextlib.nullcontext(), None


# ── Generation helper ─────────────────────────────────────────────────────────

@torch.no_grad()
def generate_batch(
    model: VLMLlama,
    batch: dict,
    tokenizer: AutoTokenizer,
    device: torch.device,
    cfg: dict,
) -> tuple[list[str], list[str]]:
    """
    Generate reports for a batch and return (hypotheses, references).
    References are decoded from input_ids using the response_mask.
    """
    model.eval()

    image1     = batch["image1"].to(device)
    image2     = batch["image2"].to(device)
    input_ids  = batch["input_ids"].to(device)
    attn_mask  = batch["attention_mask"].to(device)
    resp_mask  = batch["response_mask"]          # [B, T]  on CPU is fine

    # Decode reference: take only response-masked tokens
    hypotheses, references = [], []
    B = image1.shape[0]

    # Generate visual tokens for each image in the batch
    with torch.no_grad():
        feat1 = model.clip_encoder.encode_patches(image1.to(model.clip_encoder.device))  # [B, 49, 512]
        feat2 = model.clip_encoder.encode_patches(image2.to(model.clip_encoder.device))  # [B, 49, 512]
    
    stacked = torch.cat([feat1, feat2], dim=1).to(device)  # [B, 98, 512]
    visual_tokens = model.connector(stacked)

    eos_token_id = tokenizer.eos_token_id
    if "<|eot_id|>" in tokenizer.vocab:
        eos_token_id = tokenizer.vocab["<|eot_id|>"]

    for b in range(B):
        # Decode reference
        ref_ids = input_ids[b][resp_mask[b] == 1].tolist()
        references.append(tokenizer.decode(ref_ids, skip_special_tokens=True))

        # Separate instruction vs response tokens using response_mask
        mask_list = resp_mask[b].tolist()
        try:
            start_resp_idx = mask_list.index(1)
        except ValueError:
            start_resp_idx = len(mask_list)

        instr_ids = input_ids[b][:start_resp_idx]
        instr_attn = attn_mask[b][:start_resp_idx]

        valid_instr_idx = instr_attn.nonzero(as_tuple=True)[0]
        if len(valid_instr_idx) > 0:
            first_valid = valid_instr_idx[0]
            instr_ids = instr_ids[first_valid:]
            instr_attn = instr_attn[first_valid:]
        
        instr_ids = instr_ids.unsqueeze(0)    # [1, seq_len]
        instr_attn = instr_attn.unsqueeze(0)

        # Concate image and instruction token
        v_toks = visual_tokens[b:b+1] # Get visual token of current sample
        inputs_embeds, extended_mask = model._inject_visual_tokens(
            input_ids=instr_ids,
            attention_mask=instr_attn,
            visual_tokens=v_toks,
            num_images=None
        )

        # Generate response
        output_ids = model.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=extended_mask,
            max_new_tokens=cfg.get("gen_max_new_tokens", 128),
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_token_id,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
        )

        # When inputs_embeds is used, generate() returns only the new token IDs.
        hypotheses.append(tokenizer.decode(output_ids[0], skip_special_tokens=True))
    
    model.train()
    return hypotheses, references


# ── Validation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def validate(
    model: VLMLlama,
    val_loader,
    tokenizer: AutoTokenizer,
    device: torch.device,
    cfg: dict,
    autocast_ctx,
) -> dict[str, float]:
    model.eval()
    total_loss   = 0.0
    n_loss_batches = 0
    all_hyps, all_refs = [], []
    gen_batches  = cfg.get("val_gen_batches", 20)

    for b_idx, batch in enumerate(val_loader):
        image1         = batch["image1"].to(device)
        image2         = batch["image2"].to(device)
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        response_mask  = batch["response_mask"].to(device)
        num_images     = batch["num_images"].to(device)

        # Loss pass
        with autocast_ctx:
            logits = model(image1, image2, input_ids, attention_mask, num_images)
            loss   = masked_ce_loss(logits, input_ids, response_mask, tokenizer.pad_token_id)
        total_loss     += loss.item()
        n_loss_batches += 1

        # Generation pass (subset of batches to keep validation fast)
        if b_idx < gen_batches:
            hyps, refs = generate_batch(model, batch, tokenizer, device, cfg)
            all_hyps.extend(hyps)
            all_refs.extend(refs)
    
    print("all_hyps: ", all_hyps)
    print("all_refs: ", all_refs)

    metrics = {"val_loss": total_loss / max(n_loss_batches, 1)}
    if all_hyps:
        gen_metrics = compute_all_metrics(all_hyps, all_refs)
        metrics.update(gen_metrics)

    model.train()
    return metrics


# ── Training loop ─────────────────────────────────────────────────────────────

def train(cfg: dict) -> None:
    # ── Device & precision ────────────────────────────────────────────────────
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = cfg.get("precision", "bf16")
    if device.type == "cpu":
        precision = "fp32"
    autocast_ctx, scaler = get_autocast(precision)
    print(f"[Stage 2] device={device}  precision={precision}")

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
    tokenizer = AutoTokenizer.from_pretrained(cfg["lm_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[Stage 2] train batches: {len(train_loader)}  val batches: {len(val_loader)}")

    # ── Build model ───────────────────────────────────────────────────────────
    lora_target = cfg.get(
        "lora_target_modules",
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    vlm_cfg = VLMLlamaConfig(
        lm_name=cfg["lm_name"],
        num_images=cfg.get("num_images", 2),
        num_visual_tokens=cfg.get("num_visual_tokens", 16),
        dropout=cfg.get("dropout", 0.0),
        lora_rank=cfg.get("lora_rank", 16),
        lora_alpha=cfg.get("lora_alpha", 32),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        lora_target_modules=lora_target,
    )
    model = VLMLlama(vlm_cfg, device=str(device))

    # 1. Freeze vision encoder (always)
    model.freeze_vision_encoder()

    # 2. Freeze base LLM weights
    model.freeze_llm()

    # 3. Load Stage 1 projector weights
    stage1_ckpt = cfg.get("stage1_checkpoint")
    if stage1_ckpt and Path(stage1_ckpt).exists():
        model.load_connector(stage1_ckpt)
    else:
        print(
            f"[Stage 2] WARNING: Stage 1 checkpoint not found at {stage1_ckpt!r}. "
            "Training from randomly-initialised projector."
        )

    # 4. Apply LoRA (unfreezes only adapter weights)
    model.apply_lora(
        rank=vlm_cfg.lora_rank,
        alpha=vlm_cfg.lora_alpha,
        dropout=vlm_cfg.lora_dropout,
        target_modules=lora_target,
    )

    # 5. Ensure projector stays trainable after LoRA wrapping
    model.unfreeze_connector()

    # 6. Move connector to training device
    model.connector = model.connector.to(device)

    if cfg.get("gradient_checkpointing", False):
        model.llm.gradient_checkpointing_enable()
        print("[Stage 2] Gradient checkpointing enabled")

    print("\n[Stage 2] Parameter summary:")
    model.print_parameter_summary()

    # ── Optimiser ─────────────────────────────────────────────────────────────
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    # Separate groups: slightly higher LR for projector vs LoRA adapters
    connector_ids = set(id(p) for p in model.connector.parameters())
    param_groups  = [
        {"params": [p for p in trainable_params if id(p) in connector_ids],
         "lr": float(cfg["learning_rate"]),
         "name": "connector"},
        {"params": [p for p in trainable_params if id(p) not in connector_ids],
         "lr": float(cfg["learning_rate"]) * 0.5,
         "name": "lora_adapters"},
    ]
    # Drop empty groups
    param_groups = [g for g in param_groups if g["params"]]

    optimizer = AdamW(
        param_groups,
        weight_decay=float(cfg.get("weight_decay", 0.01)),
    )

    total_steps  = len(train_loader) * cfg["epochs"]
    warmup_steps = min(cfg.get("warmup_steps", 200), total_steps // 2)

    warmup_sched = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=max(total_steps - warmup_steps, 1))
    scheduler    = SequentialLR(optimizer, [warmup_sched, cosine_sched], milestones=[warmup_steps])

    # ── Checkpoint dir ────────────────────────────────────────────────────────
    ckpt_dir = Path(cfg.get("checkpoint_dir", "checkpoints/stage2"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── Overfit-batch test ────────────────────────────────────────────────────
    if cfg.get("overfit_batch", False):
        _overfit_test(model, train_loader, optimizer, scaler, autocast_ctx,
                      trainable_params, device, cfg)
        return

    # ── Full training ─────────────────────────────────────────────────────────
    best_bleu4    = -1.0
    global_step   = 0
    log_every     = cfg.get("log_every", 20)
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    accum_steps   = int(cfg.get("gradient_accumulation_steps", 1))

    # Debug: show a training sample
    batch = next(iter(train_loader))
    sample_ids = batch["input_ids"][0].tolist()
    sample_mask = batch["response_mask"][0].tolist()
    print("\n" + "=" * 60)
    trained_tokens = [t for t, m in zip(sample_ids, sample_mask) if m == 1]
    print(tokenizer.decode(trained_tokens))
    print("="*50 + "\n")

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
                loss   = masked_ce_loss(logits, input_ids, response_mask, pad_token_id=tokenizer.pad_token_id)
                loss   = loss / accum_steps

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

            epoch_loss += loss.item() * accum_steps

            if global_step % log_every == 0 and step % accum_steps == 0:
                lrs = {g["name"]: g["lr"] for g in optimizer.param_groups if "name" in g}
                print(
                    f"  [epoch {epoch}  step {global_step:>6}]  "
                    f"loss={loss.item()*accum_steps:.4f}  "
                    + "  ".join(f"lr_{k}={v:.2e}" for k, v in lrs.items())
                )

        # ── End-of-epoch validation ───────────────────────────────────────────
        avg_train_loss = epoch_loss / max(step, 1)
        val_metrics    = validate(model, val_loader, tokenizer, device, cfg, autocast_ctx)
        elapsed        = time.time() - epoch_start

        print(f"\n[Stage 2] Epoch {epoch}/{cfg['epochs']}  "
              f"train_loss={avg_train_loss:.4f}  ({elapsed:.0f}s)")
        print_metrics(val_metrics, prefix=f"val epoch {epoch}")

        # Save best by BLEU-4
        val_bleu4 = val_metrics.get("bleu4", 0.0)
        if val_bleu4 > best_bleu4:
            best_bleu4 = val_bleu4
            # Save connector + LoRA adapters
            _save_stage2_checkpoint(model, ckpt_dir / "stage2_best", cfg)
            print(f"  → New best BLEU-4={val_bleu4:.4f}  saved to {ckpt_dir / 'stage2_best'}")

        # Save latest epoch
        _save_stage2_checkpoint(model, ckpt_dir / f"stage2_epoch{epoch:02d}", cfg)

    print(f"\n[Stage 2] Training complete. Best BLEU-4={best_bleu4:.4f}")
    print(f"[Stage 2] Best checkpoint: {ckpt_dir / 'stage2_best'}")


# ── Checkpoint save ───────────────────────────────────────────────────────────

def _save_stage2_checkpoint(model: VLMLlama, path: Path, cfg: dict) -> None:
    """Save both projector weights and LoRA adapters."""
    path.mkdir(parents=True, exist_ok=True)
    # Connector weights
    model.save_checkpoint(path / "connector.pt")
    # LoRA adapters (PEFT format)
    if model._lora_applied:
        model.save_lora(path / "lora_adapters")
    # Save config snapshot for reproducibility
    import json
    with open(path / "train_config.json", "w") as f:
        json.dump(cfg, f, indent=2, default=str)


# ── Overfit-batch test ────────────────────────────────────────────────────────

def _overfit_test(
    model: VLMLlama,
    train_loader,
    optimizer: AdamW,
    scaler,
    autocast_ctx,
    trainable_params: list,
    device: torch.device,
    cfg: dict,
) -> None:
    n_steps       = cfg.get("overfit_steps", 30)
    target_loss   = cfg.get("overfit_target_loss", 1.0)
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    tokenizer = AutoTokenizer.from_pretrained(cfg["lm_name"])

    print(f"\n[Stage 2] Overfit-batch test: {n_steps} steps, target loss < {target_loss}")

    batch          = next(iter(train_loader))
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
            loss   = masked_ce_loss(logits, input_ids, response_mask, pad_token_id=tokenizer.pad_token_id)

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
    print(f"\n[Stage 2] Overfit test {status}: final loss={final_loss:.4f}  (target < {target_loss})")
    if final_loss >= target_loss:
        raise RuntimeError(
            f"Overfit test FAILED: loss {final_loss:.4f} ≥ target {target_loss}."
        )


# ── CLI entry point ───────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 LoRA instruction fine-tuning.")
    parser.add_argument("--config",           type=str,   required=True)
    parser.add_argument("--overfit_batch",    action="store_true")
    parser.add_argument("--batch_size",       type=int,   default=None)
    parser.add_argument("--learning_rate",    type=float, default=None)
    parser.add_argument("--epochs",           type=int,   default=None)
    parser.add_argument("--warmup_steps",     type=int,   default=None)
    parser.add_argument("--max_token_len",    type=int,   default=None)
    parser.add_argument("--precision",        type=str,   default=None,
                        choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--stage1_checkpoint", type=str,  default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = merge_cli(cfg, args)

    if args.overfit_batch:
        cfg["overfit_batch"] = True

    print("=" * 60)
    print("  Stage 2 — LoRA Instruction Fine-tuning")
    print("=" * 60)
    for k, v in cfg.items():
        print(f"  {k:<30}: {v}")
    print("=" * 60)

    train(cfg)


if __name__ == "__main__":
    main()
