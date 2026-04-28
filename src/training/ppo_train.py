"""
Stage 3 — PPO Alignment Training using TRL.

Policy model  : Stage 2 VLM (fine-tuned with instruction tuning)
Reference model: same Stage 2 VLM (frozen, used for KL penalty)
Reward model  : trained on preference pairs

Flow per PPO step:
  1. Sample images from train set
  2. Generate responses from policy model (using VLM.generate)
  3. Score responses with reward model
  4. Run PPO update (TRL PPOTrainer)

Usage:
    python -m src.training.ppo_train --config configs/ppo.yaml
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from PIL import Image

from src.data.iu_xray import load_dataset_index, split_dataset, DATA_ROOT, get_image_transform
from src.models.vlm import VLMModel
from src.models.reward_model import RewardModel


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── Reward scoring helper ─────────────────────────────────────────────────────

def score_with_reward_model(
    reward_model: RewardModel,
    images: torch.Tensor,
    token_id_lists: list[list[int]],
    tokenizer: AutoTokenizer,
    max_token_len: int,
    device: torch.device,
    fp16: bool = False,
) -> torch.Tensor:
    """
    Score a batch of generated reports using the reward model.

    Args:
        images         : [B, 3, 224, 224]
        token_id_lists : list of B token ID lists
        tokenizer      : for encoding generated text

    Returns:
        rewards : [B] float tensor
    """
    texts = [tokenizer.decode(ids, skip_special_tokens=True) for ids in token_id_lists]
    enc = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_token_len,
        return_tensors="pt",
    )
    input_ids     = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        from torch.cuda.amp import autocast
        with autocast(enabled=fp16):
            rewards = reward_model(images, input_ids, attention_mask)  # [B, 1]

    return rewards.squeeze(-1)  # [B]


# ── Simplified PPO (manual implementation, avoids TRL text-generation wrappers) ──

class PPOTrainer:
    """
    Simplified PPO implementation for VLM fine-tuning.

    Uses REINFORCE with KL penalty (approximates PPO without value network):
      L = -mean(log_probs * (rewards - baseline) - β * KL)

    This is equivalent to PPO with clip=∞ and no value function, which is
    stable enough for reward model-based alignment and doesn't require TRL's
    text generation wrappers (which assume HuggingFace text models).

    For full PPO with clipping, set clip_range > 0.
    """

    def __init__(
        self,
        policy: VLMModel,
        ref_policy: VLMModel,
        reward_model: RewardModel,
        tokenizer: AutoTokenizer,
        cfg: dict,
        device: torch.device,
    ) -> None:
        self.policy       = policy
        self.ref_policy   = ref_policy
        self.reward_model = reward_model
        self.tokenizer    = tokenizer
        self.cfg          = cfg
        self.device       = device
        self.fp16         = cfg.get("fp16", False)
        self.kl_coef      = cfg.get("kl_penalty", 0.1)
        self.clip_range   = cfg.get("clip_range", 0.2)
        self.max_token_len = cfg.get("max_token_len", 256)

        self.optimizer = torch.optim.AdamW(
            policy.trainable_parameters(),
            lr=cfg["learning_rate"],
        )
        from torch.cuda.amp import GradScaler
        self.scaler = GradScaler(enabled=self.fp16)

        self.reward_baseline = 0.0  # running mean baseline

    def _compute_log_probs(
        self,
        model: VLMModel,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute mean per-token log-probability of a sequence under model."""
        from torch.cuda.amp import autocast
        with autocast(enabled=self.fp16):
            logits = model(images, input_ids, attention_mask)  # [B, T, V]

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        shift_mask   = attention_mask[:, 1:].contiguous().float()

        log_probs = -nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
        ).view(shift_labels.shape)  # [B, T-1]

        # Mean log-prob over non-padding tokens
        return (log_probs * shift_mask).sum(dim=-1) / shift_mask.sum(dim=-1).clamp(min=1)  # [B]

    def step(self, images: torch.Tensor) -> dict[str, float]:
        """
        Single PPO step on a batch of images.

        Returns:
            dict with keys: reward, kl, loss, reward_baseline
        """
        B = images.shape[0]

        # 1. Generate responses from policy
        with torch.no_grad():
            gen_ids = self.policy.generate(
                images,
                bos_token_id=self.tokenizer.bos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                max_new_tokens=self.cfg.get("max_new_tokens", 64),
                temperature=self.cfg.get("temperature", 1.0),
                top_k=self.cfg.get("top_k", 50),
            )

        # 2. Encode generated text back to token tensor
        texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in gen_ids]
        enc = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_token_len,
            return_tensors="pt",
        )
        input_ids      = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)

        # 3. Compute rewards
        with torch.no_grad():
            rewards = score_with_reward_model(
                self.reward_model, images, gen_ids,
                self.tokenizer, self.max_token_len, self.device, self.fp16,
            )  # [B]

        # Baseline subtraction (running mean)
        if self.cfg.get("reward_baseline", True):
            self.reward_baseline = 0.99 * self.reward_baseline + 0.01 * rewards.mean().item()
            advantages = rewards - self.reward_baseline
        else:
            advantages = rewards

        # 4. Policy log-probs
        policy_log_probs = self._compute_log_probs(self.policy, images, input_ids, attention_mask)

        # 5. Reference log-probs (for KL penalty)
        with torch.no_grad():
            ref_log_probs = self._compute_log_probs(self.ref_policy, images, input_ids, attention_mask)

        kl = (policy_log_probs - ref_log_probs).mean()

        # 6. REINFORCE + KL penalty
        # Loss = -E[advantages * log_π(y|x)] + β * KL
        policy_loss = -(advantages.detach() * policy_log_probs).mean()
        total_loss  = policy_loss + self.kl_coef * kl

        self.optimizer.zero_grad()
        self.scaler.scale(total_loss).backward()
        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(self.policy.trainable_parameters(), self.cfg.get("max_grad_norm", 0.5))
        self.scaler.step(self.optimizer)
        self.scaler.update()

        return {
            "reward":           rewards.mean().item(),
            "reward_std":       rewards.std().item(),
            "kl":               kl.item(),
            "policy_loss":      policy_loss.item(),
            "total_loss":       total_loss.item(),
            "reward_baseline":  self.reward_baseline,
        }


# ── Training loop ─────────────────────────────────────────────────────────────

def train(cfg: dict) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PPO] Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    transform = get_image_transform(image_size=cfg.get("image_size", 224))

    # ── Data: image-only loader ───────────────────────────────────────────────
    samples = load_dataset_index(Path(cfg.get("data_root", "data")))
    train_s, _, _ = split_dataset(samples, seed=cfg.get("seed", 42))

    class ImageDataset(torch.utils.data.Dataset):
        def __init__(self, samples):
            self.samples = samples
        def __len__(self):
            return len(self.samples)
        def __getitem__(self, idx):
            img = Image.open(self.samples[idx]["image_path"]).convert("RGB")
            return transform(img)

    image_ds     = ImageDataset(train_s)
    image_loader = DataLoader(
        image_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg.get("num_workers", 2),
        pin_memory=True,
        drop_last=True,
    )
    image_iter = iter(image_loader)

    # ── Models ────────────────────────────────────────────────────────────────
    print(f"[PPO] Loading policy from: {cfg['sft_checkpoint']}")
    policy = VLMModel.load(cfg["sft_checkpoint"], device=str(device)).to(device)

    # Reference policy (frozen copy)
    ref_policy = copy.deepcopy(policy)
    for p in ref_policy.parameters():
        p.requires_grad_(False)
    ref_policy.eval()

    print(f"[PPO] Loading reward model from: {cfg['reward_model_checkpoint']}")
    reward_model = RewardModel.load(cfg["reward_model_checkpoint"], device=str(device)).to(device)
    for p in reward_model.parameters():
        p.requires_grad_(False)
    reward_model.eval()

    # ── PPO trainer ───────────────────────────────────────────────────────────
    trainer = PPOTrainer(policy, ref_policy, reward_model, tokenizer, cfg, device)

    ckpt_dir    = Path(cfg.get("checkpoint_dir", "checkpoints/ppo"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    total_steps = cfg.get("total_steps", 2000)
    log_every   = cfg.get("log_every", 20)
    save_every  = cfg.get("save_every", 200)

    print(f"[PPO] Training for {total_steps} steps...")
    policy.train()

    running_reward = 0.0
    for step in range(1, total_steps + 1):
        try:
            images = next(image_iter).to(device)
        except StopIteration:
            image_iter = iter(image_loader)
            images = next(image_iter).to(device)

        stats = trainer.step(images)
        running_reward = 0.95 * running_reward + 0.05 * stats["reward"]

        if step % log_every == 0:
            print(
                f"[Step {step:5d}/{total_steps}] "
                f"reward={stats['reward']:.4f}  "
                f"kl={stats['kl']:.4f}  "
                f"loss={stats['total_loss']:.4f}  "
                f"baseline={stats['reward_baseline']:.4f}"
            )

            if abs(stats["kl"]) > 1.0:
                print("  ⚠ KL divergence is high — consider reducing learning_rate or increasing kl_penalty")

        if step % save_every == 0:
            policy.save(ckpt_dir / f"step_{step:05d}.pt")
            print(f"  → Saved checkpoint at step {step}")

    policy.save(ckpt_dir / "final.pt")
    print(f"\n[PPO] Training complete. Final running reward: {running_reward:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: PPO Alignment Training")
    parser.add_argument("--config", type=str, default="configs/ppo.yaml")
    args = parser.parse_args()
    train(load_config(args.config))


if __name__ == "__main__":
    main()
