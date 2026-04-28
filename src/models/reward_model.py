"""
Reward model for Stage 3 alignment.

Architecture:
  - Frozen CLIP encoder (same as VLM) → visual features [B, clip_dim]
  - Text encoder: BERT-style transformer over report tokens → [CLS] embedding [B, text_dim]
  - Fusion MLP: concat(visual, text) → scalar reward score [B, 1]

Trained with pairwise ranking loss (Bradley-Terry model):
  L = -log(σ(reward_chosen - reward_rejected))

Usage:
    python -m src.training.train_reward_model --config configs/pretrain.yaml
    (shares data config with pretrain; reward-specific args passed via CLI)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.clip_encoder import CLIPEncoder, CLIP_DIM


@dataclass
class RewardModelConfig:
    clip_model_name: str = "ViT-B/32"
    text_hidden_dim: int = 256
    text_num_heads: int = 4
    text_num_layers: int = 4
    text_ffn_dim: int = 512
    vocab_size: int = 30_522
    max_seq_len: int = 256
    dropout: float = 0.1
    fusion_hidden_dim: int = 256


class TextEncoder(nn.Module):
    """Small transformer encoder for report text (BERT-style, bidirectional)."""

    def __init__(self, cfg: RewardModelConfig) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.text_hidden_dim)
        self.pos_emb   = nn.Embedding(cfg.max_seq_len, cfg.text_hidden_dim)
        self.drop      = nn.Dropout(cfg.dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.text_hidden_dim,
            nhead=cfg.text_num_heads,
            dim_feedforward=cfg.text_ffn_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.text_num_layers)
        self.ln_out  = nn.LayerNorm(cfg.text_hidden_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            input_ids    : [B, T]
            attention_mask: [B, T] — 1=valid, 0=padding

        Returns:
            [CLS] pooled embedding: [B, text_hidden_dim]
        """
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.drop(self.token_emb(input_ids) + self.pos_emb(positions))

        src_key_padding_mask = None
        if attention_mask is not None:
            src_key_padding_mask = (attention_mask == 0)  # True = ignore

        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        x = self.ln_out(x)

        # Return [CLS] token embedding (position 0)
        return x[:, 0, :]  # [B, text_hidden_dim]


class RewardModel(nn.Module):
    """
    Vision-language reward model.
    Scores a (image, report_text) pair with a scalar reward.
    Higher = better quality report.
    """

    def __init__(self, cfg: Optional[RewardModelConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or RewardModelConfig()

        # Visual encoder (frozen)
        self.clip_encoder = CLIPEncoder(model_name=self.cfg.clip_model_name)

        # Text encoder (trained)
        self.text_encoder = TextEncoder(self.cfg)

        # Fusion MLP
        fusion_in = CLIP_DIM + self.cfg.text_hidden_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, self.cfg.fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(self.cfg.fusion_hidden_dim, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        clip_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            images        : [B, 3, 224, 224]
            input_ids     : [B, T]
            attention_mask: [B, T]
            clip_features : [B, clip_dim] pre-computed (optional)

        Returns:
            reward: [B, 1]  (unbounded scalar)
        """
        if clip_features is None:
            clip_features = self.clip_encoder(images)  # [B, clip_dim]

        # Ensure all tensors are on the fusion layer's device
        fusion_device = next(self.fusion.parameters()).device
        clip_features = clip_features.to(fusion_device)
        input_ids = input_ids.to(fusion_device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(fusion_device)

        text_features = self.text_encoder(input_ids, attention_mask)  # [B, text_dim]

        fused = torch.cat([clip_features, text_features], dim=-1)  # [B, clip_dim + text_dim]
        return self.fusion(fused)  # [B, 1]

    def save(self, path) -> None:
        torch.save({"model": self.state_dict(), "config": self.cfg}, path)

    @classmethod
    def load(cls, path, device: Optional[str] = None) -> "RewardModel":
        state = torch.load(path, map_location="cpu")
        model = cls(state["config"])
        model.load_state_dict(state["model"])
        if device:
            model = model.to(device)
        return model

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Bradley-Terry ranking loss ────────────────────────────────────────────────

def ranking_loss(
    reward_chosen: torch.Tensor,
    reward_rejected: torch.Tensor,
) -> torch.Tensor:
    """
    Pairwise ranking loss (Bradley-Terry / preference model).

    L = -mean(log(σ(r_chosen - r_rejected)))

    Args:
        reward_chosen  : [B, 1]
        reward_rejected: [B, 1]

    Returns:
        scalar loss
    """
    return -F.logsigmoid(reward_chosen - reward_rejected).mean()


def ranking_accuracy(
    reward_chosen: torch.Tensor,
    reward_rejected: torch.Tensor,
) -> float:
    """Fraction of pairs where reward_chosen > reward_rejected."""
    return (reward_chosen > reward_rejected).float().mean().item()


# ── Quick verification ────────────────────────────────────────────────────────

if __name__ == "__main__":
    cfg = RewardModelConfig()
    model = RewardModel(cfg)
    print(f"Reward model parameters: {model.num_parameters():,}")

    B, T = 2, 64
    images = torch.randn(B, 3, 224, 224)
    input_ids = torch.randint(0, cfg.vocab_size, (B, T))
    attention_mask = torch.ones(B, T, dtype=torch.long)

    rewards = model(images, input_ids, attention_mask)
    assert rewards.shape == (B, 1), f"Bad shape: {rewards.shape}"
    print(f"Reward shape : {rewards.shape}  ✓")

    loss = ranking_loss(rewards[:1], rewards[1:])
    print(f"Ranking loss : {loss.item():.4f}  ✓")
    print("[RewardModel] Smoke test PASSED ✓")
