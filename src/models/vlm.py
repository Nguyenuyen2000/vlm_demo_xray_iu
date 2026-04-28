"""
VLMModel — the full Vision-Language Model wrapper.

Assembles:
  1. CLIPEncoder          (frozen) → visual features [B, clip_dim]
  2. Connector            (MLP or Q-Former) → visual prefix [B, P, lm_dim]
  3. PretrainedLanguageDecoder (GPT-2 by default) → logits [B, T, vocab_size]

Usage:
    model = VLMModel.from_config(config)
    logits = model(images, input_ids, attention_mask)

Config flags:
    connector_type: "mlp"    → MLPConnector  (P = 1)
                    "qformer" → QFormerConnector (P = num_queries, default 8)
    lm_name:       HuggingFace model name (default: "gpt2")
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import torch
import torch.nn as nn

from src.models.clip_encoder import CLIPEncoder, CLIP_DIM
from src.models.language_decoder import PretrainedLanguageDecoder
from src.models.connectors.mlp_connector import MLPConnector
from src.models.connectors.qformer_connector import QFormerConnector


ConnectorType = Literal["mlp", "qformer"]


@dataclass
class VLMConfig:
    # Connector
    connector_type: ConnectorType = "mlp"
    # Q-Former-specific
    qformer_num_queries: int = 8
    qformer_num_layers: int = 2
    # Language decoder — HuggingFace model name
    lm_name: str = "gpt2"
    # CLIP
    clip_model_name: str = "ViT-B/32"
    clip_cache_dir: Optional[str] = None
    # Dropout shared across connector
    dropout: float = 0.1

    @classmethod
    def small(cls) -> "VLMConfig":
        """Lightweight config using distilgpt2 (82M params, 768 hidden)."""
        return cls(lm_name="distilgpt2")

class VLMModel(nn.Module):
    """
    Full VLM: CLIP (frozen) → Connector → Language Decoder.

    During Stage 1 (pretraining) and Stage 2 (instruction tuning):
      - CLIP encoder is always frozen
      - Connector + decoder parameters are trained

    During Stage 3 (RLHF/PPO):
      - This model acts as the policy; reward is external
    """

    def __init__(self, cfg: VLMConfig, device: Optional[str] = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # ── CLIP encoder (frozen) ─────────────────────────────────────────────
        self.clip_encoder = CLIPEncoder(
            model_name=cfg.clip_model_name,
            device=self.device_str,
            cache_dir=Path(cfg.clip_cache_dir) if cfg.clip_cache_dir else None,
        )

        # ── Language Decoder (pretrained) ─────────────────────────────────────
        # Create decoder first so we can read its hidden_dim for the connector
        self.decoder = PretrainedLanguageDecoder(cfg.lm_name)
        lm_dim = self.decoder.hidden_dim

        # ── Connector ─────────────────────────────────────────────────────────
        if cfg.connector_type == "mlp":
            self.connector = MLPConnector(
                clip_dim=CLIP_DIM,
                lm_dim=lm_dim,
                dropout=cfg.dropout,
            )
        elif cfg.connector_type == "qformer":
            self.connector = QFormerConnector(
                clip_dim=CLIP_DIM,
                lm_dim=lm_dim,
                num_queries=cfg.qformer_num_queries,
                num_layers=cfg.qformer_num_layers,
                dropout=cfg.dropout,
            )
        else:
            raise ValueError(f"Unknown connector_type: {cfg.connector_type!r}")

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        clip_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Full forward pass: image + text → logits.

        Args:
            images        : [B, 3, 224, 224]  (CLIP-normalised)
            input_ids     : [B, T]  token IDs (teacher-forced during training)
            attention_mask: [B, T]  1 = valid, 0 = padding
            clip_features : [B, clip_dim] pre-computed (skips CLIP encoder if provided)

        Returns:
            logits        : [B, T, vocab_size]
        """
        # 1. Visual features
        if clip_features is None:
            clip_features = self.clip_encoder(images)  # [B, clip_dim]

        # print(f"[VLMModel] clip_features shape: {clip_features.shape}")

        # Move clip features to the connector's device (connector may be on a
        # different device than the frozen CLIP encoder)
        connector_device = next(self.connector.parameters()).device
        clip_features = clip_features.to(connector_device)
        if input_ids is not None:
            input_ids = input_ids.to(connector_device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(connector_device)

        # 2. Visual prefix from connector
        visual_prefix = self.connector(clip_features)  # [B, P, lm_dim]

        # 3. Language decoder
        logits = self.decoder(
            input_ids,
            visual_prefix=visual_prefix,
            attention_mask=attention_mask,
        )  # [B, T, vocab_size]

        return logits

    # ── Generation ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        bos_token_id: int,
        eos_token_id: int,
        clip_features: Optional[torch.Tensor] = None,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_k: int = 50,
    ) -> list[list[int]]:
        """
        Generate report token IDs for a batch of images.

        Args:
            images         : [B, 3, 224, 224]
            clip_features  : [B, clip_dim] (pre-computed, optional)

        Returns:
            List[List[int]]  — one token sequence per batch item
        """
        if clip_features is None:
            clip_features = self.clip_encoder(images)
        visual_prefix = self.connector(clip_features)

        return self.decoder.generate(
            visual_prefix=visual_prefix,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            device=next(self.decoder.parameters()).device,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return only trainable parameters (excludes frozen CLIP encoder)."""
        return [p for p in self.parameters() if p.requires_grad]

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def num_total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save(self, path: str | Path) -> None:
        """Save trainable state dict only (connector + decoder)."""
        state = {
            "connector": self.connector.state_dict(),
            "decoder": self.decoder.state_dict(),
            "config": self.cfg,
        }
        torch.save(state, path)

    @classmethod
    def load(cls, path: str | Path, device: Optional[str] = None) -> "VLMModel":
        """Load a saved VLMModel checkpoint."""
        state = torch.load(path, map_location="cpu")
        cfg = state["config"]
        model = cls(cfg, device=device)
        model.connector.load_state_dict(state["connector"])
        model.decoder.load_state_dict(state["decoder"])
        return model

    @classmethod
    def from_config(
        cls,
        connector_type: ConnectorType = "mlp",
        lm_name: str = "gpt2",
        **kwargs,
    ) -> "VLMModel":
        """Convenience factory — pass connector_type + optional overrides."""
        cfg = VLMConfig(
            connector_type=connector_type,
            lm_name=lm_name,
            **kwargs,
        )
        return cls(cfg)


# ── Quick verification ────────────────────────────────────────────────────────

if __name__ == "__main__":
    for connector_type in ("mlp", "qformer"):
        print(f"\n=== Testing connector_type={connector_type!r} ===")
        cfg = VLMConfig.small()
        cfg.connector_type = connector_type
        model = VLMModel(cfg)

        B, T = 2, 16
        images = torch.randn(B, 3, 224, 224)
        input_ids = torch.randint(0, model.decoder.vocab_size, (B, T))

        print(f"Input images shape: {images.shape}")

        logits = model(images, input_ids)
        assert logits.shape == (B, T, model.decoder.vocab_size), f"Bad logits shape: {logits.shape}"
        print(f"Logits shape : {logits.shape}  ✓")
        print(f"Trainable params: {model.num_trainable_parameters():,}")
        print(f"Total params    : {model.num_total_parameters():,}")

    print("\n[VLMModel] Smoke test PASSED ✓")
