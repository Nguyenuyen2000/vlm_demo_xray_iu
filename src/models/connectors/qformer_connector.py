"""
Q-Former connector (BLIP-2 style).

Architecture:
  - N learnable query tokens [B, num_queries, lm_dim]
  - Cross-attention from query tokens → CLIP features  [B, clip_dim]
  - Self-attention among query tokens
  - FFN per query token
  - Final LayerNorm → visual prefix [B, num_queries, lm_dim]

The Q-Former lets the model learn *which* aspects of the visual features
are relevant for language generation, rather than just projecting them all.

Reference: BLIP-2 (Li et al., 2023) https://arxiv.org/abs/2301.12597
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class QFormerBlock(nn.Module):
    """
    Single Q-Former layer:
      1. Self-attention among query tokens
      2. Cross-attention from queries → CLIP features
      3. FFN
    All with pre-LayerNorm (Pre-LN) residual connections.
    """

    def __init__(
        self,
        lm_dim: int,
        clip_dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        # ── Self-attention (queries attend to each other) ─────────────────────
        self.self_attn = nn.MultiheadAttention(
            embed_dim=lm_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ln_self = nn.LayerNorm(lm_dim)

        # ── Cross-attention (queries attend to CLIP features) ─────────────────
        # Q: [B, num_queries, lm_dim], K/V: [B, clip_dim] → need projection
        self.cross_q_proj = nn.Linear(lm_dim, lm_dim, bias=False)
        self.cross_k_proj = nn.Linear(clip_dim, lm_dim, bias=False)
        self.cross_v_proj = nn.Linear(clip_dim, lm_dim, bias=False)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=lm_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
            kdim=lm_dim,
            vdim=lm_dim,
        )
        self.ln_cross = nn.LayerNorm(lm_dim)

        # ── FFN ───────────────────────────────────────────────────────────────
        self.ffn = nn.Sequential(
            nn.Linear(lm_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, lm_dim),
            nn.Dropout(dropout),
        )
        self.ln_ffn = nn.LayerNorm(lm_dim)

    def forward(
        self,
        queries: torch.Tensor,
        clip_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            queries      : [B, num_queries, lm_dim]
            clip_features: [B, 1, clip_dim] or [B, clip_dim]

        Returns:
            queries      : [B, num_queries, lm_dim]
        """
        # Ensure clip_features is 3D: [B, 1, clip_dim]
        if clip_features.dim() == 2:
            clip_features = clip_features.unsqueeze(1)  # [B, 1, clip_dim]

        # Self-attention
        q_norm = self.ln_self(queries)
        sa_out, _ = self.self_attn(q_norm, q_norm, q_norm)
        queries = queries + sa_out

        # Cross-attention
        q_norm = self.ln_cross(queries)
        q_proj = self.cross_q_proj(q_norm)
        k_proj = self.cross_k_proj(clip_features)
        v_proj = self.cross_v_proj(clip_features)
        ca_out, _ = self.cross_attn(q_proj, k_proj, v_proj)
        queries = queries + ca_out

        # FFN
        q_norm = self.ln_ffn(queries)
        queries = queries + self.ffn(q_norm)

        return queries


class QFormerConnector(nn.Module):
    """
    Full Q-Former connector: stacks multiple QFormerBlock layers.

    Args:
        clip_dim   : CLIP output dim (512 for ViT-B/32)
        lm_dim     : language decoder hidden dim
        num_queries: number of learnable query tokens (default 8)
        num_layers : number of Q-Former blocks (default 2)
        num_heads  : attention heads per block
        ffn_dim    : FFN inner dimension
        dropout    : dropout rate
    """

    def __init__(
        self,
        clip_dim: int = 512,
        lm_dim: int = 768,
        num_queries: int = 8,
        num_layers: int = 2,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.num_queries = num_queries
        # Learnable query token embeddings
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, lm_dim) * 0.02)

        self.blocks = nn.ModuleList(
            [
                QFormerBlock(
                    lm_dim=lm_dim,
                    clip_dim=clip_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_out = nn.LayerNorm(lm_dim)

    def forward(self, clip_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            clip_features: [B, clip_dim]  (L2-normalised CLIP output)

        Returns:
            prefix: [B, num_queries, lm_dim]
        """
        B = clip_features.shape[0]
        queries = self.query_tokens.expand(B, -1, -1)  # [B, num_queries, lm_dim]

        for block in self.blocks:
            queries = block(queries, clip_features)

        return self.ln_out(queries)  # [B, num_queries, lm_dim]

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Quick verification ────────────────────────────────────────────────────────

if __name__ == "__main__":
    connector = QFormerConnector(clip_dim=512, lm_dim=768, num_queries=8, num_layers=2)
    print(f"Q-Former parameters: {connector.num_parameters():,}")

    dummy = torch.randn(4, 512)
    out = connector(dummy)
    assert out.shape == (4, 8, 768), f"Unexpected shape: {out.shape}"
    print(f"Output shape: {out.shape}  ✓")
    print("[QFormerConnector] Smoke test PASSED ✓")
