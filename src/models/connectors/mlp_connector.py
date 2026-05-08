"""
Linear MLP connector: maps CLIP visual features → LM hidden dimension.

Architecture:
  CLIP features [B, clip_dim]  or  [B, N, clip_dim]
    → Linear(clip_dim, 2*lm_dim) → GELU → LayerNorm
    → Linear(2*lm_dim, lm_dim)   → LayerNorm
    → visual prefix [B, 1, lm_dim]   (single image)
                 or [B, N, lm_dim]   (N images, same shared weights)

Dual-image usage (v1):
    features = torch.stack([feat1, feat2], dim=1)  # [B, 2, clip_dim]
    prefix   = connector(features)                 # [B, 2, lm_dim]

Both images share the same MLP weights; each is projected independently
and returned as a separate visual token.
"""

import torch
import torch.nn as nn


class MLPConnector(nn.Module):
    """
    Two-layer MLP that projects CLIP features to the language model's hidden dim.

    Accepts either:
      - [B, clip_dim]     → returns [B, 1, lm_dim]  (single image, backward-compatible)
      - [B, N, clip_dim]  → returns [B, N, lm_dim]  (N images, shared weights)

    Args:
        clip_dim: dimension of CLIP output (512 for ViT-B/32)
        lm_dim  : hidden dimension of the language decoder
        dropout : dropout applied after each intermediate layer
    """

    def __init__(
        self,
        clip_dim: int = 512,
        lm_dim: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        hidden = 2 * lm_dim

        self.net = nn.Sequential(
            nn.Linear(clip_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, lm_dim),
            nn.LayerNorm(lm_dim),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, clip_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            clip_features: [B, clip_dim]    — single image per sample
                        or [B, N, clip_dim] — N images per sample (shared weights)

        Returns:
            prefix: [B, 1, lm_dim]   (single image)
                 or [B, N, lm_dim]   (multi-image)
        """
        if clip_features.dim() == 2:
            # [B, clip_dim] → project → [B, 1, lm_dim]
            projected = self.net(clip_features)
            return projected.unsqueeze(1)
        elif clip_features.dim() == 3:
            # [B, N, clip_dim] → flatten N into batch → project → reshape
            B, N, C = clip_features.shape
            flat = clip_features.reshape(B * N, C)          # [B*N, clip_dim]
            proj = self.net(flat)                            # [B*N, lm_dim]
            return proj.reshape(B, N, -1)                   # [B, N, lm_dim]
        else:
            raise ValueError(
                f"MLPConnector expects 2-D [B, clip_dim] or 3-D [B, N, clip_dim] input, "
                f"got shape {tuple(clip_features.shape)}"
            )

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Quick verification ────────────────────────────────────────────────────────

if __name__ == "__main__":
    lm_dim = 2048  # Llama-3.2-1B hidden dim

    connector = MLPConnector(clip_dim=512, lm_dim=lm_dim)
    print(f"MLP connector parameters: {connector.num_parameters():,}")

    # Single-image (backward-compatible)
    dummy_single = torch.randn(4, 512)
    out_single = connector(dummy_single)
    assert out_single.shape == (4, 1, lm_dim), f"Unexpected shape: {out_single.shape}"
    print(f"Single-image output : {out_single.shape}  ✓")

    # Dual-image
    dummy_dual = torch.randn(4, 2, 512)
    out_dual = connector(dummy_dual)
    assert out_dual.shape == (4, 2, lm_dim), f"Unexpected shape: {out_dual.shape}"
    print(f"Dual-image output   : {out_dual.shape}  ✓")

    # N=3 generalisation
    dummy_triple = torch.randn(4, 3, 512)
    out_triple = connector(dummy_triple)
    assert out_triple.shape == (4, 3, lm_dim)
    print(f"Triple-image output : {out_triple.shape}  ✓")

    print("[MLPConnector] Smoke test PASSED ✓")
