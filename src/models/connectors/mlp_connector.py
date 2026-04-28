"""
Linear MLP connector: maps CLIP visual features → LM hidden dimension.

Architecture:
  CLIP features [B, clip_dim]
    → Linear(clip_dim, 2*lm_dim) → GELU → LayerNorm
    → Linear(2*lm_dim, lm_dim)   → LayerNorm
    → visual prefix [B, 1, lm_dim]   (single visual token per image)

The output is unsqueezed to [B, 1, lm_dim] so it can be prepended as a
prefix to the language decoder's token sequence.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPConnector(nn.Module):
    """
    Two-layer MLP that projects CLIP features to the language model's hidden dim.

    Args:
        clip_dim: dimension of CLIP output (512 for ViT-B/32)
        lm_dim  : hidden dimension of the language decoder
        dropout : dropout applied after each intermediate layer
    """

    def __init__(
        self,
        clip_dim: int = 512,
        lm_dim: int = 768,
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
            clip_features: [B, clip_dim]  (L2-normalised CLIP output)

        Returns:
            prefix: [B, 1, lm_dim]  (visual prefix token)
        """
        projected = self.net(clip_features)   # [B, lm_dim]
        return projected.unsqueeze(1)          # [B, 1, lm_dim]

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Quick verification ────────────────────────────────────────────────────────

if __name__ == "__main__":
    connector = MLPConnector(clip_dim=512, lm_dim=768)
    print(f"MLP connector parameters: {connector.num_parameters():,}")

    dummy = torch.randn(4, 512)
    out = connector(dummy)
    assert out.shape == (4, 1, 768), f"Unexpected shape: {out.shape}"
    print(f"Output shape: {out.shape}  ✓")
    print("[MLPConnector] Smoke test PASSED ✓")
