"""
CLIP image feature extractor — frozen throughout all training stages.

Wraps OpenAI CLIP ViT-B/32 to:
  1. Encode batches of images → visual feature tensors  [B, clip_dim]
  2. Cache encoded features to disk (.pt files) to avoid re-encoding on every epoch
"""

import hashlib
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

try:
    import clip
except ImportError as exc:
    raise ImportError(
        "openai/clip not installed. Run:\n"
        "  pip install git+https://github.com/openai/CLIP.git"
    ) from exc


# Output dimension for ViT-B/32
CLIP_DIM = 512
# Number of spatial patch tokens for ViT-B/32 (7×7 grid)
NUM_PATCHES = 49


class CLIPEncoder(nn.Module):
    """
    Frozen CLIP ViT-B/32 image encoder.

    All parameters are frozen — this module is used purely for feature extraction.
    Visual features are the penultimate pooled output of shape [B, 512].
    """

    def __init__(
        self,
        model_name: str = "ViT-B/32",
        device: Optional[str] = None,
        cache_dir: Optional[Path] = None,
    ) -> None:
        super().__init__()

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cache_dir = Path(cache_dir) if cache_dir else None

        # Load CLIP model (visual encoder only)
        clip_model, self.preprocess = clip.load(model_name, device=self.device)
        self.visual = clip_model.visual  # nn.Module

        # Freeze all parameters
        for param in self.visual.parameters():
            param.requires_grad_(False)

        self.visual.eval()
        self.clip_dim = CLIP_DIM

    # ── Core encode ──────────────────────────────────────────────────────────

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """
        Encode a batch of images to CLIP features.

        Args:
            images: Float tensor [B, 3, 224, 224] (CLIP-normalised)

        Returns:
            features: Float tensor [B, clip_dim] (L2-normalised)
        """
        images = images.to(self.device)
        # Use half precision only on CUDA; CPU does not support fp16 convolutions
        if self.device != "cpu" and str(self.device) != "cpu":
            images = images.half() if images.dtype != torch.float16 else images
        else:
            images = images.float()
        features = self.visual(images)
        features = features.float()
        features = features / features.norm(dim=-1, keepdim=True)  # L2 normalise
        return features

    # ── Caching helpers ───────────────────────────────────────────────────────

    def _cache_path(self, split: str) -> Path:
        assert self.cache_dir is not None, "cache_dir not set"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir / f"clip_features_{split}.pt"

    def encode_and_cache(
        self,
        dataloader: torch.utils.data.DataLoader,
        split: str,
        force: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Encode an entire DataLoader split and cache results to disk.

        Args:
            dataloader: yields (image_tensor [B,3,H,W], report_text)
            split:      "train" | "val" | "test"
            force:      re-encode even if cache exists

        Returns:
            dict with:
              "features"  : [N, clip_dim]
              "reports"   : list[str]  (N strings)
        """
        if self.cache_dir is not None:
            cache_path = self._cache_path(split)
            if cache_path.exists() and not force:
                print(f"[CLIPEncoder] Loading cached features from {cache_path}")
                return torch.load(cache_path, map_location="cpu")

        all_features = []
        all_reports = []

        self.visual.eval()
        for batch_idx, (images, reports) in enumerate(dataloader):
            feats = self.encode(images)  # [B, 512]
            all_features.append(feats.cpu())
            all_reports.extend(list(reports))

            if (batch_idx + 1) % 20 == 0:
                print(f"[CLIPEncoder] Encoded {(batch_idx+1)*len(images)} samples...")

        result = {
            "features": torch.cat(all_features, dim=0),  # [N, 512]
            "reports": all_reports,
        }

        if self.cache_dir is not None:
            torch.save(result, cache_path)
            print(f"[CLIPEncoder] Saved features → {cache_path}  shape={result['features'].shape}")

        return result

    # ── nn.Module forward (used in end-to-end training) ───────────────────────

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Forward pass — same as encode(); images already CLIP-normalised."""
        return self.encode(images)

    @torch.no_grad()
    def encode_patches(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract per-patch spatial features from CLIP ViT, bypassing the CLS pooling.

        Instead of returning the single pooled CLS vector [B, 512], returns all
        spatial patch tokens [B, num_patches, clip_dim] (e.g. [B, 49, 512] for ViT-B/32).
        This preserves spatial/regional information critical for radiology finding detection.

        Args:
            images: Float tensor [B, 3, 224, 224] (CLIP-normalised)

        Returns:
            patch_features: Float tensor [B, num_patches, clip_dim]  L2-normalised per patch
        """
        images = images.to(self.device)
        v = self.visual

        if self.device != "cpu" and str(self.device) != "cpu":
            images = images.half() if images.dtype != torch.float16 else images
        else:
            images = images.float()

        # Patch embedding: conv → [B, width, grid, grid]
        x = v.conv1(images)
        x = x.reshape(x.shape[0], x.shape[1], -1)   # [B, width, grid²]
        x = x.permute(0, 2, 1)                        # [B, grid², width]

        # Prepend CLS token
        cls = v.class_embedding.to(dtype=x.dtype, device=x.device)
        cls = cls.unsqueeze(0).unsqueeze(0).expand(x.shape[0], 1, -1)
        x = torch.cat([cls, x], dim=1)                # [B, 1+grid², width]

        # Positional embedding + pre-norm
        x = x + v.positional_embedding.to(x.dtype)
        x = v.ln_pre(x)

        # Transformer (expects [T, B, width])
        x = x.permute(1, 0, 2)
        x = v.transformer(x)
        x = x.permute(1, 0, 2)                        # [B, T, width]

        # Skip CLS (index 0), keep patch tokens
        patch_tokens = x[:, 1:, :]                    # [B, grid², width]

        # Apply layer norm and project to output dim (same as CLS path)
        patch_tokens = v.ln_post(patch_tokens)
        if v.proj is not None:
            patch_tokens = patch_tokens @ v.proj      # [B, grid², clip_dim]

        patch_tokens = patch_tokens.float()
        # L2-normalise each patch token independently
        patch_tokens = patch_tokens / patch_tokens.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return patch_tokens


# ── Cached feature dataset (for fast training after caching) ──────────────────

class CachedFeatureDataset(torch.utils.data.Dataset):
    """
    Dataset that serves pre-encoded CLIP features + tokenised reports.

    Avoids re-running the CLIP encoder on every training step.
    """

    def __init__(
        self,
        features: torch.Tensor,
        reports: list[str],
    ) -> None:
        assert features.shape[0] == len(reports), "features/reports length mismatch"
        self.features = features   # [N, clip_dim]
        self.reports = reports

    def __len__(self) -> int:
        return len(self.reports)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        return self.features[idx], self.reports[idx]


# ── Quick verification ────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from pathlib import Path

    # Smoke-test: random batch of images
    encoder = CLIPEncoder()
    dummy = torch.randn(4, 3, 224, 224)
    feats = encoder.encode(dummy)
    print(f"Feature shape : {feats.shape}")   # [4, 512]
    print(f"L2 norms      : {feats.norm(dim=-1)}")  # all ≈ 1.0
    assert feats.shape == (4, CLIP_DIM), f"Unexpected shape: {feats.shape}"
    print("[CLIPEncoder] Smoke test PASSED ✓")
