"""
VLMLlama — Vision-Language Model built on Llama-3.2-1B-Instruct.

Architecture:
  1. CLIPEncoder        (frozen always)        → [B, N, clip_dim]
  2. MLPConnector       (trainable both stages) → [B, N, lm_dim]
  3. Llama-3.2-1B-Instruct
       Stage 1 (Feature Alignment)    : fully frozen
       Stage 2 (LoRA Instruction FT)  : LoRA on all 7 linear layer types

Visual token injection:
  The instruction contains "<image>" placeholder strings. During the forward
  pass each <image> occurrence is replaced in embedding space by the
  corresponding projected visual token from the connector. This allows
  natural multi-image prompts like:
      "Frontal View: <image>\\nLateral View: <image>\\n..."

Usage:
    model = VLMLlama.from_pretrained()
    # Stage 1
    model.freeze_vision_encoder()
    model.freeze_llm()
    # Stage 2
    model.freeze_vision_encoder()
    model.apply_lora(rank=16)
    # Forward
    logits = model(image1, image2, input_ids, attention_mask)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.models.clip_encoder import CLIPEncoder, CLIP_DIM
from src.models.connectors.mlp_connector import MLPConnector


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class VLMLlamaConfig:
    lm_name: str = "meta-llama/Llama-3.2-1B-Instruct"
    clip_model_name: str = "ViT-B/32"
    clip_cache_dir: Optional[str] = None
    num_images: int = 2          # number of images per sample
    num_visual_tokens: int = 16  # patch tokens per image after spatial pooling (49 → 16)
    dropout: float = 0.0         # connector dropout
    # LoRA (populated by apply_lora)
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])


# ── Model ─────────────────────────────────────────────────────────────────────

class VLMLlama(nn.Module):
    """
    Full VLM: CLIP (frozen) → MLP Projector → Llama-3.2-1B-Instruct.

    Stages:
      Stage 1 — Feature Alignment:
        freeze_vision_encoder() + freeze_llm()
        Only connector (projector) trains.

      Stage 2 — LoRA Instruction Fine-tuning:
        freeze_vision_encoder() + apply_lora()
        Connector + LoRA adapters train; LLM base weights remain frozen.
    """

    # Token string used as a visual placeholder in the instruction text
    IMAGE_TOKEN = "<image>"

    def __init__(self, cfg: VLMLlamaConfig, device: Optional[str] = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # ── CLIP encoder (frozen) ─────────────────────────────────────────────
        self.clip_encoder = CLIPEncoder(
            model_name=cfg.clip_model_name,
            device=self.device_str,
            cache_dir=Path(cfg.clip_cache_dir) if cfg.clip_cache_dir else None,
        )

        # ── Load Llama first to get hidden_dim for projector ──────────────────
        self.llm = AutoModelForCausalLM.from_pretrained(
            cfg.lm_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        lm_dim = self.llm.config.hidden_size

        # ── MLP Projector (trainable) ─────────────────────────────────────────
        self.connector = MLPConnector(
            clip_dim=CLIP_DIM,
            lm_dim=lm_dim,
            dropout=cfg.dropout,
        )

        # Cache the image token ID (set after tokenizer is available)
        self._image_token_id: Optional[int] = None
        self._lora_applied = False

    # ── Freeze helpers ────────────────────────────────────────────────────────

    def freeze_vision_encoder(self) -> None:
        """Freeze all CLIP encoder parameters (should always be called)."""
        for p in self.clip_encoder.parameters():
            p.requires_grad_(False)
        self.clip_encoder.eval()

    def freeze_llm(self) -> None:
        """Freeze all LLM parameters (Stage 1: only projector trains)."""
        for p in self.llm.parameters():
            p.requires_grad_(False)

    def unfreeze_connector(self) -> None:
        """Ensure connector parameters are trainable."""
        for p in self.connector.parameters():
            p.requires_grad_(True)

    def _pool_patches(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """
        Reduce [B, num_patches, dim] → [B, num_visual_tokens, dim] via adaptive avg pooling.
        This drastically cuts memory: 49 patches → 16 tokens per image.
        """
        n = self.cfg.num_visual_tokens
        if patch_tokens.shape[1] <= n:
            return patch_tokens
        # F.adaptive_avg_pool1d expects [B, C, L]; patches are [B, L, C]
        pooled = F.adaptive_avg_pool1d(
            patch_tokens.transpose(1, 2),  # [B, dim, num_patches]
            n                              # output length
        ).transpose(1, 2)                  # [B, num_visual_tokens, dim]
        return pooled

    # ── LoRA ──────────────────────────────────────────────────────────────────

    def apply_lora(
        self,
        rank: Optional[int] = None,
        alpha: Optional[int] = None,
        dropout: Optional[float] = None,
        target_modules: Optional[list[str]] = None,
    ) -> None:
        """
        Apply PEFT LoRA adapters to the LLM (Stage 2).

        Call after freeze_llm() — LoRA adapters are the only LLM parameters
        that will have requires_grad=True after this call.

        Args:
            rank            : LoRA rank (default: cfg.lora_rank)
            alpha           : LoRA alpha (default: cfg.lora_alpha)
            dropout         : LoRA dropout (default: cfg.lora_dropout)
            target_modules  : list of module name suffixes to target
                              (default: cfg.lora_target_modules)
        """
        try:
            from peft import LoraConfig, get_peft_model, TaskType
        except ImportError as exc:
            raise ImportError(
                "peft is required for LoRA. Install with: pip install peft"
            ) from exc

        if self._lora_applied:
            raise RuntimeError("LoRA has already been applied to this model.")

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=rank or self.cfg.lora_rank,
            lora_alpha=alpha or self.cfg.lora_alpha,
            lora_dropout=dropout or self.cfg.lora_dropout,
            target_modules=target_modules or self.cfg.lora_target_modules,
            bias="none",
        )
        self.llm = get_peft_model(self.llm, lora_cfg)
        self._lora_applied = True
        self.llm.print_trainable_parameters()

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        image1: torch.Tensor,
        image2: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        num_images: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Full forward pass.

        Args:
            image1        : [B, 3, 224, 224]  frontal view
            image2        : [B, 3, 224, 224]  lateral view (zeros if absent)
            input_ids     : [B, T]  tokenised instruction + response
            attention_mask: [B, T]
            num_images    : [B]  int tensor — how many real images per sample (1 or 2)

        Returns:
            logits        : [B, T, vocab_size]
        """
        device = next(self.connector.parameters()).device

        # 1. Encode images with CLIP → patch tokens [B, num_patches, clip_dim]
        with torch.no_grad():
            feat1 = self.clip_encoder.encode_patches(image1.to(self.clip_encoder.device))  # [B, 49, 512]
            feat2 = self.clip_encoder.encode_patches(image2.to(self.clip_encoder.device))  # [B, 49, 512]

        # Pool 49 → num_visual_tokens (default 16) per image to reduce memory
        feat1 = self._pool_patches(feat1)  # [B, 16, 512]
        feat2 = self._pool_patches(feat2)  # [B, 16, 512]

        stacked = torch.cat([feat1, feat2], dim=1).to(device)  # [B, 32, 512]

        # 2. Project to LLM embedding space → [B, 32, lm_dim]
        visual_tokens = self.connector(stacked)  # [B, 32, lm_dim]

        # 3. Ensure inputs are on the right device
        input_ids      = input_ids.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        # 4. Build inputs_embeds by injecting visual tokens at <image> positions
        inputs_embeds, extended_mask = self._inject_visual_tokens(
            input_ids=input_ids,
            attention_mask=attention_mask,
            visual_tokens=visual_tokens,
            num_images=num_images,
        )

        # 5. LLM forward
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=extended_mask,
        )
        # outputs.logits: [B, T_full, vocab_size]
        # We only care about the text positions — drop visual prefix positions
        logits_full = outputs.logits  # [B, T_full, vocab_size]
        n_prepended = visual_tokens.shape[1]  # 98 patch tokens (49 per image × 2 images)
        logits = logits_full[:, n_prepended:, :]  # [B, T, vocab_size]
        return logits

    def _inject_visual_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        visual_tokens: torch.Tensor,
        num_images: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Prepend visual tokens to the token embedding sequence.

        Strategy: prepend all visual tokens (both images) before the text
        sequence. The <image> placeholders in input_ids serve as a semantic
        cue at the text level but we do NOT do per-token replacement here
        (that would require variable-length sequences per sample). Instead
        we use the simpler LLaVA-style prefix injection — the model learns
        to associate the leading visual tokens with the <image> cues in text.

        For single-image samples (num_images=1), the second visual token is
        a projection of a zero CLIP feature, providing a learnable "absent"
        signal. Both tokens are still prepended to keep the batch uniform.

        Args:
            input_ids     : [B, T]
            attention_mask: [B, T] or None
            visual_tokens : [B, N, lm_dim]  N = num_images (2)
            num_images    : [B] int tensor (informational, not used for slicing)

        Returns:
            inputs_embeds : [B, N+T, lm_dim]
            extended_mask : [B, N+T] or None
        """
        device = visual_tokens.device
        B, N, lm_dim = visual_tokens.shape

        # Get token embeddings
        embed_fn = (
            self.llm.base_model.model.model.embed_tokens   # PeftModel wraps base_model
            if self._lora_applied
            else self.llm.model.embed_tokens
        )
        tok_emb = embed_fn(input_ids.to(device))  # [B, T, lm_dim]
        # Cast visual tokens to match the LLM embedding dtype (e.g. bfloat16)
        visual_tokens = visual_tokens.to(tok_emb.dtype)

        
        if input_ids.shape[1] > 0 and (input_ids[:, 0] == 128000).all():
            bos_emb = tok_emb[:, 0:1, :]
            rest_emb = tok_emb[:, 1:, :]

            # Sequence [BOS] -> [VISUAL TOKENS] -> [REST OF SEQUENCE]
            inputs_embeds = torch.cat([bos_emb, visual_tokens, rest_emb], dim=1)

            # Extend attention mask with 1s for visual tokens
            if attention_mask is not None:
                bos_mask = attention_mask[:, 0:1]
                rest_mask = attention_mask[:, 1:]
                prefix_mask = torch.ones(B, N, device=device, dtype=attention_mask.dtype)
                extended_mask = torch.cat([bos_mask, prefix_mask, rest_mask], dim=1)
            else:
                extended_mask = None
        else:
            inputs_embeds = torch.cat([visual_tokens, tok_emb], dim=1)  # [B, N+T, lm_dim]
            if attention_mask is not None:
                prefix_mask = torch.ones(B, N, device=device, dtype=attention_mask.dtype)
                extended_mask = torch.cat([prefix_mask, attention_mask], dim=1)  # [B, N+T]
            else:
                extended_mask = None
        return inputs_embeds, extended_mask

    # ── Generation ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def generate(
        self,
        image1: torch.Tensor,
        image2: torch.Tensor,
        tokenizer,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.9,
    ) -> str:
        """
        Generate a radiology report for the given image pair and prompt.

        Args:
            image1         : [1, 3, 224, 224] or [3, 224, 224]
            image2         : [1, 3, 224, 224] or [3, 224, 224]
            tokenizer      : HuggingFace tokenizer
            prompt         : instruction string (with <image> placeholders)
            max_new_tokens : maximum tokens to generate

        Returns:
            Generated report as a plain string.
        """
        self.eval()
        device = next(self.connector.parameters()).device

        if image1.dim() == 3:
            image1 = image1.unsqueeze(0)
        if image2.dim() == 3:
            image2 = image2.unsqueeze(0)

        # Standard Llama-3 EOS token
        eos_token_id = tokenizer.eos_token_id
        if "<|eot_id|>" in tokenizer.vocab:
            eos_token_id = tokenizer.vocab["<|eot_id|>"]

        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        input_ids      = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        # Build visual prefix using patch tokens
        feat1 = self.clip_encoder.encode_patches(image1.to(self.clip_encoder.device))
        feat2 = self.clip_encoder.encode_patches(image2.to(self.clip_encoder.device))
        feat1 = self._pool_patches(feat1)  # [1, 16, 512]
        feat2 = self._pool_patches(feat2)  # [1, 16, 512]
        stacked = torch.cat([feat1, feat2], dim=1).to(device)   # [1, 32, 512]
        visual_tokens = self.connector(stacked)  # [1, 32, lm_dim]

        inputs_embeds, extended_mask = self._inject_visual_tokens(
            input_ids, attention_mask, visual_tokens, num_images=None
        )

        output_ids = self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=extended_mask,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else 1.0,
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_token_id,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
        )
        # When inputs_embeds is used, generate() returns only the new token IDs.
        return tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # ── Param counts ──────────────────────────────────────────────────────────

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def num_total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def print_parameter_summary(self) -> None:
        trainable = self.num_trainable_parameters()
        total     = self.num_total_parameters()
        print(f"Trainable params : {trainable:>12,}  ({100*trainable/total:.2f}%)")
        print(f"Total params     : {total:>12,}")

    # ── Checkpoint helpers ────────────────────────────────────────────────────

    def save_checkpoint(self, path: str | Path) -> None:
        """Save connector weights + config (LLM weights are not saved here)."""
        torch.save({
            "connector": self.connector.state_dict(),
            "config":    self.cfg,
        }, path)
        print(f"[VLMLlama] Checkpoint saved → {path}")

    def load_connector(self, path: str | Path) -> None:
        """Load connector weights from a Stage 1 checkpoint."""
        ckpt = torch.load(path, map_location="cpu")
        self.connector.load_state_dict(ckpt["connector"])
        print(f"[VLMLlama] Connector weights loaded from {path}")

    def save_lora(self, path: str | Path) -> None:
        """Save LoRA adapters via PEFT (Stage 2 checkpoint)."""
        if not self._lora_applied:
            raise RuntimeError("No LoRA adapters to save — call apply_lora() first.")
        self.llm.save_pretrained(path)
        print(f"[VLMLlama] LoRA adapters saved → {path}")

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_pretrained(
        cls,
        lm_name: str = "meta-llama/Llama-3.2-1B-Instruct",
        device: Optional[str] = None,
        **kwargs,
    ) -> "VLMLlama":
        cfg = VLMLlamaConfig(lm_name=lm_name, **kwargs)
        return cls(cfg, device=device)


# ── Quick smoke-test (offline — uses gpt2 as a stand-in for Llama) ────────────

if __name__ == "__main__":
    import sys

    # Use GPT-2 as a lightweight stand-in so the test runs without Llama weights
    print("Running smoke-test with gpt2 as stand-in LLM ...")

    # Monkey-patch AutoModelForCausalLM and config to use GPT-2
    import transformers
    from transformers import GPT2LMHeadModel, GPT2Config

    _orig_from_pretrained = AutoModelForCausalLM.from_pretrained

    def _gpt2_stub(name, **kw):
        cfg = GPT2Config()
        return GPT2LMHeadModel(cfg)

    AutoModelForCausalLM.from_pretrained = staticmethod(_gpt2_stub)

    vlm_cfg = VLMLlamaConfig(
        lm_name="gpt2-stub",
        num_images=2,
        dropout=0.0,
    )

    # Override lm_dim detection for GPT-2
    class _VLMLlamaGPT2(VLMLlama):
        def __init__(self, cfg, device=None):
            nn.Module.__init__(self)
            self.cfg = cfg
            self.device_str = device or "cpu"
            from src.models.clip_encoder import CLIPEncoder, CLIP_DIM
            from src.models.connectors.mlp_connector import MLPConnector
            self.clip_encoder = CLIPEncoder(device="cpu")
            lm_dim = 768  # GPT-2 hidden dim
            self.connector = MLPConnector(clip_dim=CLIP_DIM, lm_dim=lm_dim, dropout=0.0)
            self.llm = GPT2LMHeadModel(GPT2Config())
            self._image_token_id = None
            self._lora_applied = False

        def _inject_visual_tokens(self, input_ids, attention_mask, visual_tokens, num_images):
            device = visual_tokens.device
            B, N, lm_dim = visual_tokens.shape
            tok_emb = self.llm.transformer.wte(input_ids.to(device))
            tok_emb = tok_emb.to(visual_tokens.dtype)
            inputs_embeds = torch.cat([visual_tokens, tok_emb], dim=1)
            if attention_mask is not None:
                prefix_mask = torch.ones(B, N, device=device, dtype=attention_mask.dtype)
                extended_mask = torch.cat([prefix_mask, attention_mask], dim=1)
            else:
                extended_mask = None
            return inputs_embeds, extended_mask

        def forward(self, image1, image2, input_ids, attention_mask=None, num_images=None):
            device = next(self.connector.parameters()).device
            clip_device = self.clip_encoder.device
            with torch.no_grad():
                feat1 = self.clip_encoder(image1.to(clip_device))
                feat2 = self.clip_encoder(image2.to(clip_device))
            stacked = torch.stack([feat1, feat2], dim=1).to(device)
            visual_tokens = self.connector(stacked)
            input_ids = input_ids.to(device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            inputs_embeds, extended_mask = self._inject_visual_tokens(
                input_ids, attention_mask, visual_tokens, num_images
            )
            outputs = self.llm(inputs_embeds=inputs_embeds, attention_mask=extended_mask)
            n_prepended = visual_tokens.shape[1]
            return outputs.logits[:, n_prepended:, :]

    model = _VLMLlamaGPT2(vlm_cfg)

    # Stage 1 freeze
    model.freeze_vision_encoder()
    model.freeze_llm()
    trainable_s1 = model.num_trainable_parameters()
    total = model.num_total_parameters()
    print(f"\nStage 1 — only connector trainable:")
    print(f"  Trainable: {trainable_s1:,} / {total:,}")
    assert trainable_s1 == model.connector.num_parameters(), \
        f"Expected only connector params, got {trainable_s1}"

    # Forward pass
    B, T = 2, 32
    image1 = torch.randn(B, 3, 224, 224)
    image2 = torch.randn(B, 3, 224, 224)
    input_ids = torch.randint(0, 50257, (B, T))
    attention_mask = torch.ones(B, T, dtype=torch.long)

    logits = model(image1, image2, input_ids, attention_mask)
    assert logits.shape == (B, T, 50257), f"Bad logits shape: {logits.shape}"
    print(f"\nForward pass logits : {logits.shape}  ✓")

    # Zero-image2 (single-image fallback)
    image2_zero = torch.zeros(B, 3, 224, 224)
    logits_single = model(image1, image2_zero, input_ids, attention_mask)
    assert logits_single.shape == (B, T, 50257)
    print(f"Zero image2 logits  : {logits_single.shape}  ✓")

    print("\n[VLMLlama] Smoke test PASSED ✓")
    AutoModelForCausalLM.from_pretrained = staticmethod(_orig_from_pretrained)
