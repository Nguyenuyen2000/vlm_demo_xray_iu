"""
Pretrained language decoder — wraps a HuggingFace causal LM (default: GPT-2).

Keeps the same forward / generate interface as the original custom decoder so
downstream training code requires only minimal tokenizer-related changes.

Visual prefix injection:
  - Token embeddings and visual prefix are concatenated along the sequence dim
  - Passed to the model via inputs_embeds (no positional offset needed)
  - Only text-position logits are returned from forward()
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PretrainedLanguageDecoder(nn.Module):
    """
    HuggingFace pretrained causal language decoder (default: GPT-2).

    During training:
      - Receives an optional visual_prefix [B, P, D] from the connector
      - Concatenates prefix with token embeddings via inputs_embeds
      - Returns logits only for the text token positions [B, T, vocab_size]

    During inference:
      - Autoregressive generation via generate()
    """

    def __init__(self, model_name: str = "gpt2") -> None:
        super().__init__()
        from transformers import GPT2LMHeadModel
        self.model_name = model_name
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        self.hidden_dim = self.model.config.n_embd
        self.vocab_size = self.model.config.vocab_size

    def forward(
        self,
        input_ids: torch.Tensor,
        visual_prefix: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            input_ids     : [B, T] token IDs
            visual_prefix : [B, P, hidden_dim] from vision connector (optional)
            attention_mask: [B, T] — 1 = valid, 0 = padding

        Returns:
            logits        : [B, T, vocab_size]
        """
        # Move inputs to the model's embedding device
        embed_device = self.model.transformer.wte.weight.device
        input_ids = input_ids.to(embed_device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(embed_device)

        tok_emb = self.model.transformer.wte(input_ids)  # [B, T, D]

        if visual_prefix is not None:
            B = input_ids.shape[0]
            prefix_len = visual_prefix.shape[1]
            visual_prefix = visual_prefix.to(embed_device)
            inputs_embeds = torch.cat([visual_prefix, tok_emb], dim=1)  # [B, P+T, D]
            if attention_mask is not None:
                prefix_mask = torch.ones(
                    B, prefix_len,
                    device=embed_device,
                    dtype=attention_mask.dtype,
                )
                extended_mask = torch.cat([prefix_mask, attention_mask], dim=1)
            else:
                extended_mask = None
        else:
            prefix_len = 0
            inputs_embeds = tok_emb
            extended_mask = attention_mask

        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=extended_mask,
        )
        logits = outputs.logits  # [B, P+T, vocab_size]

        if prefix_len > 0:
            logits = logits[:, prefix_len:, :]  # [B, T, vocab_size]

        return logits

    @torch.no_grad()
    def generate(
        self,
        visual_prefix: Optional[torch.Tensor],
        bos_token_id: int,
        eos_token_id: int,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_k: int = 50,
        device: Optional[torch.device] = None,
    ) -> list[list[int]]:
        """
        Greedy / top-k autoregressive generation.

        Args:
            visual_prefix : [B, P, D] or None
            bos_token_id  : start-of-sequence token
            eos_token_id  : end-of-sequence token
            max_new_tokens: maximum tokens to generate
            temperature   : sampling temperature (1.0 = no change)
            top_k         : if >0 apply top-k sampling; else greedy

        Returns:
            List of token ID lists (one per batch item), EOS-stripped.
        """
        self.eval()
        if device is None:
            device = self.model.transformer.wte.weight.device

        B = visual_prefix.shape[0] if visual_prefix is not None else 1
        generated = torch.full((B, 1), bos_token_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        if visual_prefix is not None:
            visual_prefix = visual_prefix.to(device)

        for _ in range(max_new_tokens):
            tok_emb = self.model.transformer.wte(generated)  # [B, curr_len, D]

            if visual_prefix is not None:
                inputs_embeds = torch.cat([visual_prefix, tok_emb], dim=1)
            else:
                inputs_embeds = tok_emb

            outputs = self.model(inputs_embeds=inputs_embeds)
            next_logits = outputs.logits[:, -1, :] / max(temperature, 1e-8)

            if top_k > 0:
                topk_vals, _ = torch.topk(next_logits, top_k, dim=-1)
                threshold = topk_vals[:, -1].unsqueeze(-1)
                next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, 1)  # [B, 1]

            generated = torch.cat([generated, next_token], dim=1)
            finished |= (next_token.squeeze(-1) == eos_token_id)
            if finished.all():
                break

        results = []
        for row in generated.tolist():
            ids = []
            for tok in row[1:]:  # skip BOS
                if tok == eos_token_id:
                    break
                ids.append(tok)
            results.append(ids)

        return results

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# Alias kept for any code that still imports LanguageDecoder by name
LanguageDecoder = PretrainedLanguageDecoder


# ── Quick verification ────────────────────────────────────────────────────────

if __name__ == "__main__":
    model = PretrainedLanguageDecoder("gpt2")
    print(f"Parameters : {model.num_parameters():,}")
    print(f"hidden_dim : {model.hidden_dim}")
    print(f"vocab_size : {model.vocab_size}")

    B, T, P = 2, 32, 8
    input_ids = torch.randint(0, 100, (B, T))
    visual_prefix = torch.randn(B, P, model.hidden_dim)
    logits = model(input_ids, visual_prefix=visual_prefix)
    assert logits.shape == (B, T, model.vocab_size), f"Bad shape: {logits.shape}"
    print(f"Logits shape   : {logits.shape}  ✓")

    logits2 = model(input_ids)
    assert logits2.shape == (B, T, model.vocab_size)
    print(f"No-prefix shape: {logits2.shape}  ✓")
    print("[PretrainedLanguageDecoder] Smoke test PASSED ✓")
