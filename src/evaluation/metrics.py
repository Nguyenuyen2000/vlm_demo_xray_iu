"""
Evaluation metrics for generated radiology reports.

Computes:
  - BLEU-1 / BLEU-4   (via NLTK)
  - CIDEr             (via pycocoevalcap, falls back to simplified version)
  - ROUGE-L           (via rouge-score)

All functions accept lists of strings (hypotheses and references).

Also provides:
  - run_evaluation(): full eval loop over a DataLoader with a VLMLlama model
  - compare_stages(): print side-by-side Stage 1 vs Stage 2 vs ground truth
"""

from __future__ import annotations

import collections
import math
from pathlib import Path
from typing import Optional, TYPE_CHECKING

import torch
import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

if TYPE_CHECKING:
    from src.models.vlm_llama import VLMLlama
    from transformers import PreTrainedTokenizerBase

# Download required NLTK data (quiet — only on first run)
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)


# ── Tokenization ──────────────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer for report text."""
    return nltk.word_tokenize(text.lower())


# ── BLEU ──────────────────────────────────────────────────────────────────────

def compute_bleu(
    hypotheses: list[str],
    references: list[str],
) -> dict[str, float]:
    """
    Compute corpus-level BLEU-1 and BLEU-4.

    Args:
        hypotheses : list of generated report strings
        references : list of ground-truth report strings (1-ref per hypothesis)

    Returns:
        {"bleu1": float, "bleu4": float}
    """
    smooth = SmoothingFunction().method1
    tokenized_hyps = [_tokenize(h) for h in hypotheses]
    tokenized_refs = [[_tokenize(r)] for r in references]  # list of list of ref lists

    bleu1 = corpus_bleu(tokenized_refs, tokenized_hyps, weights=(1, 0, 0, 0), smoothing_function=smooth)
    bleu4 = corpus_bleu(tokenized_refs, tokenized_hyps, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)

    return {"bleu1": round(bleu1, 4), "bleu4": round(bleu4, 4)}


# ── ROUGE-L ───────────────────────────────────────────────────────────────────

def compute_rouge_l(
    hypotheses: list[str],
    references: list[str],
) -> dict[str, float]:
    """
    Compute mean ROUGE-L F1 over the corpus.

    Returns:
        {"rouge_l": float}
    """
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = [
            scorer.score(ref, hyp)["rougeL"].fmeasure
            for hyp, ref in zip(hypotheses, references)
        ]
        return {"rouge_l": round(sum(scores) / len(scores), 4) if scores else 0.0}
    except ImportError:
        return {"rouge_l": float("nan")}


# ── CIDEr (simplified) ────────────────────────────────────────────────────────

def _compute_cider_simple(
    hypotheses: list[str],
    references: list[str],
    n: int = 4,
) -> float:
    """
    Simplified corpus-level CIDEr-D approximation (without IDF weighting).
    Used as a fast fallback when pycocoevalcap is not available.
    """
    def ngrams(tokens: list[str], n: int) -> collections.Counter:
        return collections.Counter(
            tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)
        )

    def cider_sentence(hyp_tokens: list[str], ref_tokens: list[str]) -> float:
        total = 0.0
        for ng in range(1, n + 1):
            h_ng = ngrams(hyp_tokens, ng)
            r_ng = ngrams(ref_tokens, ng)
            if not h_ng or not r_ng:
                continue
            # Cosine similarity between n-gram count vectors
            intersection = sum((h_ng & r_ng).values())
            h_norm = math.sqrt(sum(v ** 2 for v in h_ng.values()))
            r_norm = math.sqrt(sum(v ** 2 for v in r_ng.values()))
            if h_norm > 0 and r_norm > 0:
                total += intersection / (h_norm * r_norm)
        return total / n

    scores = [
        cider_sentence(_tokenize(h), _tokenize(r))
        for h, r in zip(hypotheses, references)
    ]
    return round(sum(scores) / len(scores) * 10, 4) if scores else 0.0  # ×10 to match standard CIDEr scale


def compute_cider(
    hypotheses: list[str],
    references: list[str],
) -> dict[str, float]:
    """
    Compute CIDEr score, preferring pycocoevalcap if available.

    Returns:
        {"cider": float}
    """
    try:
        from pycocoevalcap.cider.cider import Cider
        scorer = Cider()
        gts = {i: [r] for i, r in enumerate(references)}
        res = {i: [h] for i, h in enumerate(hypotheses)}
        score, _ = scorer.compute_score(gts, res)
        return {"cider": round(score, 4)}
    except (ImportError, Exception):
        return {"cider": _compute_cider_simple(hypotheses, references)}


# ── Combined metrics ──────────────────────────────────────────────────────────

def compute_all_metrics(
    hypotheses: list[str],
    references: list[str],
) -> dict[str, float]:
    """
    Compute BLEU-1, BLEU-4, ROUGE-L, and CIDEr in one call.

    Args:
        hypotheses: list of generated strings
        references: list of ground-truth strings

    Returns:
        dict with keys: bleu1, bleu4, rouge_l, cider
    """
    assert len(hypotheses) == len(references), "hypotheses and references must have same length"

    metrics = {}
    metrics.update(compute_bleu(hypotheses, references))
    metrics.update(compute_rouge_l(hypotheses, references))
    metrics.update(compute_cider(hypotheses, references))
    return metrics


def print_metrics(metrics: dict[str, float], prefix: str = "") -> None:
    """Pretty-print a metrics dict."""
    label = f"[{prefix}] " if prefix else ""
    parts = "  ".join(f"{k.upper()}: {v:.4f}" for k, v in metrics.items())
    print(f"{label}{parts}")


# ── Full evaluation loop ──────────────────────────────────────────────────────

@torch.no_grad()
def run_evaluation(
    model: "VLMLlama",
    data_loader,
    tokenizer: "PreTrainedTokenizerBase",
    device: torch.device,
    max_new_tokens: int = 128,
    max_batches: Optional[int] = None,
    desc: str = "eval",
) -> tuple[dict[str, float], list[str], list[str]]:
    """
    Run full generation-based evaluation on a DataLoader.

    Args:
        model          : VLMLlama model (with LoRA applied if Stage 2)
        data_loader    : IUXRayDualDataset DataLoader
        tokenizer      : Llama-3.2 tokenizer
        device         : compute device
        max_new_tokens : max tokens to generate per sample
        max_batches    : cap on number of batches (None = all)
        desc           : label for progress prints

    Returns:
        metrics   : dict with bleu1, bleu4, rouge_l, cider
        hypotheses: list of generated strings
        references: list of ground-truth strings
    """
    model.eval()
    all_hyps: list[str] = []
    all_refs: list[str] = []

    for b_idx, batch in enumerate(data_loader):
        if max_batches is not None and b_idx >= max_batches:
            break

        image1     = batch["image1"].to(device)
        image2     = batch["image2"].to(device)
        input_ids  = batch["input_ids"].to(device)
        resp_mask  = batch["response_mask"]          # keep on CPU for indexing
        attn_mask  = batch["attention_mask"]

        B = image1.shape[0]

        # ── Decode references ─────────────────────────────────────────────────
        for b in range(B):
            ref_ids = input_ids[b][resp_mask[b].bool()].tolist()
            all_refs.append(tokenizer.decode(ref_ids, skip_special_tokens=True))

        # ── Generate hypotheses ───────────────────────────────────────────────
        connector_device = next(model.connector.parameters()).device
        embed_fn = (
            model.llm.base_model.model.model.embed_tokens
            if model._lora_applied
            else model.llm.model.embed_tokens
        )

        for b in range(B):
            # Instruction-only token IDs
            instr_mask = (resp_mask[b] == 0) & (attn_mask[b] == 1)
            instr_ids  = input_ids[b][instr_mask].unsqueeze(0)   # [1, I]
            instr_attn = torch.ones_like(instr_ids)

            # Visual tokens
            i1 = image1[b : b + 1]
            i2 = image2[b : b + 1]
            feat1 = model.clip_encoder(i1.to(model.clip_encoder.device))
            feat2 = model.clip_encoder(i2.to(model.clip_encoder.device))
            stacked       = torch.stack([feat1, feat2], dim=1).to(connector_device)
            visual_tokens = model.connector(stacked)                # [1, 2, D]

            vis_mask      = torch.ones(1, visual_tokens.shape[1],
                                       device=connector_device, dtype=torch.long)
            tok_emb        = embed_fn(instr_ids.to(connector_device))
            tok_emb        = tok_emb.to(visual_tokens.dtype)
            inputs_embeds  = torch.cat([visual_tokens, tok_emb], dim=1)
            full_attn      = torch.cat([vis_mask, instr_attn.to(connector_device)], dim=1)

            out_ids = model.llm.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=full_attn,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            new_ids = out_ids[0][inputs_embeds.shape[1]:]
            all_hyps.append(tokenizer.decode(new_ids, skip_special_tokens=True))

        if (b_idx + 1) % 10 == 0:
            print(f"  [{desc}] {b_idx + 1} batches processed ...")

    metrics = compute_all_metrics(all_hyps, all_refs) if all_hyps else {}
    return metrics, all_hyps, all_refs


# ── Stage comparison ──────────────────────────────────────────────────────────

def compare_stages(
    hyps_stage1: list[str],
    hyps_stage2: list[str],
    references:  list[str],
    n_samples:   int = 5,
) -> None:
    """
    Print a side-by-side comparison table of Stage 1, Stage 2, and ground truth.

    Args:
        hyps_stage1 : generated strings from Stage 1 model
        hyps_stage2 : generated strings from Stage 2 model
        references  : ground-truth strings
        n_samples   : number of examples to display
    """
    print("\n" + "=" * 80)
    print("  STAGE COMPARISON")
    print("=" * 80)

    metrics1 = compute_all_metrics(hyps_stage1, references)
    metrics2 = compute_all_metrics(hyps_stage2, references)

    print("\nCorpus-level metrics:")
    print(f"  {'Metric':<12}  {'Stage 1':>10}  {'Stage 2':>10}  {'Delta':>10}")
    print(f"  {'-'*12}  {'-'*10}  {'-'*10}  {'-'*10}")
    for key in ("bleu1", "bleu4", "rouge_l", "cider"):
        v1 = metrics1.get(key, float("nan"))
        v2 = metrics2.get(key, float("nan"))
        delta = v2 - v1
        arrow = "↑" if delta > 0 else ("↓" if delta < 0 else "=")
        print(f"  {key.upper():<12}  {v1:>10.4f}  {v2:>10.4f}  {arrow}{abs(delta):>9.4f}")

    print(f"\nQualitative examples (first {n_samples}):")
    print("-" * 80)
    for i in range(min(n_samples, len(references))):
        print(f"\n[Sample {i+1}]")
        print(f"  Ground Truth : {references[i][:200]}")
        print(f"  Stage 1      : {hyps_stage1[i][:200]}")
        print(f"  Stage 2      : {hyps_stage2[i][:200]}")
    print("=" * 80)


# ── Quick verification ────────────────────────────────────────────────────────

if __name__ == "__main__":
    hyps = [
        "no acute cardiopulmonary abnormality",
        "the heart size is normal bilateral pleural effusions are present",
    ]
    refs = [
        "no acute cardiopulmonary process",
        "heart size is normal there are bilateral pleural effusions",
    ]
    metrics = compute_all_metrics(hyps, refs)
    print_metrics(metrics, prefix="Test")
    assert "bleu4" in metrics and "cider" in metrics

    # compare_stages smoke test
    compare_stages(hyps, hyps, refs, n_samples=1)

    print("[metrics] Smoke test PASSED ✓")
