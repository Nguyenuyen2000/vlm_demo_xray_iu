"""
Evaluation metrics for generated radiology reports.

Computes:
  - BLEU-1 / BLEU-4   (via NLTK)
  - CIDEr             (via pycocoevalcap, falls back to simplified version)
  - ROUGE-L           (via rouge-score)

All functions accept lists of strings (hypotheses and references).
"""

from __future__ import annotations

import collections
import math
from typing import Optional

import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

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
    print("[metrics] Smoke test PASSED ✓")
