"""
End-to-end VLM demo script (v2): two-stage training on IU X-Ray.

Runs the complete pipeline sequentially:
  Step 0  — Preprocess XML reports → JSONL (skipped if already done)
  Step 1  — Stage 1: Feature Alignment (projector-only training)
  Step 2  — Stage 2: LoRA Instruction Fine-tuning
  Step 3  — Final evaluation: BLEU/ROUGE-L/CIDEr on test set
             + side-by-side Stage 1 vs Stage 2 comparison

Usage:
    # Full demo (all steps)
    python scripts/run_demo_v2.py --data_root data/

    # Skip preprocessing if JSONL already exists
    python scripts/run_demo_v2.py --data_root data/ --skip_preprocess

    # Quick smoke run: 1 epoch, small batch, overfit-batch tests only
    python scripts/run_demo_v2.py --data_root data/ --quick

    # Custom configs
    python scripts/run_demo_v2.py \\
        --data_root data/ \\
        --stage1_config configs/stage1_alignment.yaml \\
        --stage2_config configs/stage2_lora.yaml
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


# ── Helpers ───────────────────────────────────────────────────────────────────

PYTHON = sys.executable   # use the same interpreter that launched this script


def _banner(title: str) -> None:
    width = 64
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def _run(cmd: list[str], step_name: str) -> None:
    """Run a subprocess command; raise on failure."""
    print(f"\n[demo] Running: {' '.join(cmd)}")
    t0     = time.time()
    result = subprocess.run(cmd, check=False)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"\n[demo] ✗ {step_name} FAILED (exit code {result.returncode})")
        sys.exit(result.returncode)
    print(f"[demo] ✓ {step_name} done  ({elapsed:.0f}s)")


def _jsonl_exists(data_root: Path) -> bool:
    return all(
        (data_root / f"instruction_{split}.jsonl").exists()
        for split in ("train", "val", "test")
    )


# ── Steps ─────────────────────────────────────────────────────────────────────

def step0_preprocess(data_root: Path, seed: int) -> None:
    _banner("Step 0 — Preprocess XML → JSONL")
    if _jsonl_exists(data_root):
        print(f"[demo] JSONL files already exist in {data_root} — skipping preprocessing.")
        return
    _run([
        PYTHON, "scripts/preprocess_xml_to_jsonl.py",
        "--data_root", str(data_root),
        "--output_dir", str(data_root),
        "--seed", str(seed),
    ], "Preprocessing")


def step1_stage1(stage1_config: str, extra_args: list[str]) -> None:
    _banner("Step 1 — Stage 1: Feature Alignment")
    _run([
        PYTHON, "-m", "src.training.stage1_alignment",
        "--config", stage1_config,
        *extra_args,
    ], "Stage 1 training")


def step2_stage2(stage2_config: str, extra_args: list[str]) -> None:
    _banner("Step 2 — Stage 2: LoRA Instruction Fine-tuning")
    _run([
        PYTHON, "-m", "src.training.stage2_lora_finetune",
        "--config", stage2_config,
        *extra_args,
    ], "Stage 2 training")


def step3_evaluate(
    data_root: Path,
    stage1_ckpt: Path,
    stage2_ckpt_dir: Path,
    lm_name: str,
    max_batches: int,
) -> None:
    _banner("Step 3 — Final Evaluation")

    import torch
    from transformers import AutoTokenizer
    from src.data.iu_xray_dual import build_dual_dataloaders
    from src.models.vlm_llama import VLMLlama, VLMLlamaConfig
    from src.evaluation.metrics import run_evaluation, compare_stages, print_metrics

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[eval] device={device}")

    # ── Data ─────────────────────────────────────────────────────────────────
    _, _, test_loader = build_dual_dataloaders(
        jsonl_dir=data_root,
        tokenizer_name=lm_name,
        max_token_len=256,
        batch_size=4,
        num_workers=2,
    )
    tokenizer = AutoTokenizer.from_pretrained(lm_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Stage 1 model ─────────────────────────────────────────────────────────
    print("\n[eval] Loading Stage 1 model ...")
    cfg1  = VLMLlamaConfig(lm_name=lm_name, num_images=2)
    mdl1  = VLMLlama(cfg1, device=str(device))
    mdl1.freeze_vision_encoder()
    mdl1.freeze_llm()
    if stage1_ckpt.exists():
        mdl1.load_connector(str(stage1_ckpt))
    mdl1.connector = mdl1.connector.to(device)

    print("[eval] Evaluating Stage 1 on test set ...")
    metrics1, hyps1, refs = run_evaluation(
        mdl1, test_loader, tokenizer, device,
        max_batches=max_batches, desc="stage1",
    )
    print("\nStage 1 test metrics:")
    print_metrics(metrics1, prefix="Stage1")

    # Clean up GPU memory before loading Stage 2
    del mdl1
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ── Stage 2 model ─────────────────────────────────────────────────────────
    print("\n[eval] Loading Stage 2 model (with LoRA) ...")
    cfg2  = VLMLlamaConfig(
        lm_name=lm_name,
        num_images=2,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
    )
    mdl2  = VLMLlama(cfg2, device=str(device))
    mdl2.freeze_vision_encoder()
    mdl2.freeze_llm()

    connector_ckpt = stage2_ckpt_dir / "connector.pt"
    lora_dir       = stage2_ckpt_dir / "lora_adapters"
    if connector_ckpt.exists():
        mdl2.load_connector(str(connector_ckpt))
    mdl2.apply_lora()
    if lora_dir.exists():
        from peft import PeftModel
        mdl2.llm = PeftModel.from_pretrained(
            mdl2.llm.base_model.model if mdl2._lora_applied else mdl2.llm,
            str(lora_dir),
        )
    mdl2.connector = mdl2.connector.to(device)

    print("[eval] Evaluating Stage 2 on test set ...")
    # Re-build test_loader (iterator was consumed above)
    _, _, test_loader2 = build_dual_dataloaders(
        jsonl_dir=data_root, tokenizer_name=lm_name,
        max_token_len=256, batch_size=4, num_workers=2,
    )
    metrics2, hyps2, _ = run_evaluation(
        mdl2, test_loader2, tokenizer, device,
        max_batches=max_batches, desc="stage2",
    )
    print("\nStage 2 test metrics:")
    print_metrics(metrics2, prefix="Stage2")

    # ── Comparison ────────────────────────────────────────────────────────────
    compare_stages(hyps1, hyps2, refs, n_samples=5)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end VLM demo: preprocess → Stage 1 → Stage 2 → eval."
    )
    parser.add_argument("--data_root",       type=str, default="data/")
    parser.add_argument("--stage1_config",   type=str, default="configs/stage1_alignment.yaml")
    parser.add_argument("--stage2_config",   type=str, default="configs/stage2_lora.yaml")
    parser.add_argument("--lm_name",         type=str,
                        default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--stage1_ckpt",     type=str,
                        default="checkpoints/stage1/stage1_best.pt",
                        help="Stage 1 best checkpoint (for final eval)")
    parser.add_argument("--stage2_ckpt_dir", type=str,
                        default="checkpoints/stage2/stage2_best",
                        help="Stage 2 best checkpoint directory (for final eval)")
    parser.add_argument("--seed",            type=int, default=42)
    parser.add_argument("--eval_batches",    type=int, default=50,
                        help="Max test batches for final evaluation")
    parser.add_argument("--skip_preprocess", action="store_true",
                        help="Skip XML→JSONL step if files already exist")
    parser.add_argument("--skip_stage1",     action="store_true",
                        help="Skip Stage 1 training (use existing checkpoint)")
    parser.add_argument("--skip_stage2",     action="store_true",
                        help="Skip Stage 2 training (use existing checkpoint)")
    parser.add_argument("--skip_eval",       action="store_true",
                        help="Skip final evaluation step")
    parser.add_argument("--quick",           action="store_true",
                        help="Quick smoke run: overfit-batch tests, 1 epoch each")
    args = parser.parse_args()

    data_root       = Path(args.data_root)
    stage1_ckpt     = Path(args.stage1_ckpt)
    stage2_ckpt_dir = Path(args.stage2_ckpt_dir)

    # Quick-mode overrides
    stage1_extra = []
    stage2_extra = []
    if args.quick:
        stage1_extra = ["--epochs", "1", "--batch_size", "4", "--overfit_batch"]
        stage2_extra = ["--epochs", "1", "--batch_size", "2", "--overfit_batch"]

    demo_start = time.time()
    _banner("VLM Demo v2 — IU X-Ray Two-Stage Training")
    print(f"  data_root       : {data_root}")
    print(f"  stage1_config   : {args.stage1_config}")
    print(f"  stage2_config   : {args.stage2_config}")
    print(f"  quick mode      : {args.quick}")

    # Step 0 — Preprocess
    if not args.skip_preprocess:
        step0_preprocess(data_root, args.seed)

    # Step 1 — Stage 1
    if not args.skip_stage1:
        step1_stage1(args.stage1_config, stage1_extra)

    # Step 2 — Stage 2
    if not args.skip_stage2:
        step2_stage2(args.stage2_config, stage2_extra)

    # Step 3 — Evaluation
    if not args.skip_eval:
        step3_evaluate(
            data_root=data_root,
            stage1_ckpt=stage1_ckpt,
            stage2_ckpt_dir=stage2_ckpt_dir,
            lm_name=args.lm_name,
            max_batches=args.eval_batches,
        )

    total = time.time() - demo_start
    _banner(f"Demo Complete  ({total/60:.1f} min)")


if __name__ == "__main__":
    main()
