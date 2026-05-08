# VLM Demo v2 — Two-Stage LoRA Training on IU X-Ray

A full training pipeline demonstrating a LLaVA-style **Vision-Language Model** on the
[IU X-Ray dataset](https://openi.nlm.nih.gov/faq), using a realistic two-stage strategy:

| Stage | What trains | What freezes |
|-------|-------------|--------------|
| **Stage 1 — Feature Alignment** | MLP Projector only | CLIP encoder + Llama LLM |
| **Stage 2 — LoRA Fine-tuning** | MLP Projector + LoRA adapters on LLM | CLIP encoder (base LLM weights frozen) |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Input: frontal X-ray + lateral X-ray (+ instruction text)  │
└──────────────────────────┬──────────────────────────────────┘
                           │
              ┌────────────▼────────────┐
              │   CLIP ViT-B/32          │  ← always frozen
              │   (openai/clip)          │    512-dim features
              └────────────┬────────────┘
                           │  2 × [B, 512]  (frontal & lateral)
              ┌────────────▼────────────┐
              │   MLP Projector          │  ← trains in both stages
              │   512 → 2048, 2 layers   │    shared weights for both images
              └────────────┬────────────┘
                           │  2 × [B, 1, 2048] → prepended as visual prefix
              ┌────────────▼────────────┐
              │   Llama-3.2-1B-Instruct  │  ← Stage 1: fully frozen
              │   (meta-llama)           │    Stage 2: LoRA on 7 linear types
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │   Generated Report       │
              └─────────────────────────┘
```

**LoRA targets (Stage 2):** `q_proj`, `k_proj`, `v_proj`, `o_proj`,
`gate_proj`, `up_proj`, `down_proj` — rank 16, α 32.

---

## Dataset

**IU X-Ray** — Indiana University Chest X-Ray Collection  
~3,955 radiology reports paired with ~7,470 chest X-ray images (frontal + lateral).

Each sample in the processed JSONL:
```json
{
  "uid": "2",
  "image1_path": "data/images/CXR2_IM-0652-1001.png",
  "image2_path": "data/images/CXR2_IM-0652-2001.png",
  "num_images": 2,
  "instruction": "Frontal View: <image>\nLateral View: <image>\nDescribe the findings in this chest X-ray.",
  "output": "The heart size is normal. ..."
}
```

Missing lateral views → `image2_path: null` → zero-padded CLIP feature at runtime.

---

## Quickstart

### 0. Prerequisites

```bash
# Install dependencies
pip install -r requirements.txt

# Log in to HuggingFace (required for gated Llama model)
huggingface-cli login

# Download IU X-Ray dataset to data/
# Images → data/images/
# Reports XML → data/ecgen-radiology/
```

### 1. End-to-end demo (one command)

```bash
# Full pipeline: preprocess → Stage 1 → Stage 2 → evaluation
python scripts/run_demo_v2.py --data_root data/

# Quick smoke test (overfit mode, no real data needed)
python scripts/run_demo_v2.py --data_root data/ --quick

# Skip steps already completed
python scripts/run_demo_v2.py cd--data_root data/ --skip_preprocess --skip_stage1
```

### 2. Run stages individually

```bash
# Step 0: Preprocess XML → JSONL
python scripts/preprocess_xml_to_jsonl.py \
    --xml_dir data/ecgen-radiology \
    --image_dir data/images \
    --output_dir data/processed

# Step 1: Feature Alignment (trains projector only, ~3 epochs)
PYTHONPATH=. python src/training/stage1_alignment.py \
    --config configs/stage1_alignment.yaml

# Step 2: LoRA Fine-tuning (trains projector + LoRA, ~5 epochs)
PYTHONPATH=. python src/training/stage2_lora_finetune.py \
    --config configs/stage2_lora.yaml \
    --stage1_checkpoint checkpoints/stage1/stage1_best.pt
```

### 3. Inference on a new X-ray

```bash
# Stage 2 (recommended) — dual image
python scripts/infer_v2.py \
    --img1 data/images/CXR123_IM-XXXX-1001.png \
    --img2 data/images/CXR123_IM-XXXX-2001.png \
    --stage 2 \
    --stage2_ckpt_dir checkpoints/stage2/stage2_best

# Stage 1 — single image fallback
python scripts/infer_v2.py \
    --img1 data/images/CXR123_IM-XXXX-1001.png \
    --stage 1 \
    --stage1_ckpt checkpoints/stage1/stage1_best.pt
```

---

## Project Structure

```
vlm_demo/
├── configs/
│   ├── stage1_alignment.yaml      # Stage 1 hyperparams (lr=1e-3, epochs=3)
│   └── stage2_lora.yaml           # Stage 2 hyperparams (lr=2e-4, rank=16, epochs=5)
├── src/
│   ├── data/
│   │   └── iu_xray_dual.py        # Dual-image Dataset + build_dual_dataloaders()
│   ├── models/
│   │   ├── clip_encoder.py        # CLIP ViT-B/32 wrapper (fp32 on CPU, fp16 on CUDA)
│   │   ├── vlm_llama.py           # VLMLlama: CLIP + MLP + Llama; freeze/LoRA helpers
│   │   └── connectors/
│   │       └── mlp_connector.py   # 2-layer MLP, shared weights, 512→2048
│   ├── training/
│   │   ├── stage1_alignment.py    # Stage 1 loop: masked CE, warmup+cosine, bf16
│   │   └── stage2_lora_finetune.py # Stage 2 loop: two param groups, BLEU/ROUGE val
│   └── evaluation/
│       └── metrics.py             # BLEU-1/4, ROUGE-L, CIDEr; run_evaluation(); compare_stages()
└── scripts/
    ├── preprocess_xml_to_jsonl.py  # XML → JSONL with 80/10/10 split
    ├── run_demo_v2.py              # End-to-end pipeline runner
    └── infer_v2.py                 # CLI inference (--img1, --img2, --stage 1|2)
```

---

## Training Configs

### Stage 1 — Feature Alignment (`configs/stage1_alignment.yaml`)

| Parameter | Value |
|-----------|-------|
| Learning rate | `1e-3` |
| Epochs | `3` |
| Batch size | `8` |
| Scheduler | Linear warmup (10%) → Cosine decay |
| Precision | `bf16` (fp16 fallback, fp32 CPU) |
| Gradient checkpointing | Yes |
| Trainable params | MLP Projector only |

### Stage 2 — LoRA Fine-tuning (`configs/stage2_lora.yaml`)

| Parameter | Value |
|-----------|-------|
| Learning rate (connector) | `2e-4` |
| Learning rate (LoRA) | `1e-4` (× 0.5) |
| Epochs | `5` |
| Batch size | `4` |
| LoRA rank | `16` |
| LoRA alpha | `32` |
| LoRA dropout | `0.05` |
| LoRA targets | all 7 linear layer types |
| Trainable params | MLP Projector + LoRA adapters |

---

## Checkpoints

| File | Saved by | Contents |
|------|----------|----------|
| `checkpoints/stage1/stage1_best.pt` | Stage 1 | Full `VLMLlama` state dict |
| `checkpoints/stage2/stage2_best/connector.pt` | Stage 2 | Projector weights only |
| `checkpoints/stage2/stage2_best/lora_adapters/` | Stage 2 | PEFT `save_pretrained` format |
| `checkpoints/stage2/stage2_best/train_config.json` | Stage 2 | Hyperparams snapshot |

---

## Key Design Decisions

**Dual-image fusion** — Both CLIP features are projected independently through the
shared MLP connector, then prepended as a 2-token visual prefix to the LLM input.
No cross-image attention; the LLM learns to fuse views implicitly.

**Missing lateral view** — Zero tensor is passed as the CLIP feature. This produces
a near-zero visual token that signals an absent view rather than injecting noise.

**Masked CE loss** — Loss is computed only on response tokens (`response_mask`).
Instruction prefix tokens are masked out to prevent the model from memorising prompts.

**LoRA application order** — `freeze_llm()` → `load_connector()` → `apply_lora()` →
`unfreeze_connector()`. Reversing this order can corrupt base-weight gradient state.

---

## Environment

```
Python ≥ 3.10
PyTorch ≥ 2.0
transformers ≥ 4.38
peft ≥ 0.9
accelerate ≥ 0.27
openai-clip (from GitHub)
pycocoevalcap ≥ 1.2
```

Tested on: NVIDIA RTX 3060 Ti (8 GB) + RTX 3060 (12 GB).  
conda env: `vlm_demo` at `/home/uyenntb/miniconda3/envs/vlm_demo/`

---

## Differences from v1

| | v1 | v2 |
|--|----|----|
| LLM | Custom GPT-2 (trained from scratch) | `meta-llama/Llama-3.2-1B-Instruct` |
| Training stages | 3 (pretrain → instruction tune → RLHF) | 2 (alignment → LoRA fine-tune) |
| Images per sample | 1 | 2 (frontal + lateral) |
| Parameter efficiency | Full fine-tune | LoRA (rank 16) |
| Instruction format | Simple template | `<image>` placeholders inline |
| Alignment | PPO reward model | N/A (LoRA instruction tuning) |
