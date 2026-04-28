# Plan: VLM Demo — 3-Stage Training on IU X-Ray

## Objective
Build and demonstrate a complete Vision-Language Model (VLM) training pipeline on the IU X-Ray dataset, showcasing the three canonical training stages: **Pretraining**, **Instruction Tuning**, and **Alignment Tuning (RLHF/PPO)**. The model generates radiology reports from chest X-ray images.

## Architecture Overview

| Component | Choice |
|-----------|--------|
| Vision Encoder | Pretrained CLIP ViT-B/32 (frozen throughout) |
| Vision-Language Connector | **User-selectable**: Linear MLP _or_ Q-Former (BLIP-2 style) |
| Language Decoder | Custom GPT-2-style transformer (trained from scratch, ~117M params) |
| Alignment | RLHF with PPO (TRL library) |
| Dataset | IU X-Ray (~3,955 reports, ~7,470 images) |
| Hardware | RTX 3060 Ti (8 GB) + RTX 3060 (12 GB) |

## Success Criteria
- [ ] All 3 training stages run end-to-end without errors
- [ ] Stage 1 (Pretraining): train/val loss converges; BLEU-4 > 0.05 on test set
- [ ] Stage 2 (Instruction Tuning): BLEU-4 improves ≥ 20% over Stage 1 on test set
- [ ] Stage 3 (Alignment): PPO reward signal is stable; win-rate > 55% vs Stage 2 baseline
- [ ] Both connector types (MLP and Q-Former) are selectable via config flag
- [ ] A single demo script shows all 3 stages sequentially

---

## Work Breakdown

### Wave 1: Project Setup & Data Pipeline
- **Task 1.1** — Scaffold project structure: `src/`, `configs/`, `data/`, `checkpoints/`, `scripts/` | Output: directory tree + `requirements.txt` | Acceptance: `python -c "import torch, clip, transformers"` passes
- **Task 1.2** — IU X-Ray data loader: download dataset, parse XML reports, split train/val/test (80/10/10), return `(image_tensor, report_text)` pairs | Output: `src/data/iu_xray.py` | Acceptance: loader returns correct shapes; split sizes printed
- **Task 1.3** — CLIP feature extractor wrapper (frozen): batch-encode images → visual feature tensors, cache to disk for speed | Output: `src/models/clip_encoder.py` + cached `.pt` files | Acceptance: extracted features shape `[N, 512]` for ViT-B/32

### Wave 2: Model Architecture (from scratch)
- **Task 2.1** — Custom GPT-2-style language decoder: configurable layers/heads/dim, causal attention, learnable token embeddings | Output: `src/models/language_decoder.py` | Acceptance: forward pass on random tokens, no gradient errors
- **Task 2.2** — Linear MLP connector: 2-layer MLP mapping CLIP dim → LM hidden dim, with LayerNorm | Output: `src/models/connectors/mlp_connector.py` | Acceptance: output shape matches LM embedding dim
- **Task 2.3** — Q-Former connector (BLIP-2 style): fixed learnable query tokens, cross-attention over CLIP features, FFN | Output: `src/models/connectors/qformer_connector.py` | Acceptance: output shape `[B, num_queries, lm_hidden_dim]`
- **Task 2.4** — `VLMModel` wrapper: assembles CLIP + chosen connector + LM; config flag `connector_type: mlp | qformer` | Output: `src/models/vlm.py` | Acceptance: full forward pass from image → logits works for both connector types

### Wave 3: Stage 1 — Pretraining
- **Task 3.1** — Pretraining config: YAML with hyperparams (lr, batch_size, epochs, connector_type, etc.) | Output: `configs/pretrain.yaml` | Acceptance: loaded cleanly by training script
- **Task 3.2** — Pretraining training loop: train connector + LM decoder (CLIP frozen); teacher-forcing on report tokens; mixed precision (fp16); gradient checkpointing | Output: `src/training/pretrain.py` | Acceptance: 1-batch overfit test passes (loss < 0.5 in 20 steps)
- **Task 3.3** — Pretraining evaluation: BLEU-1/4 + CIDEr on val set; generate sample reports | Output: `src/evaluation/metrics.py` + logged results | Acceptance: metrics computed without error; sample reports are coherent text

### Wave 4: Stage 2 — Instruction Tuning
- **Task 4.1** — Instruction dataset builder: wrap IU X-Ray reports into instruction-following format (e.g., `"Describe the findings in this X-ray."` → report); save as JSONL | Output: `src/data/instruction_dataset.py` + `data/instruction_train.jsonl` | Acceptance: 3+ instruction templates; dataset length matches train split
- **Task 4.2** — Instruction tuning loop: load Stage 1 checkpoint; fine-tune full model (or LoRA on LM); instruction-masked loss (only compute loss on response tokens) | Output: `src/training/instruction_tune.py` | Acceptance: loss on instruction format lower than pretraining loss
- **Task 4.3** — Instruction tuning evaluation: run same BLEU/CIDEr metrics + qualitative comparison vs Stage 1 outputs | Output: updated `src/evaluation/metrics.py` + comparison table | Acceptance: BLEU-4 ≥ 20% improvement over Stage 1 checkpoint

### Wave 5: Stage 3 — Alignment Tuning (RLHF/PPO)
- **Task 5.1** — Preference data construction: generate 2 candidate reports per image (Stage 2 model with different temperatures); produce `chosen`/`rejected` pairs (rule-based scoring: length, medical keyword coverage) | Output: `src/data/preference_dataset.py` + `data/preference_pairs.jsonl` | Acceptance: dataset has ≥ 500 preference pairs
- **Task 5.2** — Reward model: small transformer classifier trained on preference pairs to score (image, report) quality | Output: `src/models/reward_model.py` + `src/training/train_reward_model.py` | Acceptance: reward model accuracy > 65% on held-out preference pairs
- **Task 5.3** — PPO training loop (using TRL): load Stage 2 policy; use reward model as scoring function; KL penalty to prevent reward hacking | Output: `src/training/ppo_train.py` + `configs/ppo.yaml` | Acceptance: PPO reward increases over training steps; KL divergence stays bounded
- **Task 5.4** — Alignment evaluation: win-rate comparison (Stage 3 vs Stage 2) using reward model scores; generate qualitative report comparison | Output: `scripts/evaluate_alignment.py` + results log | Acceptance: win-rate > 55%

### Wave 6: Demo & Integration
- **Task 6.1** — End-to-end demo script: sequentially runs pretraining → instruction tuning → alignment tuning with minimal flags; prints stage summaries and sample outputs | Output: `scripts/run_demo.py` | Acceptance: runs all 3 stages in one command
- **Task 6.2** — README with architecture diagram (ASCII or Mermaid), stage descriptions, and quickstart commands | Output: `README.md` | Acceptance: a new reader can reproduce the demo in < 5 commands
- **Task 6.3** — Inference script: load any stage checkpoint, run on a new X-ray image, print generated report | Output: `scripts/infer.py` | Acceptance: produces a report for any test image

---

## Risks

| Risk | Likelihood | Mitigation |
|------|------------|------------|
| OOM on 3060 Ti (8 GB) during PPO | High | Use gradient checkpointing + fp16 + small batch size (2–4); run PPO on 3060 (12 GB) |
| IU X-Ray dataset too small for meaningful RLHF | Medium | Use rule-based preference scoring + data augmentation to expand preference pairs |
| Q-Former complexity slows training significantly | Medium | Default to MLP for demo; Q-Former as optional `--connector qformer` flag |
| BLEU metrics low due to medical vocabulary | Low | Use domain-specific tokenization; report CIDEr alongside BLEU |
| PPO instability (reward hacking) | Medium | Apply KL penalty (β=0.1); clip rewards; monitor KL divergence |

## Dependencies
- **Requires**: Python ≥3.10, PyTorch ≥2.0, `openai/clip`, `transformers`, `trl` (TRL for PPO), `pycocoevalcap` (metrics), `nltk`
- **Dataset**: IU X-Ray from [Open-I Indiana University](https://openi.nlm.nih.gov/faq) (free download)
- **Unblocks**: Future stages — quantization/serving, web demo (Gradio), multi-modal chat

## File Structure
```
vlm_demo/
├── configs/
│   ├── pretrain.yaml
│   ├── instruction_tune.yaml
│   └── ppo.yaml
├── data/                        # (gitignored) raw + processed data
├── checkpoints/                 # (gitignored) model checkpoints
├── src/
│   ├── data/
│   │   ├── iu_xray.py           # base dataset loader
│   │   ├── instruction_dataset.py
│   │   └── preference_dataset.py
│   ├── models/
│   │   ├── clip_encoder.py
│   │   ├── language_decoder.py
│   │   ├── connectors/
│   │   │   ├── mlp_connector.py
│   │   │   └── qformer_connector.py
│   │   ├── vlm.py               # main VLMModel
│   │   └── reward_model.py
│   ├── training/
│   │   ├── pretrain.py
│   │   ├── instruction_tune.py
│   │   ├── train_reward_model.py
│   │   └── ppo_train.py
│   └── evaluation/
│       └── metrics.py
└── scripts/
    ├── run_demo.py              # end-to-end demo
    ├── evaluate_alignment.py
    └── infer.py
```
