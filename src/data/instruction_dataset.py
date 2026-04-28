"""
Instruction dataset builder for Stage 2.

Wraps IU X-Ray reports into instruction-following format:
  Input : instruction + [SEP] (image visual prefix provided separately)
  Output: radiology report (loss computed only on response tokens)

Produces a JSONL file with fields:
  - uid         : report unique ID
  - image_path  : path to the image
  - instruction : the instruction prompt string
  - response    : the target response (report text)
  - template_id : which instruction template was used

Usage:
    python -m src.data.instruction_dataset \
        --data_root data/ \
        --output_dir data/
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from src.data.iu_xray import load_dataset_index, split_dataset, DATA_ROOT, get_image_transform
from PIL import Image


# ── Instruction templates ─────────────────────────────────────────────────────

INSTRUCTION_TEMPLATES = [
    "Describe the findings in this chest X-ray.",
    "What are the radiological findings in this image?",
    "Provide a radiology report for this chest X-ray.",
    "Analyze this chest X-ray and describe any abnormalities.",
    "Generate a clinical impression based on this chest X-ray.",
    "What does this chest X-ray show?",
    "Write a structured radiology report for this image.",
]


def build_instruction_pairs(
    samples: list[dict],
    seed: int = 42,
) -> list[dict]:
    """
    Attach a random instruction template to each sample.

    Returns:
        List of dicts with keys: uid, image_path, instruction, response, template_id
    """
    rng = random.Random(seed)
    result = []
    for sample in samples:
        template_id = rng.randint(0, len(INSTRUCTION_TEMPLATES) - 1)
        result.append(
            {
                "uid": sample["uid"],
                "image_path": sample["image_path"],
                "instruction": INSTRUCTION_TEMPLATES[template_id],
                "response": sample["report"],
                "template_id": template_id,
            }
        )
    return result


def save_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"[InstructionDataset] Saved {len(records)} records → {path}")


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ── PyTorch Dataset ───────────────────────────────────────────────────────────

class InstructionDataset(Dataset):
    """
    PyTorch dataset for instruction-tuned training.

    Each sample returns:
        image_tensor   : [3, H, W]
        input_ids      : [T]  — tokenized "[CLS] instruction [SEP] response [SEP]"
        attention_mask : [T]
        response_mask  : [T]  — 1 only on response tokens (for masked loss)
    """

    def __init__(
        self,
        records: list[dict],
        tokenizer: AutoTokenizer,
        max_token_len: int = 256,
        image_size: int = 224,
        augment: bool = False,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_token_len = max_token_len
        self.transform = get_image_transform(image_size=image_size, augment=augment)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        image = Image.open(rec["image_path"]).convert("RGB")
        image_tensor = self.transform(image)

        # Tokenize instruction and response separately to build response_mask
        # Format: BOS instruction EOS response EOS
        bos_id = self.tokenizer.bos_token_id
        eos_id  = self.tokenizer.eos_token_id
        pad_id  = self.tokenizer.pad_token_id  # set to eos for GPT-2 style tokenizers

        instr_enc = self.tokenizer(
            rec["instruction"],
            add_special_tokens=False,
        )
        resp_enc = self.tokenizer(
            rec["response"],
            add_special_tokens=False,
        )

        # [BOS] instruction [EOS] response [EOS]
        instr_ids = [bos_id] + instr_enc["input_ids"] + [eos_id]
        resp_ids  = resp_enc["input_ids"] + [eos_id]

        combined_ids = instr_ids + resp_ids
        instr_len = len(instr_ids)

        # Truncate to max_token_len
        if len(combined_ids) > self.max_token_len:
            combined_ids = combined_ids[: self.max_token_len]

        # Pad
        pad_len = self.max_token_len - len(combined_ids)
        attention_mask = [1] * len(combined_ids) + [0] * pad_len
        combined_ids = combined_ids + [pad_id] * pad_len

        # Response mask: 1 only for response tokens (not instruction, not padding)
        response_mask = [0] * min(instr_len, self.max_token_len)
        response_mask += [1] * max(0, min(len(combined_ids), self.max_token_len) - instr_len - pad_len)
        response_mask += [0] * pad_len
        response_mask = response_mask[: self.max_token_len]

        return {
            "image": image_tensor,
            "input_ids": torch.tensor(combined_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "response_mask": torch.tensor(response_mask, dtype=torch.long),
        }


def build_instruction_dataloaders(
    data_root: Path = DATA_ROOT,
    tokenizer_name: str = "gpt2",
    max_token_len: int = 256,
    batch_size: int = 8,
    num_workers: int = 4,
    image_size: int = 224,
    seed: int = 42,
    jsonl_dir: Optional[Path] = None,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Build instruction-tuning DataLoaders, loading from pre-built JSONL if available.
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if jsonl_dir is not None and (jsonl_dir / "instruction_train.jsonl").exists():
        train_records = load_jsonl(jsonl_dir / "instruction_train.jsonl")
        val_records = load_jsonl(jsonl_dir / "instruction_val.jsonl")
        test_records = load_jsonl(jsonl_dir / "instruction_test.jsonl")
        print(
            f"[InstructionDataset] Loaded from JSONL — "
            f"train={len(train_records)}, val={len(val_records)}, test={len(test_records)}"
        )
    else:
        from src.data.iu_xray import load_dataset_index, split_dataset
        samples = load_dataset_index(data_root)
        train_s, val_s, test_s = split_dataset(samples, seed=seed)
        train_records = build_instruction_pairs(train_s, seed=seed)
        val_records = build_instruction_pairs(val_s, seed=seed + 1)
        test_records = build_instruction_pairs(test_s, seed=seed + 2)

        if jsonl_dir is not None:
            save_jsonl(train_records, jsonl_dir / "instruction_train.jsonl")
            save_jsonl(val_records, jsonl_dir / "instruction_val.jsonl")
            save_jsonl(test_records, jsonl_dir / "instruction_test.jsonl")

    train_ds = InstructionDataset(train_records, tokenizer, max_token_len, image_size, augment=True)
    val_ds   = InstructionDataset(val_records,   tokenizer, max_token_len, image_size, augment=False)
    test_ds  = InstructionDataset(test_records,  tokenizer, max_token_len, image_size, augment=False)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader, test_loader


# ── CLI: generate JSONL files ─────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data/")
    parser.add_argument("--output_dir", type=str, default="data/")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    samples = load_dataset_index(Path(args.data_root))
    train_s, val_s, test_s = split_dataset(samples, seed=args.seed)

    out = Path(args.output_dir)
    save_jsonl(build_instruction_pairs(train_s, seed=args.seed),         out / "instruction_train.jsonl")
    save_jsonl(build_instruction_pairs(val_s,   seed=args.seed + 1),     out / "instruction_val.jsonl")
    save_jsonl(build_instruction_pairs(test_s,  seed=args.seed + 2),     out / "instruction_test.jsonl")

    print(f"Templates used: {len(INSTRUCTION_TEMPLATES)}")
    print("Sample instruction:", train_s[0] if train_s else "N/A")
