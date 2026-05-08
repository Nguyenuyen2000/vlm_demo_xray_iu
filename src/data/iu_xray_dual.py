"""
Dual-image PyTorch Dataset for IU X-Ray instruction-tuning (v1).

Loads pre-built JSONL records produced by scripts/preprocess_xml_to_jsonl.py.

Each sample contains two chest X-ray images (frontal + lateral).
When the lateral image is missing (image2_path=null), image2 is filled
with a zero tensor so batches remain uniform in shape.

Returned dict per sample:
    image1        : [3, 224, 224]  frontal view
    image2        : [3, 224, 224]  lateral view (zeros if absent)
    num_images    : int (1 or 2)   — how many real images are present
    input_ids     : [T]            — tokenised prompt+response
    attention_mask: [T]
    response_mask : [T]            — 1 only on response tokens (masked loss)

The instruction uses <image> as a plain text placeholder; at training time
the VLMLlama model replaces each <image> occurrence in the embedded sequence
with the corresponding projected visual token.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoTokenizer, PreTrainedTokenizerBase


# Default data root (override via DataLoader builder or JSONL paths)
DATA_ROOT = Path("data")

# CLIP-style normalisation constants
_CLIP_MEAN = (0.48145466, 0.4578275,  0.40821073)
_CLIP_STD  = (0.26862954, 0.26130258, 0.27577711)


# ── Image transform ───────────────────────────────────────────────────────────

def get_image_transform(image_size: int = 224, augment: bool = False) -> transforms.Compose:
    normalize = transforms.Normalize(mean=_CLIP_MEAN, std=_CLIP_STD)
    if augment:
        return transforms.Compose([
            transforms.Resize(image_size + 32),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        normalize,
    ])


# ── JSONL helpers ─────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ── Dataset ───────────────────────────────────────────────────────────────────

class IUXRayDualDataset(Dataset):
    """
    Instruction-tuning dataset that returns both frontal and lateral X-ray images.

    Args:
        records       : list of dicts loaded from a JSONL file
        tokenizer     : HuggingFace tokenizer (Llama-3.2 or compatible)
        max_token_len : maximum sequence length (instruction + response)
        image_size    : spatial resolution fed to CLIP encoder (default 224)
        augment       : apply random crop / flip augmentation to images
    """

    # Special placeholder token string used in instruction templates
    IMAGE_PLACEHOLDER = "<image>"

    def __init__(
        self,
        records: list[dict],
        tokenizer: PreTrainedTokenizerBase,
        max_token_len: int = 256,
        image_size: int = 224,
        augment: bool = False,
    ) -> None:
        self.records       = records
        self.tokenizer     = tokenizer
        self.max_token_len = max_token_len
        self.transform     = get_image_transform(image_size=image_size, augment=augment)
        self._zero_image   = torch.zeros(3, image_size, image_size)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]

        # ── 1. Load Images ───────────────────────────────────────────────────
        image1 = self._load_image(rec["image1_path"])
        if rec.get("image2_path"):
            image2 = self._load_image(rec["image2_path"])
        else:
            image2 = self._zero_image.clone()
        num_images = int(rec.get("num_images", 1))

        tok = self.tokenizer

        # ── 2. Xây dựng Prompt (ChatML Format) ───────────────────────────────
        user_text  = "Analyze the provided chest X-rays and describe the radiological findings."
        chat_messages = [
            {"role": "system", "content": "You are a helpful and precise radiology assistant."},
            {"role": "user",   "content": user_text}
        ]

        try:
            raw_out = tok.apply_chat_template(
                chat_messages,
                tokenize=True,
                add_generation_prompt=True
            )
            
            if isinstance(raw_out, dict) and "input_ids" in raw_out:
                prompt_ids = raw_out["input_ids"]
            elif hasattr(raw_out, "input_ids"):
                prompt_ids = raw_out.input_ids
            else:
                prompt_ids = raw_out

            if hasattr(prompt_ids, "tolist"):
                prompt_ids = prompt_ids.tolist()
            
            if isinstance(prompt_ids, list) and len(prompt_ids) > 0 and isinstance(prompt_ids[0], list):
                prompt_ids = prompt_ids[0]
                
        except Exception:
            prompt_ids = [tok.bos_token_id] + tok(user_text, add_special_tokens=False)["input_ids"]

        prompt_ids = [int(x) for x in prompt_ids]

        # ── 3. Tokenize Output và lấy Special Tokens ─────────────────────────
        resp_ids = tok(rec["output"], add_special_tokens=False)["input_ids"]
        resp_ids = [int(x) for x in resp_ids]

        # Lấy eot_id chuẩn xác nhất của Llama-3
        eot_id = tok.convert_tokens_to_ids("<|eot_id|>")
        if eot_id == tok.unk_token_id or eot_id is None:
            eot_id = tok.eos_token_id

        # Tránh xung đột pad_id (Dùng 0 nếu mô hình không có pad_token)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

        # ── 4. Lắp ghép và Xử lý Truncation (Chống mất EOT_ID) ───────────────
        seq = prompt_ids + resp_ids + [eot_id]
        instr_len = len(prompt_ids)

        if len(seq) > self.max_token_len:
            seq = seq[: self.max_token_len]
            # [QUAN TRỌNG]: Ép token cuối cùng phải là token kết thúc để mô hình biết dừng
            seq[-1] = eot_id 

        seq_len = len(seq)
        pad_len = self.max_token_len - seq_len
        
        # ── 5. Masks và Padding ──────────────────────────────────────────────
        attention_mask = [1] * seq_len + [0] * pad_len
        seq            = seq + [pad_id] * pad_len

        # response_mask: Chỉ mask ở phần chữ câu trả lời và eot_id
        resp_start = min(instr_len, self.max_token_len)
        resp_end   = seq_len # seq_len đã bị chặn bởi max_token_len nên dùng luôn
        
        response_mask = (
            [0] * resp_start
            + [1] * max(0, resp_end - resp_start)
            + [0] * pad_len  # Vùng padding luôn là 0
        )

        return {
            "image1": image1,
            "image2": image2,
            "num_images": num_images,
            "input_ids": torch.tensor(seq, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "response_mask": torch.tensor(response_mask, dtype=torch.long),
        }

    def _load_image(self, path: str) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        return self.transform(img)


# ── DataLoader builder ────────────────────────────────────────────────────────

def build_dual_dataloaders(
    jsonl_dir: Path,
    tokenizer_name: str = "meta-llama/Llama-3.2-1B-Instruct",
    max_token_len: int = 256,
    batch_size: int = 8,
    num_workers: int = 4,
    image_size: int = 224,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train / val / test DataLoaders from pre-built JSONL files.

    Expects:
        jsonl_dir/instruction_train.jsonl
        jsonl_dir/instruction_val.jsonl
        jsonl_dir/instruction_test.jsonl

    Returns:
        train_loader, val_loader, test_loader
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.bos_token_id is None:
        # Some tokenisers (e.g., GPT-2) don't set bos explicitly — use eos
        tokenizer.bos_token_id = tokenizer.eos_token_id

    splits = {}
    for split in ("train", "val", "test"):
        path = jsonl_dir / f"instruction_{split}.jsonl"
        if not path.exists():
            raise FileNotFoundError(
                f"[IUXRayDual] Missing JSONL file: {path}\n"
                f"  Generate it first by running:\n"
                f"    python scripts/preprocess_xml_to_jsonl.py "
                f"--data_root data/ --output_dir data/\n"
                f"  (Requires IU X-Ray images + reports under data/images/ and data/reports/)"
            )
        records = load_jsonl(path)
        augment = split == "train"
        splits[split] = IUXRayDualDataset(
            records, tokenizer, max_token_len, image_size, augment=augment
        )
        print(
            f"[IUXRayDual] {split:<6}: {len(records):>5} records loaded from {path}"
        )

    def make_loader(ds: Dataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=shuffle,  # drop_last only for training
        )

    return (
        make_loader(splits["train"], shuffle=True),
        make_loader(splits["val"],   shuffle=False),
        make_loader(splits["test"],  shuffle=False),
    )


# ── Quick verification ────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from transformers import AutoTokenizer

    jsonl_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_ROOT
    tok_name  = sys.argv[2] if len(sys.argv) > 2 else "gpt2"  # gpt2 for offline test

    print(f"[smoke-test] Loading JSONL from : {jsonl_dir}")
    print(f"[smoke-test] Tokenizer          : {tok_name}")

    tokenizer = AutoTokenizer.from_pretrained(tok_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.bos_token_id is None:
        tokenizer.bos_token_id = tokenizer.eos_token_id

    train_records = load_jsonl(jsonl_dir / "instruction_train.jsonl")
    ds = IUXRayDualDataset(train_records, tokenizer, max_token_len=128)
    sample = ds[0]

    print(f"\nSample keys      : {list(sample.keys())}")
    print(f"image1 shape     : {sample['image1'].shape}")
    print(f"image2 shape     : {sample['image2'].shape}")
    print(f"num_images       : {sample['num_images']}")
    print(f"input_ids shape  : {sample['input_ids'].shape}")
    print(f"response_mask sum: {sample['response_mask'].sum().item()} response tokens")
    print(f"attention_mask sum: {sample['attention_mask'].sum().item()} non-pad tokens")

    # Check zero-padding for single-image samples
    single_img = next((r for r in train_records if r.get("num_images", 2) == 1), None)
    if single_img:
        idx = train_records.index(single_img)
        s   = ds[idx]
        assert s["image2"].sum().item() == 0.0, "image2 should be zero for single-image sample"
        print(f"\nSingle-image sample image2 is zeros: ✓  (num_images={s['num_images']})")

    print("\n[IUXRayDualDataset] Smoke test PASSED ✓")
