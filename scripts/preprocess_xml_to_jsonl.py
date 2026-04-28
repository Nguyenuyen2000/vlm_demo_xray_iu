"""
Preprocess IU X-Ray XML reports → Instruction-Tuning JSONL format.

Each output record contains:
  - uid          : report unique ID
  - image1_path  : path to frontal (PA) image
  - image2_path  : path to lateral image, or null if absent
  - num_images   : 1 or 2
  - instruction  : prompt with <image> placeholders
  - output       : target radiology report text (findings + impression)

Instruction templates:
  - 2-image: "Frontal View: <image>\\nLateral View: <image>\\nBased on these chest X-rays, ..."
  - 1-image: "Frontal View: <image>\\nBased on this chest X-ray, ..."

Missing lateral image → image2_path=null, num_images=1, single-image template.
At training time the dataset loader fills the missing image2 with torch.zeros(3,224,224).

Usage:
    python scripts/preprocess_xml_to_jsonl.py --data_root data/ --output_dir data/
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


# ── Instruction templates ─────────────────────────────────────────────────────

DUAL_IMAGE_INSTRUCTIONS = [
    (
        "Frontal View: <image>\nLateral View: <image>\n"
        "Based on these chest X-rays, describe the radiological findings."
    ),
    (
        "Frontal View: <image>\nLateral View: <image>\n"
        "What are the findings in these chest X-ray images?"
    ),
    (
        "Frontal View: <image>\nLateral View: <image>\n"
        "Provide a radiology report for these chest X-rays."
    ),
    (
        "Frontal View: <image>\nLateral View: <image>\n"
        "Analyze these chest X-rays and describe any abnormalities or normal findings."
    ),
    (
        "Frontal View: <image>\nLateral View: <image>\n"
        "Generate a clinical impression based on these chest X-rays."
    ),
]

SINGLE_IMAGE_INSTRUCTIONS = [
    (
        "Frontal View: <image>\n"
        "Based on this chest X-ray, describe the radiological findings."
    ),
    (
        "Frontal View: <image>\n"
        "What are the findings in this chest X-ray image?"
    ),
    (
        "Frontal View: <image>\n"
        "Provide a radiology report for this chest X-ray."
    ),
    (
        "Frontal View: <image>\n"
        "Analyze this chest X-ray and describe any abnormalities or normal findings."
    ),
    (
        "Frontal View: <image>\n"
        "Generate a clinical impression based on this chest X-ray."
    ),
]


# ── XML parsing ───────────────────────────────────────────────────────────────

def parse_report(xml_path: Path) -> dict:
    """
    Parse a single XML report file.

    Returns dict with keys: uid, findings, impression, report, image_ids.
    image_ids is an ordered list — index 0 = frontal, index 1 = lateral (when present).
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    uid_elem = root.find("uId")
    uid = (uid_elem.get("id") if uid_elem is not None else None) or xml_path.stem

    findings = ""
    impression = ""
    for abstract_text in root.findall(".//AbstractText"):
        label = abstract_text.get("Label", "").upper()
        text = (abstract_text.text or "").strip()
        if label == "FINDINGS":
            findings = text
        elif label == "IMPRESSION":
            impression = text

    report = " ".join(filter(None, [findings, impression])).strip()

    image_ids = [img.get("id", "") for img in root.findall(".//parentImage")]

    return {
        "uid":        uid,
        "findings":   findings,
        "impression": impression,
        "report":     report,
        "image_ids":  image_ids,
    }


# ── Dataset index builder ─────────────────────────────────────────────────────

def build_records(data_root: Path, rng: np.random.Generator) -> list[dict]:
    """
    Walk all XML reports and return a flat list of instruction-tuning records.
    Filters out reports with no text or no valid images.
    """
    reports_dir = data_root / "reports"
    images_dir  = data_root / "images"

    if not reports_dir.exists():
        raise FileNotFoundError(f"Reports directory not found: {reports_dir}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    records = []
    xml_files = sorted(reports_dir.glob("*.xml"))

    for xml_path in xml_files:
        parsed = parse_report(xml_path)

        if not parsed["report"]:
            continue  # skip empty / no-finding reports

        # Resolve image paths in document order
        valid_images: list[Path] = []
        for img_id in parsed["image_ids"]:
            if not img_id:
                continue
            img_path = images_dir / f"{img_id}.png"
            if img_path.exists():
                valid_images.append(img_path)

        if not valid_images:
            continue  # no usable image

        image1_path = str(valid_images[0])
        image2_path = str(valid_images[1]) if len(valid_images) >= 2 else None
        num_images  = 2 if image2_path is not None else 1

        templates    = DUAL_IMAGE_INSTRUCTIONS if num_images == 2 else SINGLE_IMAGE_INSTRUCTIONS
        template_idx = int(rng.integers(0, len(templates)))
        instruction  = templates[template_idx]

        records.append({
            "uid":         parsed["uid"],
            "image1_path": image1_path,
            "image2_path": image2_path,
            "num_images":  num_images,
            "instruction": instruction,
            "output":      parsed["report"],
        })

    return records


# ── Train / val / test split ──────────────────────────────────────────────────

def split_records(
    records: list[dict],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    rng: np.random.Generator | None = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    if rng is None:
        rng = np.random.default_rng(42)

    indices = rng.permutation(len(records)).tolist()
    n_train = int(len(records) * train_ratio)
    n_val   = int(len(records) * val_ratio)

    train = [records[i] for i in indices[:n_train]]
    val   = [records[i] for i in indices[n_train : n_train + n_val]]
    test  = [records[i] for i in indices[n_train + n_val :]]
    return train, val, test


# ── I/O ───────────────────────────────────────────────────────────────────────

def save_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"  Saved {len(records):>5} records → {path}")


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ── Stats ─────────────────────────────────────────────────────────────────────

def _print_stats(split_name: str, records: list[dict]) -> None:
    dual   = sum(1 for r in records if r["num_images"] == 2)
    single = len(records) - dual
    print(
        f"  {split_name:<6}: {len(records):>5} records  "
        f"(dual-image: {dual:>5}, single-image: {single:>4})"
    )


# ── CLI entry point ───────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert IU X-Ray XML reports to instruction-tuning JSONL."
    )
    parser.add_argument(
        "--data_root", type=str, required=True,
        help="Root directory containing images/ and reports/ subdirectories.",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Directory to write JSONL files (default: same as data_root).",
    )
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio",   type=float, default=0.1)
    args = parser.parse_args()

    data_root  = Path(args.data_root)
    output_dir = Path(args.output_dir) if args.output_dir else data_root
    rng        = np.random.default_rng(args.seed)

    print(f"[preprocess] data_root  = {data_root}")
    print(f"[preprocess] output_dir = {output_dir}")
    print(f"[preprocess] seed       = {args.seed}")
    print()

    records = build_records(data_root, rng)
    print(f"[preprocess] Total usable records: {len(records)}")
    print()

    # Use a fresh rng seeded from the same seed for a deterministic split
    train, val, test = split_records(
        records,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        rng=np.random.default_rng(args.seed),
    )

    print("[preprocess] Split statistics:")
    _print_stats("train", train)
    _print_stats("val",   val)
    _print_stats("test",  test)
    print()

    print("[preprocess] Writing JSONL files:")
    save_jsonl(train, output_dir / "instruction_train.jsonl")
    save_jsonl(val,   output_dir / "instruction_val.jsonl")
    save_jsonl(test,  output_dir / "instruction_test.jsonl")

    print()
    print("[preprocess] Done.")

    # Print one sample for quick sanity check
    if train:
        print("\nSample record (train[0]):")
        for k, v in train[0].items():
            v_str = str(v)
            print(f"  {k:<15}: {v_str[:110]}{'...' if len(v_str) > 110 else ''}")


if __name__ == "__main__":
    main()
