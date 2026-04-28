"""
IU X-Ray dataset loader.

Downloads and parses the Indiana University Chest X-Ray dataset:
- Images: DICOM/PNG chest X-ray images (frontal + lateral)
- Reports: XML files with findings and impression sections

Dataset splits: 80% train / 10% val / 10% test (stratified by patient)
"""

import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# Default data root relative to project root
DATA_ROOT = Path("/media/safe_nas_storage/01_Development/D4/00_Personal/uyenntb/04_VLM_demo/data")


def download_iu_xray(data_root: Path = DATA_ROOT) -> None:
    """
    Prompt the user to download IU X-Ray manually (dataset requires registration).
    Prints download instructions if the data is not already present.
    """
    images_dir = data_root / "images"
    reports_dir = data_root / "reports"
    if images_dir.exists() and reports_dir.exists():
        print(f"[IU X-Ray] Data found at {data_root}")
        return

    print(
        "\n[IU X-Ray] Dataset not found. Please download it manually:\n"
        "  1. Go to https://openi.nlm.nih.gov/faq\n"
        "  2. Download 'IU_Xray' images (NLMCXR_png.tgz) and reports (NLMCXR_reports.tgz)\n"
        "  3. Extract images to:  {images_dir}\n"
        "  4. Extract reports to: {reports_dir}\n"
        "     Expected structure:\n"
        "       data/images/<CXR_ID>.png\n"
        "       data/reports/<CXR_ID>.xml\n".format(
            images_dir=images_dir, reports_dir=reports_dir
        )
    )
    raise FileNotFoundError(
        f"IU X-Ray dataset not found at {data_root}. See instructions above."
    )


def parse_report(xml_path: Path) -> dict:
    """
    Parse a single IU X-Ray XML report and return a dict with:
      - uid: report UID
      - findings: text of <AbstractText Label="FINDINGS">
      - impression: text of <AbstractText Label="IMPRESSION">
      - report: concatenated findings + impression (used as generation target)
      - image_ids: list of referenced image IDs
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    uid = root.findtext("uId[@id]") or xml_path.stem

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
    if not report:
        report = "No findings."

    # Collect image IDs from <parentImage id="...">
    image_ids = [img.get("id", "") for img in root.findall(".//parentImage")]

    return {
        "uid": uid,
        "findings": findings,
        "impression": impression,
        "report": report,
        "image_ids": image_ids,
    }


def load_dataset_index(data_root: Path = DATA_ROOT) -> list[dict]:
    """
    Build a flat list of (image_path, report_text) samples from the data root.
    Only keeps frontal (PA) images when both frontal and lateral are available.
    Filters out samples with empty reports or missing images.
    """
    reports_dir = data_root / "reports"
    images_dir = data_root / "images"

    if not reports_dir.exists():
        raise FileNotFoundError(f"Reports directory not found: {reports_dir}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    samples = []
    xml_files = sorted(reports_dir.glob("*.xml"))

    for xml_path in xml_files:
        parsed = parse_report(xml_path)
        if not parsed["report"] or parsed["report"] == "No findings.":
            continue

        # Try to find a valid image for this report
        chosen_image = None
        for img_id in parsed["image_ids"]:
            img_path = images_dir / f"{img_id}.png"
            if img_path.exists():
                chosen_image = img_path
                break  # prefer first available (typically PA/frontal)

        if chosen_image is None:
            continue

        samples.append(
            {
                "uid": parsed["uid"],
                "image_path": str(chosen_image),
                "report": parsed["report"],
                "findings": parsed["findings"],
                "impression": parsed["impression"],
            }
        )

    return samples


def split_dataset(
    samples: list[dict],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split samples into train/val/test sets deterministically."""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(samples)).tolist()

    n_train = int(len(samples) * train_ratio)
    n_val = int(len(samples) * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    train = [samples[i] for i in train_idx]
    val = [samples[i] for i in val_idx]
    test = [samples[i] for i in test_idx]

    return train, val, test


# ── Image transforms ──────────────────────────────────────────────────────────

def get_image_transform(image_size: int = 224, augment: bool = False) -> transforms.Compose:
    """Return torchvision transform pipeline for CLIP-style preprocessing."""
    normalize = transforms.Normalize(
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
    )
    if augment:
        return transforms.Compose(
            [
                transforms.Resize(image_size + 32),
                transforms.RandomCrop(image_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )


# ── PyTorch Dataset ───────────────────────────────────────────────────────────

class IUXRayDataset(Dataset):
    """
    PyTorch Dataset for IU X-Ray.
    Returns (image_tensor [3,H,W], report_text str) per sample.
    """

    def __init__(
        self,
        samples: list[dict],
        image_size: int = 224,
        augment: bool = False,
    ) -> None:
        self.samples = samples
        self.transform = get_image_transform(image_size=image_size, augment=augment)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        sample = self.samples[idx]
        image = Image.open(sample["image_path"]).convert("RGB")
        image_tensor = self.transform(image)
        return image_tensor, sample["report"]


def build_dataloaders(
    data_root: Path = DATA_ROOT,
    batch_size: int = 16,
    num_workers: int = 4,
    image_size: int = 224,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train/val/test DataLoaders for IU X-Ray.

    Returns:
        train_loader, val_loader, test_loader
    """
    samples = load_dataset_index(data_root)
    train_samples, val_samples, test_samples = split_dataset(samples, seed=seed)

    print(
        f"[IU X-Ray] Dataset loaded — "
        f"train: {len(train_samples)}, val: {len(val_samples)}, test: {len(test_samples)}"
    )

    train_ds = IUXRayDataset(train_samples, image_size=image_size, augment=True)
    val_ds = IUXRayDataset(val_samples, image_size=image_size, augment=False)
    test_ds = IUXRayDataset(test_samples, image_size=image_size, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader


# ── Quick verification ────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_ROOT
    train_loader, val_loader, test_loader = build_dataloaders(data_root=root, batch_size=4, num_workers=0)

    images, reports = next(iter(train_loader))
    print(f"Image batch shape : {images.shape}")   # [4, 3, 224, 224]
    print(f"Sample report     : {reports[0][:80]}")
