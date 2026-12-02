"""Dataset interfaces for TBPGR (CUHK-PEDES, RSTPReid, ICFG-PEDES).

Provides:
- Real pedestrian gallery datasets for training visual Re-ID encoders (Module C)
- Paired text-image datasets for Stable Diffusion domain adaptation (Module A)
- Synthetic generated query datasets for automated/refined evaluation
- Synthetic dummy datasets for zero-data pipeline verification
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


DATASET_JSON_CANDIDATES: Dict[str, Sequence[str]] = {
    "cuhk_pedes": ("reid_raw.json", "caption_all.json"),
    "rstpreid": ("data_captions.json", "rstpreid.json"),
    "icfg_pedes": ("ICFG-PEDES.json", "icfg_pedes.json"),
}


@dataclass
class PedestrianRecord:
    """Single pedestrian image + identity + caption record."""

    person_id: int
    image_path: str
    captions: List[str]
    split: str
    camera_id: int = 0


def _resolve_annotation_path(data_root: str, dataset: str) -> str:
    dataset_key = dataset.lower()
    candidates = DATASET_JSON_CANDIDATES.get(dataset_key, ("annotations.json",))
    for name in candidates:
        path = os.path.join(data_root, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        f"Could not locate annotation JSON for '{dataset}' under '{data_root}'. "
        f"Expected one of: {list(candidates)}. See data/README.md for schema."
    )


def _resolve_image_path(data_root: str, rel_path: str) -> str:
    direct = os.path.join(data_root, rel_path)
    if os.path.isfile(direct):
        return direct
    imgs_path = os.path.join(data_root, "imgs", rel_path)
    if os.path.isfile(imgs_path):
        return imgs_path
    return imgs_path


def load_benchmark_records(
    data_root: str,
    dataset: str,
    split: str = "train",
) -> List[PedestrianRecord]:
    """Load standardized records from CUHK-PEDES, RSTPReid, or ICFG-PEDES JSON."""
    ann_path = _resolve_annotation_path(data_root, dataset)
    with open(ann_path, "r", encoding="utf-8") as f:
        raw_items = json.load(f)

    split_norm = split.lower()
    records: List[PedestrianRecord] = []
    for item in raw_items:
        item_split = str(item.get("split", "train")).lower()
        if split_norm != "all" and item_split != split_norm:
            continue
        rel_path = item.get("file_path") or item.get("img_path") or item.get("image_path")
        if not rel_path:
            continue
        captions = item.get("captions") or item.get("caption") or []
        if isinstance(captions, str):
            captions = [captions]
        records.append(
            PedestrianRecord(
                person_id=int(item["id"]),
                image_path=_resolve_image_path(data_root, rel_path),
                captions=[str(c) for c in captions if str(c).strip()],
                split=item_split,
                camera_id=int(item.get("cam_id", item.get("camera_id", 0))),
            )
        )
    return records


def build_reid_transforms(
    image_height: int = 384,
    image_width: int = 128,
    is_train: bool = True,
    random_flip_prob: float = 0.5,
    random_erasing_prob: float = 0.2,
) -> transforms.Compose:
    """Build PCB+IBN pedestrian image transforms for training and evaluation."""
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    if is_train:
        ops = [
            transforms.Resize((image_height, image_width), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=random_flip_prob),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
        if random_erasing_prob > 0.0:
            ops.append(
                transforms.RandomErasing(
                    p=random_erasing_prob,
                    scale=(0.02, 0.4),
                    ratio=(0.3, 3.3),
                    value=0,
                )
            )
        return transforms.Compose(ops)

    return transforms.Compose(
        [
            transforms.Resize((image_height, image_width), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )


class PedestrianGalleryDataset(Dataset):
    """Real pedestrian image dataset for training or indexing visual Re-ID backbones."""

    def __init__(
        self,
        data_root: str,
        dataset: str = "cuhk_pedes",
        split: str = "train",
        transform: Optional[transforms.Compose] = None,
        remap_ids: bool = True,
    ) -> None:
        self.records = load_benchmark_records(data_root, dataset, split=split)
        self.transform = transform or build_reid_transforms(is_train=(split == "train"))

        unique_ids = sorted({r.person_id for r in self.records})
        self.id_to_label: Dict[int, int] = (
            {pid: idx for idx, pid in enumerate(unique_ids)} if remap_ids else {pid: pid for pid in unique_ids}
        )
        self.num_classes = len(unique_ids)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        rec = self.records[index]
        img = Image.open(rec.image_path).convert("RGB")
        tensor = self.transform(img)
        return {
            "image": tensor,
            "label": self.id_to_label[rec.person_id],
            "person_id": rec.person_id,
            "camera_id": rec.camera_id,
            "image_path": rec.image_path,
        }


class PedestrianTextImageDataset(Dataset):
    """Paired (caption, real pedestrian image) dataset for Stable Diffusion fine-tuning (Module A)."""

    def __init__(
        self,
        data_root: str,
        dataset: str = "cuhk_pedes",
        split: str = "train",
        image_size: Tuple[int, int] = (512, 256),
        subset_ratio: float = 1.0,
    ) -> None:
        records = load_benchmark_records(data_root, dataset, split=split)
        pairs: List[Tuple[str, str, int]] = []
        for rec in records:
            for cap in rec.captions:
                pairs.append((cap, rec.image_path, rec.person_id))

        if 0.0 < subset_ratio < 1.0:
            limit = max(1, int(len(pairs) * subset_ratio))
            pairs = pairs[:limit]

        self.pairs = pairs
        self.image_transform = transforms.Compose(
            [
                transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # [-1, 1] for SD VAE
            ]
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> Dict[str, object]:
        caption, img_path, person_id = self.pairs[index]
        img = Image.open(img_path).convert("RGB")
        return {
            "caption": caption,
            "pixel_values": self.image_transform(img),
            "person_id": person_id,
            "image_path": img_path,
        }


class SyntheticQueryDataset(Dataset):
    """Dataset of generated synthetic query images produced by Module A/B."""

    def __init__(
        self,
        query_dir: str,
        manifest_name: str = "manifest.json",
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        manifest_path = os.path.join(query_dir, manifest_name)
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(
                f"Query manifest not found at '{manifest_path}'. "
                "Run scripts/generate_queries.py first or provide manifest.json."
            )
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.entries: List[Dict[str, object]] = json.load(f)
        self.query_dir = query_dir
        self.transform = transform or build_reid_transforms(is_train=False)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> Dict[str, object]:
        entry = self.entries[index]
        rel = str(entry["generated_image_path"])
        img_path = rel if os.path.isabs(rel) else os.path.join(self.query_dir, rel)
        img = Image.open(img_path).convert("RGB")
        return {
            "image": self.transform(img),
            "person_id": int(entry["person_id"]),
            "caption": str(entry.get("caption", "")),
            "query_idx": int(entry.get("query_idx", index)),
        }


class DummyTBPGRDataset(Dataset):
    """Zero-data synthetic dataset for verifying TBPGR training and evaluation loops."""

    def __init__(
        self,
        num_samples: int = 64,
        num_classes: int = 16,
        image_height: int = 384,
        image_width: int = 128,
        mode: str = "reid",
    ) -> None:
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.image_height = image_height
        self.image_width = image_width
        self.mode = mode

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> Dict[str, object]:
        pid = index % self.num_classes
        gen = torch.Generator().manual_seed(1000 + index)
        img = torch.randn(3, self.image_height, self.image_width, generator=gen)
        if self.mode == "sd":
            return {
                "caption": f"A pedestrian identity {pid} wearing a dark jacket and blue jeans.",
                "pixel_values": img.clamp(-1.0, 1.0),
                "person_id": pid,
                "image_path": f"dummy_{index:04d}.png",
            }
        return {
            "image": img,
            "label": pid,
            "person_id": pid,
            "camera_id": index % 2,
            "caption": f"Synthetic query for person {pid}",
            "query_idx": index,
        }
