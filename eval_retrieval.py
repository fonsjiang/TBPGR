"""Evaluate TBPGR generated visual queries against pre-indexed real pedestrian galleries.

Pipeline:
- Pre-computes real gallery embeddings {z_j^g} independently of any language encoder
- Encodes synthetic queries {x_hat_q^r} via the identical visual Re-ID backbone
- Ranks gallery candidates by decreasing cosine similarity and reports Rank@1, Rank@5,
  Rank@10 and multi-positive mAP.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Tuple

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.datasets import (
    DummyTBPGRDataset,
    PedestrianGalleryDataset,
    SyntheticQueryDataset,
    build_reid_transforms,
)
from models.reid_backbones import build_reid_backbone
from utils.metrics import compute_reid_metrics


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@torch.no_grad()
def extract_embeddings(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, np.ndarray]:
    model.eval()
    feats = []
    pids = []
    for batch in tqdm(loader, leave=False):
        images = batch["image"].to(device, non_blocking=True)
        out = model(images)
        feats.append(out["embedding"].cpu())
        pids.append(batch["person_id"].numpy())
    return torch.cat(feats, dim=0), np.concatenate(pids, axis=0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate TBPGR synthetic-query to real-gallery retrieval")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--query_dir", type=str, default=None, help="Directory with generated queries + manifest.json")
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--gallery_cache", type=str, default=None, help="Optional path to save/load cached gallery embeddings")
    parser.add_argument("--save_results", type=str, default=None)
    parser.add_argument("--dummy", action="store_true", help="Zero-data synthetic evaluation dry run")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device", "cuda") != "cpu" else "cpu")

    img_h = int(cfg["data"]["image_height"])
    img_w = int(cfg["data"]["image_width"])
    eval_bs = int(cfg["eval"].get("batch_size", 64))
    backbone_name = args.backbone or cfg["reid"]["backbone"]

    ckpt = None
    num_classes = 16
    if args.checkpoint and os.path.isfile(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        num_classes = int(ckpt.get("num_classes", num_classes))
        backbone_name = ckpt.get("backbone", backbone_name)

    model = build_reid_backbone(
        name=backbone_name,
        num_classes=num_classes,
        pretrained=(ckpt is None and not args.dummy),
        num_stripes=int(cfg["reid"].get("num_stripes", 6)),
        part_dim=int(cfg["reid"].get("part_dim", 256)),
        use_self_attention=bool(cfg["reid"].get("use_self_attention", True)),
        use_ibn=bool(cfg["reid"].get("use_ibn", True)),
        dropout=float(cfg["reid"].get("dropout", 0.5)),
        ins_gamma=float(cfg["reid"].get("ins_gamma", 32.0)),
    ).to(device)
    if ckpt is not None:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)

    eval_tf = build_reid_transforms(image_height=img_h, image_width=img_w, is_train=False)

    if args.dummy:
        gallery_ds = DummyTBPGRDataset(num_samples=64, num_classes=16, image_height=img_h, image_width=img_w)
        query_ds = DummyTBPGRDataset(num_samples=32, num_classes=16, image_height=img_h, image_width=img_w)
    else:
        dataset_name = args.dataset or cfg["data"]["dataset"]
        data_root = args.data_root or cfg["data"]["data_root"]
        gallery_ds = PedestrianGalleryDataset(
            data_root=data_root,
            dataset=dataset_name,
            split="test",
            transform=eval_tf,
            remap_ids=False,
        )
        if not args.query_dir:
            raise ValueError("--query_dir must be provided unless --dummy is set.")
        query_ds = SyntheticQueryDataset(query_dir=args.query_dir, transform=eval_tf)

    num_workers = 0 if args.dummy else int(cfg["data"].get("num_workers", 4))
    gallery_loader = DataLoader(gallery_ds, batch_size=eval_bs, shuffle=False, num_workers=num_workers)
    query_loader = DataLoader(query_ds, batch_size=eval_bs, shuffle=False, num_workers=num_workers)

    # Pre-index or reload cached real gallery embeddings (gallery-side decoupling)
    if args.gallery_cache and os.path.isfile(args.gallery_cache):
        cached = torch.load(args.gallery_cache, map_location="cpu")
        gallery_feats, gallery_pids = cached["feats"], cached["pids"]
    else:
        gallery_feats, gallery_pids = extract_embeddings(model, gallery_loader, device)
        if args.gallery_cache:
            os.makedirs(os.path.dirname(args.gallery_cache) or ".", exist_ok=True)
            torch.save({"feats": gallery_feats, "pids": gallery_pids}, args.gallery_cache)

    query_feats, query_pids = extract_embeddings(model, query_loader, device)
    ranks = tuple(cfg["eval"].get("ranks", [1, 5, 10]))
    metrics = compute_reid_metrics(query_feats, query_pids, gallery_feats, gallery_pids, ranks=ranks)

    print("TBPGR Evaluation Results:")
    for k in ranks:
        print(f"  Rank@{k:<2d}: {metrics[f'R@{k}']:.2f}%")
    if cfg["eval"].get("compute_map", True):
        print(f"  mAP    : {metrics['mAP']:.2f}%")

    if args.save_results:
        os.makedirs(os.path.dirname(args.save_results) or ".", exist_ok=True)
        with open(args.save_results, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
