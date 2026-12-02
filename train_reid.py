"""Train Module C visual Re-ID backbones exclusively on real pedestrian training galleries.

Default training setup:
- Trained strictly on real pedestrian images (decoupled from diffusion generator)
- SGD with momentum (0.9), lr=0.05, weight_decay=5e-4, batch_size=32, 60 epochs
- Random horizontal flipping (0.5), Random Erasing (0.2), dropout 0.5, ins-gamma=32
- Composite loss: lambda_id * L_id + lambda_con * L_con + lambda_tri * L_tri
"""

from __future__ import annotations

import argparse
import os
import random
from typing import Dict

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.datasets import DummyTBPGRDataset, PedestrianGalleryDataset, build_reid_transforms
from losses.reid_losses import TBPGRCompositeLoss
from models.reid_backbones import build_reid_backbone


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TBPGR Module C Visual Re-ID Backbone")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, default=None, help="cuhk_pedes | rstpreid | icfg_pedes")
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--backbone", type=str, default=None, help="resnet50_pcb_ibn | densenet | efficientnet | swin")
    parser.add_argument("--output_dir", type=str, default="outputs/reid")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--dummy", action="store_true", help="Run zero-data synthetic smoke training")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    set_seed(seed)

    dataset_name = args.dataset or cfg["data"]["dataset"]
    data_root = args.data_root or cfg["data"]["data_root"]
    backbone_name = args.backbone or cfg["reid"]["backbone"]
    epochs = args.epochs or int(cfg["train"]["epochs"])
    batch_size = args.batch_size or int(cfg["train"]["batch_size"])
    lr = args.lr or float(cfg["train"]["lr"])
    pretrained = (not args.no_pretrained) and bool(cfg["reid"].get("pretrained", True))

    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device", "cuda") != "cpu" else "cpu")

    img_h = int(cfg["data"]["image_height"])
    img_w = int(cfg["data"]["image_width"])
    if args.dummy:
        train_dataset = DummyTBPGRDataset(num_samples=64, num_classes=16, image_height=img_h, image_width=img_w)
        num_classes = train_dataset.num_classes
    else:
        train_tf = build_reid_transforms(
            image_height=img_h,
            image_width=img_w,
            is_train=True,
            random_flip_prob=float(cfg["data"].get("random_flip_prob", 0.5)),
            random_erasing_prob=float(cfg["data"].get("random_erasing_prob", 0.2)),
        )
        train_dataset = PedestrianGalleryDataset(
            data_root=data_root,
            dataset=dataset_name,
            split="train",
            transform=train_tf,
            remap_ids=True,
        )
        num_classes = train_dataset.num_classes

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0 if args.dummy else int(cfg["data"].get("num_workers", 4)),
        pin_memory=(device.type == "cuda"),
        drop_last=len(train_dataset) >= batch_size,
    )

    model = build_reid_backbone(
        name=backbone_name,
        num_classes=num_classes,
        pretrained=pretrained,
        num_stripes=int(cfg["reid"].get("num_stripes", 6)),
        part_dim=int(cfg["reid"].get("part_dim", 256)),
        use_self_attention=bool(cfg["reid"].get("use_self_attention", True)),
        use_ibn=bool(cfg["reid"].get("use_ibn", True)),
        dropout=float(cfg["reid"].get("dropout", 0.5)),
        ins_gamma=float(cfg["reid"].get("ins_gamma", 32.0)),
    ).to(device)

    criterion = TBPGRCompositeLoss(
        lambda_id=float(cfg["loss"]["lambda_id"]),
        lambda_con=float(cfg["loss"]["lambda_con"]),
        lambda_tri=float(cfg["loss"]["lambda_tri"]),
        triplet_margin=float(cfg["loss"]["triplet_margin"]),
        contrastive_margin=float(cfg["loss"]["contrastive_margin"]),
    )

    backbone_lr_mult = float(cfg["train"].get("backbone_lr_mult", 0.1))
    param_groups = [
        {"params": list(model.backbone_parameters()), "lr": lr * backbone_lr_mult},
        {"params": list(model.head_parameters()), "lr": lr},
    ]
    optimizer = torch.optim.SGD(
        param_groups,
        lr=lr,
        momentum=float(cfg["train"].get("momentum", 0.9)),
        weight_decay=float(cfg["train"].get("weight_decay", 5e-4)),
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(cfg["train"].get("lr_step_size", 40)),
        gamma=float(cfg["train"].get("lr_gamma", 0.1)),
    )

    os.makedirs(args.output_dir, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        running = {"total": 0.0, "id": 0.0, "con": 0.0, "tri": 0.0}
        steps = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad()
            out = model(images)
            losses = criterion(
                embeddings=out["embedding"],
                logits=out["logits"],
                labels=labels,
                global_logits=out.get("global_logits"),
            )
            losses["total"].backward()
            optimizer.step()

            for k in running:
                running[k] += float(losses[k].item())
            steps += 1

        scheduler.step()
        avg = {k: v / max(steps, 1) for k, v in running.items()}
        print(
            f"[Epoch {epoch:03d}/{epochs:03d}] "
            f"loss={avg['total']:.4f} (id={avg['id']:.4f}, con={avg['con']:.4f}, tri={avg['tri']:.4f})"
        )

        ckpt = {
            "epoch": epoch,
            "backbone": backbone_name,
            "num_classes": num_classes,
            "model_state_dict": model.state_dict(),
            "config": cfg,
        }
        torch.save(ckpt, os.path.join(args.output_dir, "last.pt"))
        if avg["total"] < best_loss:
            best_loss = avg["total"]
            torch.save(ckpt, os.path.join(args.output_dir, "best.pt"))

    print(f"Training complete. Checkpoints saved to {args.output_dir}")


if __name__ == "__main__":
    main()
