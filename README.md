# TBPGR: Text-Based Pedestrian Image Generation Guided Re-identification

[![Paper](https://img.shields.io/badge/Paper-Information%20Fusion%202025-blue)](#citation)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c)](#installation)

Official PyTorch implementation of **TBPGR** (*Text-Based Pedestrian Image Generation Guided Re-identification*) from:

> F. Jiang, S. Yang, M. W. Jones, and L. Zhang, *"From attributes to natural language: A survey and foresight on text-based person re-identification,"* **Information Fusion**, vol. 118, art. 102879, 2025, doi: [10.1016/j.inffus.2024.102879](https://doi.org/10.1016/j.inffus.2024.102879).

<p align="center">
  <img width="1404" alt="image gene person Re-ID" src="https://github.com/user-attachments/assets/5d0841de-c3e5-432f-9cc1-f695e7d7d614">
</p>

---

## Overview

TBPGR reformulates cross-modal text-based person re-identification into an inspectable, generation-guided visual retrieval pipeline:

$$
\text{Text query } t \xrightarrow{\text{Synthesise and Refine}} \text{Synthetic visual query } \hat{x}^{r} \xrightarrow{\text{Visual Re-ID}} \text{Gallery ranking}
$$

The codebase implements three modular components:
1. **Module A — Text-Conditioned & Pose-Guided Pedestrian Generation** (`models/generator.py`, `scripts/finetune_sd.py`, `scripts/generate_queries.py`): Frozen CLIP text encoder + Stable Diffusion cross-attention U-Net (off-the-shelf or pedestrian-domain fine-tuned) + OpenPose ControlNet using an identity-independent canonical full-body standing-pose template at inference time to prevent pose leakage.
2. **Module B — Interactive Text-Driven Local Feature Refinement** (`models/refiner.py`, `scripts/interactive_refine.py`): Human-in-the-loop iterative local editing combining GPT-3 prompt rewriting with Prompt-to-Prompt cross-attention map preservation.
3. **Module C — Generated-Query Visual Re-ID** (`models/reid_backbones.py`, `train_reid.py`, `eval_retrieval.py`): Visual Re-ID encoders trained exclusively on real pedestrian galleries (`ResNet-50 + SA + PCB + IBN` primary configuration, plus `DenseNet-121`, `EfficientNet-B0`, and `Swin-T`), optimised jointly with identity, pairwise contrastive, and batch-hard triplet losses ($\mathcal{L} = \lambda_{\mathrm{id}}\mathcal{L}_{\mathrm{id}} + \lambda_{\mathrm{con}}\mathcal{L}_{\mathrm{con}} + \lambda_{\mathrm{tri}}\mathcal{L}_{\mathrm{tri}}$).

---

## Project Structure

```text
TBPGR/
├── configs/
│   └── default.yaml              # Training, generation, and evaluation hyperparameters
├── data/
│   ├── README.md                 # Expected directory layout & JSON schema for benchmarks
│   ├── __init__.py
│   └── datasets.py               # CUHK-PEDES / RSTPReid / ICFG-PEDES + Dummy interfaces
├── losses/
│   ├── __init__.py
│   └── reid_losses.py            # ID (ins-gamma=32), Contrastive, and Triplet losses
├── models/
│   ├── __init__.py
│   ├── generator.py              # Module A: Frozen CLIP + SD U-Net + OpenPose ControlNet
│   ├── refiner.py                # Module B: GPT-3 rewriter + Prompt-to-Prompt editor
│   └── reid_backbones.py         # Module C: ResNet50+SA+PCB+IBN, DenseNet, EfficientNet, Swin
├── scripts/
│   ├── finetune_sd.py            # Paired text-image U-Net domain adaptation (CLIP frozen)
│   ├── generate_queries.py       # Single-turn automated synthetic query generation
│   └── interactive_refine.py     # Multi-turn witness local attribute refinement demo
├── utils/
│   ├── __init__.py
│   ├── metrics.py                # Cosine similarity ranking, Rank@1/5/10 & mAP
│   └── pose.py                   # OpenPose extraction (train) & canonical pose template (test)
├── train_reid.py                 # Train visual Re-ID backbone strictly on real galleries
├── eval_retrieval.py             # Evaluate synthetic queries against cached real gallery
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/fonsjiang/TBPGR.git
cd TBPGR
pip install -r requirements.txt
```

---

## Data Interface

No raw dataset files are included. See [`data/README.md`](data/README.md) for the expected folder structure and JSON schema for **CUHK-PEDES**, **RSTPReid**, and **ICFG-PEDES**. You can also pass `--dummy` to verify training and evaluation with synthetic in-memory data.

---

## Quick Start

### 1. Train Visual Re-ID Backbone on Real Gallery Images (Module C)
```bash
python train_reid.py \
  --config configs/default.yaml \
  --dataset cuhk_pedes \
  --data_root /path/to/CUHK-PEDES \
  --backbone resnet50_pcb_ibn \
  --output_dir outputs/cuhk_resnet50_pcb_ibn
```

### 2. Optional: Fine-Tune Stable Diffusion U-Net on Pedestrian Pairs (Module A)
```bash
python scripts/finetune_sd.py \
  --dataset cuhk_pedes \
  --data_root /path/to/CUHK-PEDES \
  --output_dir outputs/sd_pedestrian_unet
```

### 3. Generate Synthetic Pedestrian Queries (Automated Single-Turn Protocol)
```bash
python scripts/generate_queries.py \
  --dataset cuhk_pedes \
  --data_root /path/to/CUHK-PEDES \
  --unet_checkpoint outputs/sd_pedestrian_unet/unet \
  --output_dir outputs/generated_queries/cuhk_pedes
```

### 4. Evaluate Generated Queries Against Real Gallery
```bash
python eval_retrieval.py \
  --config configs/default.yaml \
  --dataset cuhk_pedes \
  --data_root /path/to/CUHK-PEDES \
  --query_dir outputs/generated_queries/cuhk_pedes \
  --backbone resnet50_pcb_ibn \
  --checkpoint outputs/cuhk_resnet50_pcb_ibn/best.pt
```

### 5. Interactive Local Feature Refinement (Module B)
```bash
python scripts/interactive_refine.py \
  --prompt "A pedestrian wearing a black coat and dark trousers" \
  --instruction "Change the black coat to a short black leather jacket" \
  --output_dir outputs/refined_demo
```

---

## Default Hyperparameters

| Parameter | Value |
| :--- | :--- |
| Visual Backbone (Primary) | ResNet-50 + Self-Attention + PCB ($M=6$) + IBN-a |
| Alternative Backbones | DenseNet-121, EfficientNet-B0, Swin-T |
| Optimiser | SGD (momentum `0.9`, `lr = 0.05`, weight decay `5e-4`) |
| Batch Size / Epochs | `32` / `60` |
| Dropout / `ins-gamma` | `0.5` / `32` |
| Augmentations | Random horizontal flip (`0.5`), Random Erasing (`p = 0.2`) |
| Objectives | $\lambda_{\mathrm{id}}\mathcal{L}_{\mathrm{id}} + \lambda_{\mathrm{con}}\mathcal{L}_{\mathrm{con}} + \lambda_{\mathrm{tri}}\mathcal{L}_{\mathrm{tri}}$ |
| Evaluation Metrics | Rank@1, Rank@5, Rank@10 (plus optional mAP) |

---

## Citation

If you find this repository helpful in your research, please cite:

```bibtex
@article{jiang2025attributes,
  title={From attributes to natural language: A survey and foresight on text-based person re-identification},
  author={Jiang, Fanzhi and Yang, Su and Jones, Mark W. and Zhang, Liumei},
  journal={Information Fusion},
  volume={118},
  pages={102879},
  year={2025},
  publisher={Elsevier},
  doi={10.1016/j.inffus.2024.102879}
}
```
