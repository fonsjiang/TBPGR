# TBPGR Data Interface Specification

TBPGR evaluates on three standard natural-language person Re-ID benchmarks while keeping the downstream visual Re-ID module strictly trained on **real** pedestrian training images and evaluated with **synthetic** generated queries.

## Supported Datasets & Expected Layout

### 1. CUHK-PEDES (`--dataset cuhk_pedes`)
```text
<data_root>/
├── reid_raw.json
└── imgs/
    ├── cam_a/...
    ├── CUHK01/...
    └── ...
```
Expected JSON entry schema (`reid_raw.json`):
```json
[
  {
    "id": 1,
    "file_path": "CUHK01/0363004.png",
    "captions": [
      "A pedestrian with a dark coat and jeans...",
      "The person is wearing a black jacket..."
    ],
    "split": "train"
  }
]
```

### 2. RSTPReid (`--dataset rstpreid`)
```text
<data_root>/
├── data_captions.json
└── imgs/
    └── ...
```
Expected JSON entry schema (`data_captions.json`):
```json
[
  {
    "id": 0,
    "img_path": "0000_c1_0004.jpg",
    "captions": ["...", "..."],
    "split": "train"
  }
]
```

### 3. ICFG-PEDES (`--dataset icfg_pedes`)
```text
<data_root>/
├── ICFG-PEDES.json
└── imgs/
    └── ...
```
Expected JSON entry schema (`ICFG-PEDES.json`):
```json
[
  {
    "id": 0,
    "file_path": "train/0000/0000_0001.jpg",
    "captions": ["..."],
    "split": "train"
  }
]
```

## Generated Synthetic Query Manifest (`query_dir/manifest.json`)

Produced automatically by `scripts/generate_queries.py` and consumed by `eval_retrieval.py`:
```json
[
  {
    "query_idx": 0,
    "person_id": 12001,
    "caption": "A man wearing a dark coat...",
    "generated_image_path": "query_000000.png",
    "source_file_path": "test/..."
  }
]
```

## Zero-Data Dry Run

Pass `--dummy` to `train_reid.py`, `eval_retrieval.py`, or `scripts/finetune_sd.py` to exercise the entire pipeline with synthetic tensors without downloading external data.
