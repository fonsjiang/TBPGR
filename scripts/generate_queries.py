"""Generate synthetic pedestrian query images for automated single-turn TBPGR evaluation.

For every test caption in CUHK-PEDES, RSTPReid, or ICFG-PEDES, synthesises one
full-body pedestrian image conditioned on the identity-independent canonical
OpenPose standing skeleton template (preventing test-time pose leakage) and saves
`manifest.json` for `eval_retrieval.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.datasets import load_benchmark_records
from models.generator import PedestrianDiffusionGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic pedestrian queries for TBPGR evaluation")
    parser.add_argument("--dataset", type=str, default="cuhk_pedes")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--sd_model_id", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--controlnet_id", type=str, default="lllyasviel/sd-controlnet-openpose")
    parser.add_argument("--unet_checkpoint", type=str, default=None, help="Path to fine-tuned U-Net directory (omit for Non-fine-tuned regime)")
    parser.add_argument("--disable_controlnet", action="store_true")
    parser.add_argument("--output_dir", type=str, default="outputs/generated_queries")
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--controlnet_scale", type=float, default=0.8)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--max_queries", type=int, default=None, help="Optional cap for debugging")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    records = load_benchmark_records(args.data_root, args.dataset, split=args.split)
    query_items = []
    for rec in records:
        for caption in rec.captions:
            query_items.append((rec.person_id, caption, rec.image_path))
    if args.max_queries is not None:
        query_items = query_items[: args.max_queries]

    generator = PedestrianDiffusionGenerator(
        sd_model_id=args.sd_model_id,
        controlnet_id=args.controlnet_id,
        unet_checkpoint=args.unet_checkpoint,
        use_controlnet=not args.disable_controlnet,
    )

    manifest = []
    for idx, (pid, caption, src_path) in enumerate(tqdm(query_items, desc="Generating queries")):
        img = generator.generate(
            prompt=caption,
            width=args.width,
            height=args.height,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            controlnet_conditioning_scale=args.controlnet_scale,
            seed=args.seed + idx,
        )
        fname = f"query_{idx:06d}.png"
        img.save(os.path.join(args.output_dir, fname))
        manifest.append(
            {
                "query_idx": idx,
                "person_id": pid,
                "caption": caption,
                "generated_image_path": fname,
                "source_file_path": src_path,
            }
        )

    manifest_path = os.path.join(args.output_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Generated {len(manifest)} synthetic queries -> {manifest_path}")


if __name__ == "__main__":
    main()
