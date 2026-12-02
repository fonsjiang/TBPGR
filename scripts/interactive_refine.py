"""Interactive Module B demo: GPT-3 prompt rewriting + Prompt-to-Prompt local refinement."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.generator import PedestrianDiffusionGenerator
from models.refiner import GPT3PromptRewriter, PromptToPromptEditor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive TBPGR Module B Local Attribute Refinement")
    parser.add_argument("--prompt", type=str, required=True, help="Initial eyewitness description")
    parser.add_argument("--instruction", type=str, required=True, help="Corrective local editing instruction")
    parser.add_argument("--sd_model_id", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--controlnet_id", type=str, default="lllyasviel/sd-controlnet-openpose")
    parser.add_argument("--unet_checkpoint", type=str, default=None)
    parser.add_argument("--openai_model", type=str, default="gpt-3.5-turbo")
    parser.add_argument("--cross_replace_steps", type=float, default=0.8)
    parser.add_argument("--output_dir", type=str, default="outputs/refined_demo")
    parser.add_argument("--rewrite_only", action="store_true", help="Only test prompt rewriting without running diffusion")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rewriter = GPT3PromptRewriter(model=args.openai_model)
    edited_prompt = rewriter.rewrite(args.prompt, args.instruction)
    print(f"Original prompt : {args.prompt}")
    print(f"Instruction     : {args.instruction}")
    print(f"Edited prompt   : {edited_prompt}")

    if args.rewrite_only:
        return

    os.makedirs(args.output_dir, exist_ok=True)
    generator = PedestrianDiffusionGenerator(
        sd_model_id=args.sd_model_id,
        controlnet_id=args.controlnet_id,
        unet_checkpoint=args.unet_checkpoint,
    )
    editor = PromptToPromptEditor(
        generator=generator,
        rewriter=rewriter,
        cross_replace_steps=args.cross_replace_steps,
    )
    _, src_img, ref_img = editor.refine(
        original_prompt=args.prompt,
        instruction=args.instruction,
        seed=args.seed,
    )
    src_path = os.path.join(args.output_dir, "initial_query.png")
    ref_path = os.path.join(args.output_dir, "refined_query.png")
    src_img.save(src_path)
    ref_img.save(ref_path)
    print(f"Saved initial query -> {src_path}")
    print(f"Saved refined query -> {ref_path}")


if __name__ == "__main__":
    main()
