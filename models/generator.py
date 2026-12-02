"""Module A: Text-Conditioned and Pose-Guided Pedestrian Generation.

Architecture:
- Frozen CLIP text encoder mapping witness description t -> semantic embedding c
- Time-conditioned cross-attention denoising U-Net (base or pedestrian fine-tuned)
- Parallel OpenPose ControlNet branch injecting full-body skeleton cues via
  zero-convolution skip connections
- Identity-independent canonical standing-pose template at inference time to
  guarantee zero target-pose leakage.
"""

from __future__ import annotations

import os
from typing import List, Optional

import torch
from PIL import Image

from utils.pose import CanonicalOpenPoseTemplate


class PedestrianDiffusionGenerator:
    """Wrapper around Stable Diffusion + OpenPose ControlNet for pedestrian query synthesis."""

    def __init__(
        self,
        sd_model_id: str = "runwayml/stable-diffusion-v1-5",
        controlnet_id: str = "lllyasviel/sd-controlnet-openpose",
        unet_checkpoint: Optional[str] = None,
        use_controlnet: bool = True,
        device: str = "cuda",
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        self.sd_model_id = sd_model_id
        self.controlnet_id = controlnet_id
        self.unet_checkpoint = unet_checkpoint
        self.use_controlnet = use_controlnet
        self.device = device if torch.cuda.is_available() or device == "cpu" else "cpu"
        self.dtype = dtype or (torch.float16 if self.device.startswith("cuda") else torch.float32)
        self.canonical_pose = CanonicalOpenPoseTemplate()
        self.pipe = None

    def load(self) -> None:
        """Lazily load Stable Diffusion (and optional ControlNet + fine-tuned U-Net weights)."""
        if self.pipe is not None:
            return
        from diffusers import (  # type: ignore
            ControlNetModel,
            DPMSolverMultistepScheduler,
            StableDiffusionControlNetPipeline,
            StableDiffusionPipeline,
            UNet2DConditionModel,
        )

        unet = None
        if self.unet_checkpoint and os.path.isdir(self.unet_checkpoint):
            unet = UNet2DConditionModel.from_pretrained(self.unet_checkpoint, torch_dtype=self.dtype)

        if self.use_controlnet:
            controlnet = ControlNetModel.from_pretrained(self.controlnet_id, torch_dtype=self.dtype)
            kwargs = {"controlnet": controlnet, "torch_dtype": self.dtype, "safety_checker": None}
            if unet is not None:
                kwargs["unet"] = unet
            self.pipe = StableDiffusionControlNetPipeline.from_pretrained(self.sd_model_id, **kwargs)
        else:
            kwargs = {"torch_dtype": self.dtype, "safety_checker": None}
            if unet is not None:
                kwargs["unet"] = unet
            self.pipe = StableDiffusionPipeline.from_pretrained(self.sd_model_id, **kwargs)

        # Keep CLIP text encoder strictly parameter-frozen
        self.pipe.text_encoder.requires_grad_(False)
        self.pipe.text_encoder.eval()
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.to(self.device)

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        pose_image: Optional[Image.Image] = None,
        width: int = 256,
        height: int = 512,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        controlnet_conditioning_scale: float = 0.8,
        negative_prompt: str = "cropped body, close-up portrait, distorted limbs, blurry, multiple people",
        seed: Optional[int] = None,
    ) -> Image.Image:
        """Synthesise a single full-body pedestrian query image from a natural-language caption."""
        self.load()
        assert self.pipe is not None

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        if self.use_controlnet:
            # At inference time, default to the identity-independent canonical full-body skeleton
            cond_pose = pose_image or self.canonical_pose.render(width=width, height=height)
            result = self.pipe(
                prompt=prompt,
                image=cond_pose,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                controlnet_conditioning_scale=controlnet_conditioning_scale,
                generator=generator,
            )
        else:
            result = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
            )
        return result.images[0]

    @torch.no_grad()
    def generate_batch(
        self,
        prompts: List[str],
        width: int = 256,
        height: int = 512,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        controlnet_conditioning_scale: float = 0.8,
        seed: int = 42,
    ) -> List[Image.Image]:
        """Generate one synthetic pedestrian image per test caption (automated single-turn protocol)."""
        images: List[Image.Image] = []
        for idx, prompt in enumerate(prompts):
            images.append(
                self.generate(
                    prompt=prompt,
                    width=width,
                    height=height,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    controlnet_conditioning_scale=controlnet_conditioning_scale,
                    seed=seed + idx,
                )
            )
        return images
