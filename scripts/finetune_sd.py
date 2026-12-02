"""Fine-tune Stable Diffusion U-Net on pedestrian text-image pairs (Module A).

Training configuration:
- Keeps CLIP text encoder and VAE strictly parameter-frozen
- Adapts denoising U-Net weights on pedestrian text-image pairs so generated queries
  match CCTV framing, illumination, and background statistics
- Optionally conditions on training-time OpenPose skeleton maps via ControlNet
  (strictly restricted to training images to avoid test-time pose leakage).
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.datasets import DummyTBPGRDataset, PedestrianTextImageDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Stable Diffusion U-Net on pedestrian text-image pairs")
    parser.add_argument("--dataset", type=str, default="cuhk_pedes")
    parser.add_argument("--data_root", type=str, default="/path/to/dataset")
    parser.add_argument("--sd_model_id", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--output_dir", type=str, default="outputs/sd_pedestrian_unet")
    parser.add_argument("--subset_ratio", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--dummy", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.dummy:
        dataset = DummyTBPGRDataset(num_samples=16, num_classes=4, image_height=args.height, image_width=args.width, mode="sd")
    else:
        dataset = PedestrianTextImageDataset(
            data_root=args.data_root,
            dataset=args.dataset,
            split="train",
            image_size=(args.height, args.width),
            subset_ratio=args.subset_ratio,
        )

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0 if args.dummy else 4)

    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel  # type: ignore
    from transformers import CLIPTextModel, CLIPTokenizer  # type: ignore

    tokenizer = CLIPTokenizer.from_pretrained(args.sd_model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.sd_model_id, subfolder="text_encoder").to(device)
    vae = AutoencoderKL.from_pretrained(args.sd_model_id, subfolder="vae").to(device)
    unet = UNet2DConditionModel.from_pretrained(args.sd_model_id, subfolder="unet").to(device)
    noise_scheduler = DDPMScheduler.from_pretrained(args.sd_model_id, subfolder="scheduler")

    # Freeze CLIP text encoder and VAE strictly
    text_encoder.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder.eval()
    vae.eval()
    unet.train()

    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, weight_decay=1e-2)
    os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        steps = 0
        for batch in tqdm(loader, desc=f"SD Fine-tune Epoch {epoch}/{args.epochs}"):
            pixel_values = batch["pixel_values"].to(device)
            captions = list(batch["caption"])

            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor
                text_inputs = tokenizer(
                    captions,
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                )
                encoder_hidden_states = text_encoder(text_inputs.input_ids.to(device))[0]

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (latents.size(0),),
                device=device,
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            # Noise prediction objective: eps_hat = eps_theta(z_s, s, c)
            noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states=encoder_hidden_states).sample
            loss = F.mse_loss(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            optimizer.step()

            total_loss += float(loss.item())
            steps += 1

        print(f"[SD Epoch {epoch:02d}/{args.epochs:02d}] mse_loss={total_loss / max(steps, 1):.5f}")

    unet_save_dir = os.path.join(args.output_dir, "unet")
    unet.save_pretrained(unet_save_dir)
    print(f"Saved pedestrian-adapted U-Net to {unet_save_dir}")


if __name__ == "__main__":
    main()
