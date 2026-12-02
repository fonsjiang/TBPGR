"""Module B: Interactive Text-Driven Local Feature Refinement.

Formulation:
    x_hat^r = R_edit(x_hat, t_r)
combining:
1. GPT-3 / GPT-3.5 prompt rewriter converting witness corrective instructions t_r
   into a minimally edited pedestrian description while keeping unchanged clauses fixed.
2. Prompt-to-Prompt cross-attention control (Hertz et al., 2022) injecting cached
   cross-attention maps from the initial query synthesis into the edited denoising
   trajectory so global body pose and layout remain fixed while targeted attributes change.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

from .generator import PedestrianDiffusionGenerator


class GPT3PromptRewriter:
    """Rewrites an initial pedestrian caption according to an eyewitness edit instruction."""

    SYSTEM_PROMPT = (
        "You are an eyewitness description editor for pedestrian retrieval. "
        "Given an initial pedestrian description and a local corrective instruction, "
        "return ONLY the rewritten single-sentence pedestrian description, preserving "
        "all unchanged clothing, pose, and accessory details verbatim."
    )

    def __init__(self, model: str = "gpt-3.5-turbo", api_key: Optional[str] = None) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")

    def rewrite(self, original_prompt: str, instruction: str) -> str:
        """Apply witness instruction via OpenAI API, or deterministic rule fallback if offline."""
        if self.api_key:
            try:
                from openai import OpenAI  # type: ignore

                client = OpenAI(api_key=self.api_key)
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": f"Original: {original_prompt}\nInstruction: {instruction}\nRewritten:",
                        },
                    ],
                    temperature=0.2,
                    max_tokens=128,
                )
                edited = (response.choices[0].message.content or "").strip()
                if edited:
                    return edited
            except Exception:
                pass

        return self._rule_based_rewrite(original_prompt, instruction)

    @staticmethod
    def _rule_based_rewrite(original_prompt: str, instruction: str) -> str:
        """Offline fallback supporting 'change/replace X to/with Y' or appending local details."""
        match = re.search(
            r"(?:change|replace|revise)\s+(?:the\s+)?(.+?)\s+(?:to|with|into)\s+(.+)",
            instruction.strip(),
            flags=re.IGNORECASE,
        )
        if match:
            src_phrase = match.group(1).strip().rstrip(".")
            dst_phrase = match.group(2).strip().rstrip(".")
            pattern = re.compile(re.escape(src_phrase), flags=re.IGNORECASE)
            if pattern.search(original_prompt):
                return pattern.sub(dst_phrase, original_prompt, count=1)
        return f"{original_prompt.rstrip('.')}, {instruction.strip().rstrip('.')}."


class CrossAttentionController:
    """Stores source cross-attention maps and injects them during Prompt-to-Prompt refinement."""

    def __init__(
        self,
        num_steps: int = 30,
        cross_replace_ratio: float = 0.8,
        mode: str = "record",
        token_align_map: Optional[torch.Tensor] = None,
    ) -> None:
        self.num_steps = num_steps
        self.cross_replace_steps = int(num_steps * cross_replace_ratio)
        self.mode = mode  # "record" | "inject" | "passthrough"
        self.token_align_map = token_align_map
        self.cur_step = 0
        self.layer_counter = 0
        self.num_att_layers = 0
        self.attention_store: Dict[Tuple[int, str], torch.Tensor] = {}

    def reset_step(self) -> None:
        self.cur_step = 0
        self.layer_counter = 0

    def step_callback(self) -> None:
        self.layer_counter += 1
        if self.num_att_layers > 0 and self.layer_counter >= self.num_att_layers:
            self.layer_counter = 0
            self.cur_step += 1

    def __call__(self, attn_probs: torch.Tensor, is_cross: bool, layer_name: str) -> torch.Tensor:
        if not is_cross:
            self.step_callback()
            return attn_probs

        key = (self.cur_step, layer_name)
        if self.mode == "record":
            self.attention_store[key] = attn_probs.detach().cpu()
        elif self.mode == "inject" and self.cur_step < self.cross_replace_steps:
            src_attn = self.attention_store.get(key)
            if src_attn is not None and src_attn.shape == attn_probs.shape:
                src_attn = src_attn.to(device=attn_probs.device, dtype=attn_probs.dtype)
                if self.token_align_map is not None:
                    mask = self.token_align_map.to(device=attn_probs.device, dtype=attn_probs.dtype)
                    # Preserve source attention on shared tokens; allow edited tokens to adapt
                    attn_probs = src_attn * mask + attn_probs * (1.0 - mask)
                else:
                    attn_probs = src_attn

        self.step_callback()
        return attn_probs


class P2PAttnProcessor:
    """Diffusers-compatible attention processor hooking cross-attention maps into controller."""

    def __init__(self, controller: CrossAttentionController, layer_name: str) -> None:
        self.controller = controller
        self.layer_name = layer_name

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        is_cross = encoder_hidden_states is not None
        context = encoder_hidden_states if is_cross else hidden_states

        query = attn.to_q(hidden_states)
        key = attn.to_k(context)
        value = attn.to_v(context)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        attn_probs = attn.get_attention_scores(query, key, attention_mask)
        attn_probs = self.controller(attn_probs, is_cross=is_cross, layer_name=self.layer_name)

        hidden_states = torch.bmm(attn_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states


class PromptToPromptEditor:
    """Interactive Module B orchestrator combining GPT-3 rewriting and cross-attention editing."""

    def __init__(
        self,
        generator: PedestrianDiffusionGenerator,
        rewriter: Optional[GPT3PromptRewriter] = None,
        cross_replace_steps: float = 0.8,
    ) -> None:
        self.generator = generator
        self.rewriter = rewriter or GPT3PromptRewriter()
        self.cross_replace_steps = cross_replace_steps

    def _compute_token_preserve_mask(self, src_prompt: str, dst_prompt: str) -> Optional[torch.Tensor]:
        """Mark unchanged CLIP token positions with 1.0 and edited token positions with 0.0."""
        pipe = self.generator.pipe
        if pipe is None or not hasattr(pipe, "tokenizer"):
            return None
        tok = pipe.tokenizer
        src_ids = tok(src_prompt, padding="max_length", max_length=tok.model_max_length, truncation=True).input_ids
        dst_ids = tok(dst_prompt, padding="max_length", max_length=tok.model_max_length, truncation=True).input_ids
        preserve = [1.0 if a == b else 0.0 for a, b in zip(src_ids, dst_ids)]
        return torch.tensor(preserve, dtype=torch.float32).view(1, 1, -1)

    def refine(
        self,
        original_prompt: str,
        instruction: str,
        width: int = 256,
        height: int = 512,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        seed: int = 42,
    ) -> Tuple[str, Image.Image, Image.Image]:
        """Run source synthesis (record cross-attention) followed by P2P local attribute edit."""
        self.generator.load()
        assert self.generator.pipe is not None

        edited_prompt = self.rewriter.rewrite(original_prompt, instruction)
        preserve_mask = self._compute_token_preserve_mask(original_prompt, edited_prompt)

        unet = self.generator.pipe.unet
        original_processors = dict(unet.attn_processors)
        controller = CrossAttentionController(
            num_steps=num_inference_steps,
            cross_replace_ratio=self.cross_replace_steps,
            mode="record",
            token_align_map=preserve_mask,
        )

        p2p_processors = {
            name: P2PAttnProcessor(controller=controller, layer_name=name)
            for name in original_processors
        }
        controller.num_att_layers = len(p2p_processors)
        unet.set_attn_processor(p2p_processors)

        try:
            # Pass 1: Synthesise source pedestrian query and record cross-attention maps
            controller.mode = "record"
            controller.reset_step()
            source_img = self.generator.generate(
                prompt=original_prompt,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                seed=seed,
            )

            # Pass 2: Synthesise refined query with fixed seed & preserved cross-attention maps
            controller.mode = "inject"
            controller.reset_step()
            refined_img = self.generator.generate(
                prompt=edited_prompt,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                seed=seed,
            )
        finally:
            unet.set_attn_processor(original_processors)

        return edited_prompt, source_img, refined_img
