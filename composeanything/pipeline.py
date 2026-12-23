"""Step 4: Stable Diffusion 3 guided by the prior, on top of the stock diffusers pipeline.

OPR (Object Prior Reinforcement): the prior is noised once, to 91%. While the image goes from 100% to 91% noise
(the first 6 of 28 steps), the objects are put back from this noised prior after every step.
SCD (Spatial-Controlled Denoising): from 100% to 96% noise (the first 3 steps), each region attends to its own caption.
"""
import math

import torch
import torch.nn.functional as F
from diffusers import StableDiffusion3Pipeline


class ComposeAnythingPipeline(StableDiffusion3Pipeline):

    @torch.no_grad()
    def compose(self, prior, masks, scene, captions, seed=41, opr_steps=6, scd_steps=3, steps=28, guidance=7.0):
        """
        prior:    RGB image, the objects on a gray background
        masks:    bool tensor [K, H, W], one per object, from far to near
        scene:    caption of the whole image
        captions: K object captions in the order of the masks, then the background caption
        """
        device, dtype = self._execution_device, self.transformer.dtype
        height, width = masks.shape[1:]
        masks = masks.to(device).float()[None]

        # The objects in the latent (8 px) and in the image tokens (16 px). The last region is the background.
        in_prior = F.interpolate(masks.amax(1, keepdim=True), (height // 8, width // 8), mode="area") > 0.2
        regions = F.interpolate(masks, (height // 16, width // 16), mode="area")[0].flatten(1) > 0.5
        regions = torch.cat([regions, ~regions.any(0, keepdim=True)])

        # Captions: the scene first, then one per region. Each one is a pair (negative, positive) for guidance.
        texts = [scene, *captions]
        text, negative, pooled, negative_pooled = self.encode_prompt(texts, None, None, negative_prompt=[""] * len(texts), device=device)
        texts = [torch.stack(pair) for pair in zip(negative, text)]
        pooled = [torch.stack(pair) for pair in zip(negative_pooled, pooled)]

        # The noised prior initializes the objects, noise initializes the rest.
        self.scheduler.set_timesteps(steps, device=device)
        sigma = self.scheduler.sigmas[opr_steps].item()
        pixels = self.image_processor.preprocess(prior).to(device, self.vae.dtype)
        clean = (self.vae.encode(pixels).latent_dist.mode() - self.vae.config.shift_factor) * self.vae.config.scaling_factor
        noise = draw_noise(clean.shape, seed).to(device).float()
        noised_prior = sigma * noise + (1 - sigma) * clean.float()
        latents = torch.where(in_prior, noised_prior, noise).to(dtype)

        for i, t in enumerate(self.scheduler.timesteps):
            pair, times = torch.cat([latents, latents]), t.expand(2)
            if i < scd_steps:
                scene_weight = 0.5 if i == scd_steps - 1 else 0.0
                velocity = scd_forward(self.transformer, pair, times, texts, pooled, regions, scene_weight)
            else:
                velocity = self.transformer(pair, texts[0], pooled[0], times, return_dict=False)[0]
            negative, positive = velocity.chunk(2)
            latents = self.scheduler.step(negative + guidance * (positive - negative), t, latents, return_dict=False)[0]
            if i < opr_steps:
                latents = torch.where(in_prior, noised_prior, latents.float()).to(dtype)

        latents = latents / self.vae.config.scaling_factor + self.vae.config.shift_factor
        return self.image_processor.postprocess(self.vae.decode(latents.to(self.vae.dtype), return_dict=False)[0])[0]


def draw_noise(shape, seed):
    """The noise of the paper: torch.randn in bfloat16, as in torch 2.6. Newer versions give other noise for the same seed."""
    uniform = torch.rand(shape, generator=torch.Generator().manual_seed(seed)) * 2**24 % 256 / 256
    uniform = uniform.view(-1, 2, 8).bfloat16()
    radius = (-2 * (1 - uniform[:, 0]).log()).sqrt()
    angle = (2 * math.pi * uniform[:, 1].double()).bfloat16()
    return torch.stack([radius * angle.cos(), radius * angle.sin()], 1).view(shape)


def scd_forward(transformer, latents, times, texts, pooled, regions, scene_weight):
    """SD3Transformer2DModel.forward with one caption for the scene and one for each region."""
    x = transformer.pos_embed(latents)
    texts = [transformer.context_embedder(text) for text in texts]
    embeds = [transformer.time_text_embed(times, p) for p in pooled]
    for block in transformer.transformer_blocks:
        x, texts = scd_block(block, x, texts, embeds, regions, scene_weight)
    x = transformer.proj_out(transformer.norm_out(x, embeds[0]))
    p, (h, w) = transformer.config.patch_size, latents.shape[-2:]
    return x.unflatten(1, (h // p, w // p)).unflatten(-1, (p, p, -1)).permute(0, 5, 1, 3, 2, 4).flatten(4, 5).flatten(2, 3)


def scd_block(block, x, texts, embeds, regions, scene_weight):
    """JointTransformerBlock.forward, where the whole image attends to the scene caption and each region to its own."""
    last = block.context_pre_only  # the last block does not update the captions
    x_norm, gate, shift, scale, gate_ff = block.norm1(x, emb=embeds[0])
    if last:
        text_norm = [block.norm1_context(text, embed) for text, embed in zip(texts, embeds)]
    else:
        text_norm, *modulation = zip(*[block.norm1_context(text, emb=embed) for text, embed in zip(texts, embeds)])

    whole, text_out = block.attn(x_norm, encoder_hidden_states=text_norm[0])
    parts, text_outs = torch.zeros_like(whole), [text_out]
    for region, text in zip(regions, text_norm[1:]):  # from far to near: where objects overlap, the nearer one stays
        parts[:, region], text_out = block.attn(x_norm[:, region], encoder_hidden_states=text)
        text_outs.append(text_out)

    x = x + gate[:, None] * (scene_weight * whole + (1 - scene_weight) * parts)
    x = x + gate_ff[:, None] * block.ff(block.norm2(x) * (1 + scale[:, None]) + shift[:, None])
    if last:
        return x, None

    new_texts = []
    for text, out, gate, shift, scale, gate_ff in zip(texts, text_outs, *modulation):
        text = text + gate[:, None] * out
        new_texts.append(text + gate_ff[:, None] * block.ff_context(block.norm2_context(text) * (1 + scale[:, None]) + shift[:, None]))
    return x, new_texts
