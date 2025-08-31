import os
import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from accelerate import Accelerator
import torchvision.utils as vutils

from diffusers import (
    AutoencoderKL,
    UNet2DConditionModel,
    ControlNetModel,
    DDPMScheduler,   # training
    DDIMScheduler,   # visualization sampling
)
from transformers import CLIPTextModel, CLIPTokenizer

# PEFT (LoRA) for diffusers>=0.35
from peft import LoraConfig

from dataset_oa import OADataset
from severity_embedder import SeverityEmbedder, ordinal_regularizer


# -------------------- CLI --------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_name', type=str, default='runwayml/stable-diffusion-v1-5')

    # paths
    p.add_argument('--train_dir', type=str, default='/home/prof/mtliba/OAI_MOST_CROPS/oai')
    p.add_argument('--mask_root', type=str, default=None, help='explicit mask root dir (optional)')
    p.add_argument('--output_dir', type=str, default='/home/prof/mtliba/Projects/SD_C/checkpoints/oa_sd_controlnet')

    # training
    p.add_argument('--image_size', type=int, default=512)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--mixed_precision', type=str, default='fp16', choices=['no', 'fp16', 'bf16'])
    p.add_argument('--seed', type=int, default=42)

    # conditioning
    p.add_argument('--severity_drop_prob', type=float, default=0.1)
    p.add_argument('--ordinal_loss_weight', type=float, default=0.01)
    p.add_argument('--controlnet_from_unet', action='store_true', help='init ControlNet from UNet config')

    # LoRA (UNet)
    p.add_argument('--enable_unet_lora', action='store_true', help='train UNet via LoRA adapters')
    p.add_argument('--unet_lora_rank', type=int, default=8)
    p.add_argument('--unet_lora_alpha', type=int, default=8)
    p.add_argument('--adapter_name', type=str, default='oa_lora')

    # debug/limits
    p.add_argument('--max_train_samples', type=int, default=None, help='limit the training dataset to N samples')
    p.add_argument('--max_steps_per_epoch', type=int, default=None, help='limit number of steps per epoch')

    # visualization
    p.add_argument('--visualize_each_epoch', action='store_true', help='save samples after each epoch')
    p.add_argument('--viz_samples', type=int, default=4)
    p.add_argument('--viz_steps', type=int, default=25)
    p.add_argument('--guidance_scale', type=float, default=3.5)
    p.add_argument('--viz_seed', type=int, default=0)

    return p.parse_args()


def main():
    args = parse_args()

    # Reproducibility & perf
    from accelerate.utils import set_seed
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    accelerator = Accelerator(mixed_precision=args.mixed_precision)
    device = accelerator.device
    os.makedirs(args.output_dir, exist_ok=True)

    # ---------- Load SD v1.5 components ----------
    tokenizer = CLIPTokenizer.from_pretrained(args.model_name, subfolder='tokenizer')
    text_encoder = CLIPTextModel.from_pretrained(args.model_name, subfolder='text_encoder')
    vae = AutoencoderKL.from_pretrained(args.model_name, subfolder='vae')
    unet = UNet2DConditionModel.from_pretrained(args.model_name, subfolder='unet')

    # ControlNet
    if args.controlnet_from_unet:
        controlnet = ControlNetModel.from_unet(unet)
    else:
        controlnet = ControlNetModel.from_pretrained('lllyasviel/sd-controlnet-canny')

    # Schedulers
    train_scheduler = DDPMScheduler.from_pretrained(args.model_name, subfolder='scheduler')
    viz_scheduler   = DDIMScheduler.from_pretrained(args.model_name, subfolder='scheduler')

    # Severity embedder
    sev = SeverityEmbedder(fourier_bands=16, out_dim=768, n_tokens=4)

    # ---------- Dataset / Dataloader ----------
    ds = OADataset(
        root_dir=args.train_dir,
        mode="train",
        image_size=args.image_size,
        mask_root_dir=args.mask_root,
        use_auto_edges_if_missing=True,
    )
    if args.max_train_samples is not None:
        max_n = min(args.max_train_samples, len(ds))
        ds = Subset(ds, list(range(max_n)))

    dl = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )

    # ---------- LoRA on UNet (PEFT adapter path) ----------
    if args.enable_unet_lora:
        # Freeze base UNet first
        for p in unet.parameters():
            p.requires_grad = False

        # Define LoRA config: targets match diffusers UNet attn projections
        peft_cfg = LoraConfig(
            r=args.unet_lora_rank,
            lora_alpha=args.unet_lora_alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],  # typical for SD1.5 UNet
        )

        # Add adapter and activate it
        try:
            unet.add_adapter(peft_config=peft_cfg, adapter_name=args.adapter_name)
        except TypeError:
            # positional fallback (older signature)
            unet.add_adapter(peft_cfg, args.adapter_name)

        if hasattr(unet, "set_adapters"):
            unet.set_adapters([args.adapter_name])
        elif hasattr(unet, "set_adapter"):
            unet.set_adapter(args.adapter_name)

        # Keep UNet in train() so LoRA layers get gradients
        unet.train()
    else:
        # Fully frozen UNet (no LoRA)
        for p in unet.parameters():
            p.requires_grad = False
        unet.eval()

    # ---------- Optimizer ----------
    # Always train ControlNet + SeverityEmbedder; include LoRA params if enabled.
    trainable_params = list(controlnet.parameters()) + list(sev.parameters())
    if args.enable_unet_lora:
        trainable_params += [p for p in unet.parameters() if p.requires_grad]

    opt = torch.optim.AdamW(
        trainable_params, lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=1e-2,
    )

    # ---------- Prepare trainables (+ loader) with Accelerate ----------
    to_prepare = [controlnet]
    if args.enable_unet_lora:
        to_prepare.append(unet)
    to_prepare.extend([sev, opt, dl])

    prepared = accelerator.prepare(*to_prepare)
    idx = 0
    controlnet = prepared[idx]; idx += 1
    if args.enable_unet_lora:
        unet = prepared[idx]; idx += 1
    sev = prepared[idx]; idx += 1
    opt = prepared[idx]; idx += 1
    dl = prepared[idx]; idx += 1

    # ---------- Place frozen modules on device ----------
    vae.to(device)
    text_encoder.to(device)
    for m in (vae, text_encoder):
        m.eval()
        for p in m.parameters():
            p.requires_grad = False

    # Optional: xformers
    try:
        unet.enable_xformers_memory_efficient_attention()
        controlnet.enable_xformers_memory_efficient_attention()
    except Exception:
        pass

    latent_scale = 0.18215
    global_step = 0

    # -------------- Helpers --------------
    _cached_txt = {}

    def get_text_emb(batch_size: int, prompt: str = "knee x-ray") -> torch.Tensor:
        key = (prompt, batch_size)
        if key in _cached_txt:
            return _cached_txt[key]
        inputs = tokenizer([prompt] * batch_size, padding='max_length',
                           max_length=tokenizer.model_max_length, return_tensors='pt').to(device)
        with torch.no_grad():
            emb = text_encoder(inputs.input_ids)[0]  # (B, T, 768) on device
        _cached_txt[key] = emb
        return emb

    @torch.no_grad()
    def encode_imgs(x: torch.Tensor) -> torch.Tensor:
        # x: (B,3,H,W) in [-1,1] -> latents (B,4,h,w)
        return vae.encode(x).latent_dist.sample() * latent_scale

    @torch.no_grad()
    def decode_latents(latents: torch.Tensor) -> torch.Tensor:
        imgs = vae.decode(latents / latent_scale).sample
        imgs = imgs.clamp(-1, 1)
        return (imgs + 1.0) / 2.0

    @torch.no_grad()
    def visualize_epoch(sample_controls: torch.Tensor, sample_kls: torch.Tensor,
                        steps: int, guidance_scale: float, seed: int, out_dir: str):
        # ControlNet eval for viz; LoRA stays active on UNet
        ctrl_was_train = controlnet.training
        controlnet.eval()

        B = min(args.viz_samples, sample_controls.shape[0])
        H, W = sample_controls.shape[-2], sample_controls.shape[-1]
        g = torch.Generator(device=device).manual_seed(seed)
        latents = torch.randn((B, 4, H // 8, W // 8), device=device, generator=g)

        txt_cond = get_text_emb(B, "knee x-ray")
        sev_tokens = sev(sample_kls[:B].long().to(device), drop_prob=0.0)
        sev_tokens = sev_tokens.to(dtype=txt_cond.dtype)
        enc_cond = torch.cat([txt_cond, sev_tokens], dim=1)

        txt_uncond = get_text_emb(B, "")
        enc_uncond = torch.cat([txt_uncond, torch.zeros_like(sev_tokens)], dim=1)

        viz_scheduler.set_timesteps(steps, device=device)
        with accelerator.autocast():
            for t in viz_scheduler.timesteps:
                model_in = viz_scheduler.scale_model_input(latents, t)

                # Control residuals
                down_c, mid_c = controlnet(
                    model_in, t, encoder_hidden_states=enc_cond,
                    controlnet_cond=sample_controls[:B].to(device),
                    return_dict=False
                )
                down_u, mid_u = controlnet(
                    model_in, t, encoder_hidden_states=enc_uncond,
                    controlnet_cond=sample_controls[:B].to(device),
                    return_dict=False
                )

                # Noise preds
                eps_c = unet(
                    model_in, t, encoder_hidden_states=enc_cond,
                    down_block_additional_residuals=down_c,
                    mid_block_additional_residual=mid_c
                ).sample
                eps_u = unet(
                    model_in, t, encoder_hidden_states=enc_uncond,
                    down_block_additional_residuals=down_u,
                    mid_block_additional_residual=mid_u
                ).sample

                eps = eps_u + guidance_scale * (eps_c - eps_u)
                latents = viz_scheduler.step(eps, t, latents).prev_sample

        imgs = decode_latents(latents)
        vutils.save_image(imgs, os.path.join(out_dir, 'gen.png'), nrow=min(4, B))
        ctrl = sample_controls[:B].clamp(0, 1)
        ctrl_vis = ctrl if ctrl.shape[1] == 3 else ctrl.repeat(1, 3, 1, 1)
        vutils.save_image(ctrl_vis, os.path.join(out_dir, 'control.png'), nrow=min(4, B))

        if ctrl_was_train:
            controlnet.train()

    accelerator.print(f"Training on {len(ds)} samples…")

    # -------------- Training loop --------------
    for epoch in range(args.epochs):
        controlnet.train()
        if args.enable_unet_lora:
            unet.train()
        sev.train()

        for step, batch in enumerate(dl):
            with accelerator.accumulate(controlnet):
                pixel_values   = batch['pixel_values'].to(device)      # [-1,1]
                control_values = batch['control_values'].to(device)    # [0,1]
                kl             = batch['kl'].to(device, dtype=torch.long)

                # Encode targets to latents
                with torch.no_grad(), accelerator.autocast():
                    latents = encode_imgs(pixel_values)

                with accelerator.autocast():
                    # Sample noise & timesteps
                    noise = torch.randn_like(latents)
                    bsz = latents.shape[0]
                    timesteps = torch.randint(
                        0, train_scheduler.config.num_train_timesteps,
                        (bsz,), device=device, dtype=torch.long
                    )
                    noisy_latents = train_scheduler.add_noise(latents, noise, timesteps)

                    # Scale inputs for scheduler
                    model_in = train_scheduler.scale_model_input(noisy_latents, timesteps)

                    # Conditioning
                    txt = get_text_emb(bsz)  # (B, T_text, 768)
                    sev_tokens = sev(kl, drop_prob=args.severity_drop_prob).to(dtype=txt.dtype)
                    enc_states = torch.cat([txt, sev_tokens], dim=1)

                    # ControlNet forward
                    down_res, mid_res = controlnet(
                        model_in,
                        timesteps,
                        encoder_hidden_states=enc_states,
                        controlnet_cond=control_values,
                        return_dict=False,
                    )

                    # UNet predicts noise with ControlNet residuals
                    model_pred = unet(
                        model_in,
                        timesteps,
                        encoder_hidden_states=enc_states,
                        down_block_additional_residuals=down_res,
                        mid_block_additional_residual=mid_res,
                    ).sample

                    # Loss: denoising MSE + ordinal reg in fp32 for stability
                    loss = F.mse_loss(model_pred.float(), noise.float())
                    if args.ordinal_loss_weight > 0:
                        loss = loss + args.ordinal_loss_weight * ordinal_regularizer(sev, kl)

                accelerator.backward(loss)
                opt.step()
                opt.zero_grad()
                global_step += 1

                if accelerator.is_main_process and (global_step % 50 == 0):
                    accelerator.print(f"[epoch {epoch} step {step}] loss {loss.item():.4f}")

                if args.max_steps_per_epoch is not None and (step + 1) >= args.max_steps_per_epoch:
                    break

        # ----- Save checkpoint -----
        #accelerator.wait_for_everyone()
        with accelerator.main_process_first():
        #if accelerator.is_main_process:
            save_dir = os.path.join(args.output_dir, f"epoch_{epoch}")
            os.makedirs(save_dir, exist_ok=True)

            # ControlNet full weights
            accelerator.unwrap_model(controlnet).save_pretrained(os.path.join(save_dir, 'controlnet'))

            # Severity embedder
            torch.save(accelerator.unwrap_model(sev).state_dict(),
                       os.path.join(save_dir, 'severity_embedder.pt'))

            # UNet LoRA adapter only — use the adapter-aware API (avoid save_attn_procs)
            if args.enable_unet_lora:
                um = accelerator.unwrap_model(unet)
                if hasattr(um, "save_lora_adapter"):
                    um.save_lora_adapter(os.path.join(save_dir, "unet_lora"), adapter_name=args.adapter_name)
                else:
                    # Fallback: directly pull PEFT state dict
                    from peft import get_peft_model_state_dict
                    state_dict = get_peft_model_state_dict(um, adapter_name=args.adapter_name)
                    torch.save(state_dict, os.path.join(save_dir, f"unet_lora_{args.adapter_name}.bin"))

            # Log args
            with open(os.path.join(save_dir, 'training_args.txt'), 'w') as f:
                f.write(str(vars(args)))
            with open(os.path.join(args.output_dir, 'last'), 'w') as f:
                f.write(save_dir)

            # ----- Visualization -----
            if args.visualize_each_epoch:
                try:
                    Bviz = min(args.viz_samples, control_values.shape[0])
                    viz_dir = os.path.join(save_dir, "viz")
                    os.makedirs(viz_dir, exist_ok=True)
                    visualize_epoch(
                        sample_controls=control_values[:Bviz].to(device),
                        sample_kls=kl[:Bviz].to(device),
                        steps=args.viz_steps,
                        guidance_scale=args.guidance_scale,
                        seed=args.viz_seed,
                        out_dir=viz_dir,
                    )
                    reals = (pixel_values[:Bviz].clamp(-1, 1) + 1) / 2.0
                    vutils.save_image(reals, os.path.join(viz_dir, 'real.png'), nrow=min(4, Bviz))
                except Exception as e:
                    accelerator.print(f"[viz] failed: {e}")
        accelerator.wait_for_everyone()

    accelerator.print("Training complete.")


if __name__ == '__main__':
    main()
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
# CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes 2 train_sd_controlnet_oa_lora.py \
#   --batch_size 8 \
#   --epochs 20 \
#   --num_workers 8 \
#   --mixed_precision fp16 \
#   --seed 42 \
#   --enable_unet_lora --unet_lora_rank 8 --unet_lora_alpha 8 \
#   --visualize_each_epoch --viz_samples 4 --viz_steps 50 --guidance_scale 4.0 \
#   --output_dir /home/prof/mtliba/Projects/SD_C/checkpoints/oa_sd_controlnet_lora_r8
