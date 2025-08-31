# test_lora.py
import os
import torch
import torchvision.utils as vutils
from torch.utils.data import DataLoader, Subset

from diffusers import (
    AutoencoderKL,
    UNet2DConditionModel,
    ControlNetModel,
    DDIMScheduler,
)
from transformers import CLIPTokenizer, CLIPTextModel
from peft import PeftModel

from dataset_oa import OADataset
from severity_embedder import SeverityEmbedder


# ---------------- CONFIG ----------------
CFG = {
    "base_model": "runwayml/stable-diffusion-v1-5",
    "checkpoint": "/home/prof/mtliba/Projects/SD_C/checkpoints/oa_sd_controlnet_lora_full/epoch_14",
    "data_root": "/home/prof/mtliba/OAI_MOST_CROPS/oai",
    "out_dir": "test_outputs",
    "image_size": 512,
    "batch_size": 2,
    "num_samples": 16,          # set None for full test set
    "timesteps": 30,
    "guidance_scale": 4.0,
    "seed": 1234,
}


@torch.no_grad()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---------------- PATHS ----------------
    checkpoint = CFG["checkpoint"]
    out_dir = os.path.join(checkpoint, CFG["out_dir"])
    os.makedirs(out_dir, exist_ok=True)

    # ---------------- Load base models ----------------
    print(">>> Loading base components...")
    tokenizer = CLIPTokenizer.from_pretrained(CFG["base_model"], subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(CFG["base_model"], subfolder="text_encoder").to(device)
    vae = AutoencoderKL.from_pretrained(CFG["base_model"], subfolder="vae").to(device)
    unet = UNet2DConditionModel.from_pretrained(CFG["base_model"], subfolder="unet").to(device)

    # ---------------- Load ControlNet + Severity embedder ----------------
    print(">>> Loading ControlNet + Severity Embedder...")
    controlnet = ControlNetModel.from_pretrained(os.path.join(checkpoint, "controlnet")).to(device)
    sev = SeverityEmbedder(fourier_bands=16, out_dim=768, n_tokens=4).to(device)
    sev.load_state_dict(torch.load(os.path.join(checkpoint, "severity_embedder.pt"), map_location=device))

    # ---------------- Load UNet LoRA ----------------
    # --- LoRA load (correct for diffusers 0.35.1) ---
    lora_path = "/home/prof/mtliba/Projects/SD_C/checkpoints/oa_sd_controlnet_lora_full/epoch_14/unet_lora"
    print(f">>> Loading LoRA adapter from {lora_path}")

    # This expects a file like: {lora_path}/pytorch_lora_weights.safetensors
    unet.load_attn_procs(lora_path)

    # (optional) if you saved multiple adapters, you could also select one by name,
    # but for a single LoRA pack this is enough.
    print("✅ LoRA loaded via unet.load_attn_procs")


    # ---------------- Scheduler ----------------
    scheduler = DDIMScheduler.from_pretrained(CFG["base_model"], subfolder="scheduler")

    # ---------------- Dataset ----------------
    print(">>> Preparing test dataset...")
    test_ds = OADataset(
        root_dir=CFG["data_root"],
        mode="test",
        image_size=CFG["image_size"],
        mask_root_dir=None,
        use_auto_edges_if_missing=True,
    )
    if CFG["num_samples"] is not None:
        test_ds = Subset(test_ds, list(range(min(CFG["num_samples"], len(test_ds)))))

    test_dl = DataLoader(test_ds, batch_size=CFG["batch_size"], shuffle=False)

    latent_scale = 0.18215

    def encode_imgs(x):
        return vae.encode(x).latent_dist.sample() * latent_scale

    def decode_latents(latents):
        imgs = vae.decode(latents / latent_scale).sample
        imgs = imgs.clamp(-1, 1)
        return (imgs + 1.0) / 2.0

    def get_text_emb(batch, prompt):
        inputs = tokenizer([prompt] * batch, padding='max_length',
                           max_length=tokenizer.model_max_length, return_tensors='pt').to(device)
        return text_encoder(inputs.input_ids)[0]

    # ---------------- Inference loop ----------------
    print(">>> Running inference...")
    for i, batch in enumerate(test_dl):
        pixel_values = batch['pixel_values'].to(device)   # real image [-1,1]
        control_values = batch['control_values'].to(device)
        kl = batch['kl'].to(device, dtype=torch.long)

        B, _, H, W = pixel_values.shape
        g = torch.Generator(device=device).manual_seed(CFG["seed"] + i)
        latents = torch.randn((B, 4, H // 8, W // 8), device=device, generator=g)

        txt_cond = get_text_emb(B, "knee x-ray")
        sev_tokens = sev(kl, drop_prob=0.0).to(dtype=txt_cond.dtype)
        enc_cond = torch.cat([txt_cond, sev_tokens], dim=1)

        txt_uncond = get_text_emb(B, "")
        enc_uncond = torch.cat([txt_uncond, torch.zeros_like(sev_tokens)], dim=1)

        scheduler.set_timesteps(CFG["timesteps"], device=device)
        for t in scheduler.timesteps:
            model_in = scheduler.scale_model_input(latents, t)

            down_c, mid_c = controlnet(model_in, t, encoder_hidden_states=enc_cond,
                                       controlnet_cond=control_values, return_dict=False)
            down_u, mid_u = controlnet(model_in, t, encoder_hidden_states=enc_uncond,
                                       controlnet_cond=control_values, return_dict=False)

            eps_c = unet(model_in, t, encoder_hidden_states=enc_cond,
                         down_block_additional_residuals=down_c,
                         mid_block_additional_residual=mid_c).sample
            eps_u = unet(model_in, t, encoder_hidden_states=enc_uncond,
                         down_block_additional_residuals=down_u,
                         mid_block_additional_residual=mid_u).sample

            eps = eps_u + CFG["guidance_scale"] * (eps_c - eps_u)
            latents = scheduler.step(eps, t, latents).prev_sample

        gen = decode_latents(latents)
        reals = (pixel_values + 1) / 2.0
        ctrls = control_values if control_values.shape[1] == 3 else control_values.repeat(1, 3, 1, 1)

        grid = torch.cat([reals, ctrls, gen], dim=0)
        vutils.save_image(grid, os.path.join(out_dir, f"batch_{i}.png"), nrow=B)
        print(f"Saved: batch_{i}.png")

    print("✅ Inference complete. Outputs in:", out_dir)


if __name__ == "__main__":
    main()
