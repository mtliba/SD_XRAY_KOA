# infer_5grid.py
import os
import argparse
import torch
import torchvision.utils as vutils

from diffusers import AutoencoderKL, UNet2DConditionModel, ControlNetModel, DDIMScheduler
from transformers import CLIPTextModel, CLIPTokenizer

from dataset_oa import OADataset
from severity_embedder import SeverityEmbedder


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    # Models / checkpoints
    ap.add_argument("--base_model", type=str, default="runwayml/stable-diffusion-v1-5")
    ap.add_argument("--ckpt_dir", type=str, required=True,
                    help="e.g. .../checkpoints/oa_sd_controlnet_lora_full/epoch_14")
    ap.add_argument("--mask_root", type=str, default=None)

    # Data (we only take 5 samples from this split)
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--mode", type=str, default="test", choices=["train","val","test"])
    ap.add_argument("--image_size", type=int, default=512)
    ap.add_argument("--num_workers", type=int, default=2)

    # Sampling
    ap.add_argument("--grades", type=int, nargs="+", default=[0,1,2,3,4],
                    help="Grades to sweep across columns")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance_scale", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)

    # Output
    ap.add_argument("--out_dir", type=str, default="./infer_grid_out")
    ap.add_argument("--grid_name", type=str, default="grid.png")
    ap.add_argument("--ctrl_grid_name", type=str, default="control_grid.png")

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    latent_scale = 0.18215
    G = len(args.grades)

    # ====== Load base components ======
    tokenizer    = CLIPTokenizer.from_pretrained(args.base_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.base_model, subfolder="text_encoder").to(device)
    vae          = AutoencoderKL.from_pretrained(args.base_model, subfolder="vae").to(device)
    unet         = UNet2DConditionModel.from_pretrained(args.base_model, subfolder="unet").to(device)
    try: unet.enable_xformers_memory_efficient_attention()
    except Exception: pass

    # ControlNet + Severity
    controlnet = ControlNetModel.from_pretrained(os.path.join(args.ckpt_dir, "controlnet")).to(device)
    try: controlnet.enable_xformers_memory_efficient_attention()
    except Exception: pass

    sev = SeverityEmbedder(fourier_bands=16, out_dim=768, n_tokens=4).to(device)
    sev.load_state_dict(torch.load(os.path.join(args.ckpt_dir, "severity_embedder.pt"), map_location=device))
    sev.eval()

    # (Optional) UNet LoRA
    lora_dir = os.path.join(args.ckpt_dir, "unet_lora")
    lora_file = os.path.join(lora_dir, "pytorch_lora_weights.safetensors")
    if os.path.isfile(lora_file):
        unet.load_attn_procs(lora_dir)
        unet.eval()

    # Scheduler
    scheduler = DDIMScheduler.from_pretrained(args.base_model, subfolder="scheduler")

    # ====== Pull exactly 5 samples from the dataset ======
    ds = OADataset(
        root_dir=args.data_root,
        mode=args.mode,
        image_size=args.image_size,
        mask_root_dir=args.mask_root,
        use_auto_edges_if_missing=True,
    )
    # Manually grab 5 items to avoid DataLoader overhead for a tiny set
    picks = min(5, len(ds))
    controls, fnames = [], []
    for i in range(picks):
        item = ds[i]
        controls.append(item["control_values"].unsqueeze(0))  # (1,3,H,W), [0,1]
        fnames.append(item["filename"])
    control = torch.cat(controls, dim=0).to(device)           # (B,3,H,W)
    B, _, H, W = control.shape

    # ====== Build sweep across grades (B rows × G cols) ======
    control_exp = control.repeat_interleave(G, dim=0)                   # (B*G,3,H,W)
    kl_exp = torch.tensor(args.grades, device=device).repeat(B).long()  # (B*G,)

    def txt_emb(n, prompt):
        toks = tokenizer([prompt]*n, padding="max_length",
                         max_length=tokenizer.model_max_length, return_tensors="pt").to(device)
        return text_encoder(toks.input_ids)[0]

    txt_c  = txt_emb(B*G, "knee x-ray")
    sev_t  = sev(kl_exp, drop_prob=0.0)
    enc_c  = torch.cat([txt_c, sev_t], dim=1)

    txt_u  = txt_emb(B*G, "")
    enc_u  = torch.cat([txt_u, torch.zeros_like(sev_t)], dim=1)

    # Latents
    gen = torch.Generator(device=device).manual_seed(args.seed)
    latents = torch.randn((B*G, 4, H//8, W//8), device=device, generator=gen)

    # ====== Sampling ======
    autocast = torch.cuda.amp.autocast if device.startswith("cuda") else torch.cpu.amp.autocast
    amp_kwargs = {"dtype": torch.bfloat16} if device.startswith("cuda") else {}

    scheduler.set_timesteps(args.steps, device=device)
    with autocast(**amp_kwargs):
        for t in scheduler.timesteps:
            model_in = scheduler.scale_model_input(latents, t)

            down_c, mid_c = controlnet(model_in, t, encoder_hidden_states=enc_c,
                                       controlnet_cond=control_exp, return_dict=False)
            down_u, mid_u = controlnet(model_in, t, encoder_hidden_states=enc_u,
                                       controlnet_cond=control_exp, return_dict=False)

            eps_c = unet(model_in, t, encoder_hidden_states=enc_c,
                         down_block_additional_residuals=down_c,
                         mid_block_additional_residual=mid_c).sample
            eps_u = unet(model_in, t, encoder_hidden_states=enc_u,
                         down_block_additional_residuals=down_u,
                         mid_block_additional_residual=mid_u).sample

            eps = eps_u + args.guidance_scale * (eps_c - eps_u)
            latents = scheduler.step(eps, t, latents).prev_sample

    # Decode to [0,1]
    imgs = vae.decode(latents / latent_scale).sample
    imgs = imgs.clamp(-1, 1)
    imgs = (imgs + 1.0) / 2.0  # (B*G,3,H,W)

    # ====== Save grids ======
    # Arrange batch as row-major (we already did: i*G : (i+1)*G are row i)
    grid_path = os.path.join(args.out_dir, args.grid_name)
    vutils.save_image(imgs, grid_path, nrow=G)
    print("Saved generated grid:", grid_path)

    # Matching control grid (repeat each control image G times)
    ctrl_vis = control.clone()
    ctrl_vis = ctrl_vis if ctrl_vis.shape[1] == 3 else ctrl_vis.repeat(1, 3, 1, 1)
    ctrl_grid = ctrl_vis.repeat_interleave(G, dim=0)  # (B*G,3,H,W)
    ctrl_path = os.path.join(args.out_dir, args.ctrl_grid_name)
    vutils.save_image(ctrl_grid, ctrl_path, nrow=G)
    print("Saved control grid:", ctrl_path)


if __name__ == "__main__":
    main()


