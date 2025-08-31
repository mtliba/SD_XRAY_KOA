import sys
import torch
import diffusers
import transformers
import accelerate

from diffusers import UNet2DConditionModel, ControlNetModel, AutoencoderKL
from transformers import CLIPTextModel

import diffusers, transformers, peft, accelerate, torch

print("torch:", torch.__version__)
print("diffusers:", diffusers.__version__)
print("transformers:", transformers.__version__)
print("peft:", peft.__version__)
print("accelerate:", accelerate.__version__)

print("===== Environment Check =====")
print(f"Python version       : {sys.version}")
print(f"PyTorch version      : {torch.__version__}")
print(f"CUDA available       : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device count    : {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  Device {i} : {torch.cuda.get_device_name(i)}")
    print(f"Current device       : {torch.cuda.current_device()}")
    print(f"Device capability    : {torch.cuda.get_device_capability(0)}")

print(f"Diffusers version    : {diffusers.__version__}")
print(f"Transformers version : {transformers.__version__}")
print(f"Accelerate version   : {accelerate.__version__}")
print("="*40)

# -------- Test model loading --------
print("\n===== Model Loading Check =====")
try:
    model_name = "runwayml/stable-diffusion-v1-5"

    vae = AutoencoderKL.from_pretrained(model_name, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(model_name, subfolder="unet")
    text_encoder = CLIPTextModel.from_pretrained(model_name, subfolder="text_encoder")
    controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-canny")

    # Move to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vae.to(device)
    unet.to(device)
    text_encoder.to(device)
    controlnet.to(device)

    print("VAE device          :", next(vae.parameters()).device)
    print("UNet device         :", next(unet.parameters()).device)
    print("Text Encoder device :", next(text_encoder.parameters()).device)
    print("ControlNet device   :", next(controlnet.parameters()).device)

    # Check for LoRA support
    print("\n===== LoRA Support Check =====")
    print("Has set_attn_processor :", hasattr(unet, "set_attn_processor"))
    print("Has save_attn_procs    :", hasattr(unet, "save_attn_procs"))
    print("Has load_attn_procs    :", hasattr(unet, "load_attn_procs"))

    try:
        from diffusers.models.attention_processor import LoRAAttnProcessor
        print("LoRAAttnProcessor available ✅")
    except ImportError:
        print("LoRAAttnProcessor not available ❌")

except Exception as e:
    print("❌ Model loading failed:", e)

print("\n===== Check Complete =====")
