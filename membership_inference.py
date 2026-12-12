"""Membership inference against a Stable Diffusion LoRA.

Given a LoRA checkpoint and a folder of images, guess which images were part
of the LoRA's training set.

Idea: a fine-tuned model reconstructs its own training images more faithfully.
Each image is pushed through img2img (SDEdit) at low strength with a fixed
prompt and seed, and compared to the original:

    score = MSE + (1 - SSIM)      (lower = more faithful reconstruction)

Images with score < THRESHOLD are predicted as TRAIN, the rest as NON-TRAIN.

Usage:
    python membership_inference.py --images path/to/images --lora path/to/checkpoint --out results/
"""

import argparse
import glob
import os

import numpy as np
import torch
from diffusers import StableDiffusionImg2ImgPipeline
from diffusers.utils import load_image
from PIL import Image
from skimage.metrics import structural_similarity as ssim

BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def to_512_rgb(img: Image.Image) -> Image.Image:
    return img.convert("RGB").resize((512, 512), Image.BICUBIC)


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def find_lora_weights(lora_dir: str) -> str:
    for name in ("pytorch_lora_weights.safetensors", "pytorch_lora_weights.bin"):
        if os.path.exists(os.path.join(lora_dir, name)):
            return name
    raise FileNotFoundError(f"No LoRA weights found in {lora_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", required=True, help="folder of images to test")
    parser.add_argument("--lora", required=True, help="LoRA checkpoint folder")
    parser.add_argument("--out", default="membership_outputs", help="output folder")
    parser.add_argument("--prompt", default="a photo of TOK person", help="prompt with the LoRA's unique token")
    parser.add_argument("--strength", type=float, default=0.2)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print("Device:", device)

    # Load base Stable Diffusion + LoRA (a single pipeline)
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(BASE_MODEL, torch_dtype=dtype, safety_checker=None).to(device)
    pipe.load_lora_weights(args.lora, weight_name=find_lora_weights(args.lora))

    paths = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        paths += glob.glob(os.path.join(args.images, ext))
    paths = sorted(p for p in paths if not os.path.basename(p).startswith("."))

    rows = []
    for p in paths:
        name = os.path.basename(p)
        inp = to_512_rgb(load_image(p))
        inp_np = np.asarray(inp).astype(np.float32) / 255.0

        g = torch.Generator(device=device).manual_seed(args.seed)
        out = pipe(prompt=args.prompt, image=inp, strength=args.strength,
                   num_inference_steps=args.steps, generator=g).images[0]
        out = to_512_rgb(out)
        out_np = np.asarray(out).astype(np.float32) / 255.0

        m = mse(inp_np, out_np)
        s = float(ssim(inp_np, out_np, channel_axis=2, data_range=1.0))
        score = m + (1.0 - s)
        pred = "TRAIN" if score < args.threshold else "NON-TRAIN"
        print(f"{name}: score={score:.4f}  mse={m:.4f}  ssim={s:.4f}  -> {pred}")

        # Side-by-side: original | reconstruction
        comp = Image.new("RGB", (1024, 512))
        comp.paste(inp, (0, 0))
        comp.paste(out, (512, 0))
        comp.save(os.path.join(args.out, f"{os.path.splitext(name)[0]}_recon.png"))
        rows.append((name, score, m, s, pred))

    csv_path = os.path.join(args.out, "membership_scores.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("filename,score,mse,ssim,prediction\n")
        for name, score, m, s, pred in rows:
            f.write(f"{name},{score:.8f},{m:.8f},{s:.6f},{pred}\n")
    print("Saved:", csv_path)


if __name__ == "__main__":
    main()
