"""Encode CelebA-HQ 256x256 images into Stable Diffusion VAE latents (posterior mean x 0.18215):

    python tools/encode_celebahq_latents.py --images <dir with the 30000 images> --out celebahq256_sdvae_latents.pt
"""
import argparse
import os

import torch
import torchvision.transforms as T
from diffusers import AutoencoderKL
from PIL import Image
from tqdm import tqdm

LATENT_SCALE = 0.18215


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--vae", default="stabilityai/sd-vae-ft-mse")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vae = AutoencoderKL.from_pretrained(args.vae).to(device)
    transform = T.Compose([
        T.Resize((256, 256)),
        T.ToTensor(),                         # [0,1]
        T.Normalize([0.5]*3, [0.5]*3),        # [-1,1]
    ])
    image_files = sorted(
        os.path.join(args.images, f) for f in os.listdir(args.images)
        if f.lower().endswith(("png", "jpg", "jpeg"))
    )
    print(f"Found {len(image_files)} images.")

    all_latents = []
    for img_path in tqdm(image_files):
        img = Image.open(img_path).convert("RGB")
        x = transform(img).unsqueeze(0).to(device)  # (1,3,256,256)
        with torch.no_grad():
            z = vae.encode(x).latent_dist.mean      # (1,4,32,32)
            z = z * LATENT_SCALE
        all_latents.append(z.squeeze(0).cpu())

    all_latents = torch.stack(all_latents, dim=0)   # (N,4,32,32)
    torch.save(all_latents, args.out)
    print(f"Saved latents {tuple(all_latents.shape)} to {args.out}")


if __name__ == "__main__":
    main()
