import torch
import torchvision
import torchvision.transforms.functional as TF


def rescale_minmax(x):
    """Rescale a tensor to 0-1 with its own min / max (latent-space previews)."""
    return (x - x.min()) / (x.max() - x.min())


def rescale_clamp(x):
    """Map [-1, 1] images to [0, 1] (pixel-space experiments)."""
    new_x = (x+1)/2
    return new_x.clamp(0.0, 1.0)


def save_image_row(imgs, filename, padding=2, normalize=False):
    """Save a batch of images `[bs, 3, H, W]` as one grid (10 per row)."""
    grid = torchvision.utils.make_grid(imgs, nrow=10, padding=padding, normalize=normalize)
    img = TF.to_pil_image(grid)
    img.save(filename)


def decode_latents_general(vae, latents, return_type="tensor"):
    """Decode VAE latents to images in [0, 1]; works with a DDP-wrapped VAE."""
    if hasattr(vae, "module") and hasattr(vae.module, "decode"):
        decode_fn = vae.module.decode
    elif hasattr(vae, "decode"):
        decode_fn = vae.decode
    else:
        raise AttributeError("VAE has no decode() method, neither on itself nor on .module")

    latents = latents.to(vae.device)
    with torch.no_grad():
        decoded = decode_fn(latents).sample   # [-1,1]

    decoded = (decoded + 1.0) / 2.0
    decoded = decoded.clamp(0, 1)

    if return_type == "tensor":
        return decoded  # (B,3,H,W)
    raise ValueError("return_type must be 'tensor'")
