import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms


def build_dataloader(cfg):
    """cfg: the `data` section of an experiment config."""
    kind = cfg["kind"]
    bs = cfg["batch_size"]
    nw = cfg.get("num_workers", 0)
    if kind == "latent_pt":
        # tensor (N, 4, 32, 32) of scaled SD-VAE latents, see tools/encode_celebahq_latents.py
        latents = torch.load(cfg["path"])
        dataset = TensorDataset(latents)
        return DataLoader(dataset, batch_size=bs, shuffle=True, drop_last=True, num_workers=nw)
    if kind == "image_folder":
        # torchvision ImageFolder layout: <path>/<any sub-directory>/*.png, images in [-1, 1]
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(lambda x: 2 * x - 1)
        ])
        dataset = datasets.ImageFolder(root=cfg["path"], transform=transform)
        return DataLoader(dataset, batch_size=bs, num_workers=cfg.get("num_workers", 4), shuffle=True, drop_last=True)
    raise ValueError(f"unknown data kind: {kind}")
