import json
import os
import zipfile

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torchvision import datasets, transforms


class ImageNetLatentZipDataset(Dataset):
    """ImageNet SD-VAE latents stored as `<data_dir>/vae-sd.zip` (one .npy of shape
    (8, 32, 32) = [mean, std] per image plus `dataset.json` with the labels).
    Only the 4 mean channels are used, multiplied by `scale`."""

    def __init__(self, data_dir, scale=0.18215):
        self.features_path = os.path.join(data_dir, "vae-sd.zip")
        self.scale = scale

        with zipfile.ZipFile(self.features_path) as zf:
            self.feature_fnames = sorted(
                f for f in zf.namelist() if f.endswith(".npy")
            )
            with zf.open("dataset.json", "r") as f:
                labels_dict = dict(json.load(f)["labels"])

        self.labels = np.array(
            [labels_dict[f.replace("\\", "/")] for f in self.feature_fnames],
            dtype=np.int64
        )

        self.zf = None

    def __len__(self):
        return len(self.feature_fnames)

    def _init_zip(self):
        if self.zf is None:
            self.zf = zipfile.ZipFile(self.features_path)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.item()

        self._init_zip()
        with self.zf.open(self.feature_fnames[idx], "r") as f:
            latent = np.load(f)

        latent = latent[:4]                      # (8, 32, 32) -> (4, 32, 32): posterior mean
        latent = torch.from_numpy(latent).float()
        latent = latent * self.scale

        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return latent, label

    def __del__(self):
        if self.zf is not None:
            self.zf.close()

    def __repr__(self):
        return f"{self.__class__.__name__}(size={len(self)}, zip={self.features_path})"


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
    if kind == "imagenet_latent_zip":
        dataset = ImageNetLatentZipDataset(cfg["path"], scale=cfg.get("latent_scale", 0.18215))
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
