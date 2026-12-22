"""Train EMF (x1-prediction) for SDF generation from 64 surface points on ShapeNet:

    accelerate launch --multi_gpu --num_processes 4 train_sdf.py --config configs/sdf_shapenet_emf_x1.yaml

data.batch_size is the batch per process. Extra `key=value` arguments override config entries.
A run that is started again resumes from its newest checkpoint.
"""
import argparse
import os

import torch
from accelerate.utils import set_seed
from torch.utils.data import DataLoader

from emf.config import load_config
from emf.models import EMA
from emf.runner import build_accelerator, find_resume_checkpoint
from emf.sdf import trainer
from emf.sdf.dataset import build_dataset
from emf.sdf.model import NetworkCondition


def build_model(cfg):
    m = cfg["model"]
    return NetworkCondition(depth=m["depth"], dim=m["dim"], num_categories=m["num_categories"],
                            loss_gamma=m["loss_gamma"], loss_c=float(m["loss_c"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="config overrides key=value")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    accelerator = build_accelerator(cfg)
    run_dir = cfg["output_dir"]
    os.makedirs(run_dir, exist_ok=True)

    path = find_resume_checkpoint(run_dir)
    ckpt = torch.load(path, map_location="cpu", weights_only=False) if path else None
    start_step = ckpt["epoch"] if ckpt else 0
    set_seed(cfg["seed"] + start_step, device_specific=True)

    model = build_model(cfg)
    if ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    o = cfg["optim"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(o["lr"]), betas=tuple(o["betas"]),
                                  weight_decay=o["weight_decay"])
    d = cfg["data"]
    loader = DataLoader(build_dataset("train", d["split_root"], d["sdf_root"]), batch_size=d["batch_size"],
                        shuffle=True, drop_last=True, num_workers=d["num_workers"])
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    ema = EMA(model, decay=cfg["ema_decay"])
    if ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        ema.load_state_dict({k: v for k, v in ckpt["ema_state_dict"].items() if not k.startswith("model.")}, strict=False)
        if accelerator.is_main_process:
            print(f"resuming from {path} at step {start_step}", flush=True)
    del ckpt
    trainer.train(cfg, accelerator, model, ema, optimizer, loader, run_dir, start_step=start_step)


if __name__ == "__main__":
    main()
