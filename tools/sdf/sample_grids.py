"""Generate the SDF of every validation shape on a (res+1)^3 grid from 64 surface points:

    python tools/sdf/sample_grids.py --config configs/sdf_shapenet_emf_x1.yaml --ckpt <epoch_N.pt> --out <dir> [--steps 1]

Writes <out>/cat_XXXX/{sdf,cond_points,origin_cond_points}_NNNN.npy.
"""
import argparse
import os
import sys

import torch
from accelerate.utils import set_seed
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from emf.config import load_config
from emf_sdf.runner import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--res", type=int, default=128)
    parser.add_argument("--ema", action="store_true", help="sample with the EMA weights")
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    cfg["seed"] = 42
    torch.manual_seed(42)
    parts = build(cfg, checkpoint=args.ckpt, splits=("val",))
    set_seed(42, device_specific=True)
    accelerator, trainer = parts["accelerator"], parts["trainer"]
    if args.ema:
        parts["ema"].train(False)
    base_ind = 0
    if accelerator.is_main_process:
        for i, batch in enumerate(tqdm(parts["loaders"]["val"], desc="Sampling")):
            if args.max_batches and i >= args.max_batches:
                break
            category = batch[5]
            sample_res = args.res
            sample_B = category.shape[0]
            x = torch.linspace(-1, 1, sample_res+1)
            y = torch.linspace(-1, 1, sample_res+1)
            z = torch.linspace(-1, 1, sample_res+1)
            X, Y, Z = torch.meshgrid(x, y, z, indexing="ij")
            grid = torch.stack([X, Y, Z], dim=-1)
            coords = grid.reshape(-1, 3)
            grid_query_point = coords.unsqueeze(0).expand(sample_B, -1, -1).to(accelerator.device)
            base_ind = trainer.sample_result(
                batch, accelerator.unwrap_model(parts["model"]),
                [i for i in range(55)], args.out,
                grid_query_point, sample_res+1, base_ind, n_steps=args.steps
            )
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
