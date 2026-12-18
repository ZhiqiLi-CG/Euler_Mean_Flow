"""Boundary loss of the one-step (or multi-step) SDF model on the validation split:

    python tools/sdf/eval_boundary.py --config configs/sdf_shapenet_emf_x1.yaml --ckpt <epoch_N.pt> [--steps 1]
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
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    cfg["seed"] = 42
    torch.manual_seed(42)
    parts = build(cfg, checkpoint=args.ckpt, splits=("val",))
    set_seed(42, device_specific=True)
    accelerator, trainer = parts["accelerator"], parts["trainer"]
    if not args.no_ema:
        parts["ema"].train(False)
    all_val_sum, all_val_n, all_eikonal = 0.0, 0, 0.0
    if accelerator.is_main_process:
        for i, batch in enumerate(tqdm(parts["loaders"]["val"], desc="Validation")):
            if args.max_batches and i >= args.max_batches:
                break
            val_sum, val_n, eik = trainer.eval(batch, accelerator.unwrap_model(parts["model"]), n_steps=args.steps)
            all_val_sum += val_sum
            all_val_n += val_n
            all_eikonal += eik
        print(f"Total samples: {all_val_n}")
        print(f"Mean Boundary Loss: {all_val_sum/all_val_n:.8f} (rms {(all_val_sum/all_val_n)**0.5:.8f})")
        print(f"Mean Eikonal Loss: {all_eikonal/all_val_n:.8f} (rms {(all_eikonal/all_val_n)**0.5:.8f})")
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
