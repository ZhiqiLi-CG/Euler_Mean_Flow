"""One-step generation of images from a checkpoint (image experiments):

    python sample.py --config configs/<experiment>.yaml --ckpt <run>/epoch_400000.pt --out <dir> --num 50000
"""
import argparse

from emf.config import load_config
from emf.runner import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--num", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-ema", action="store_true", help="sample with the raw instead of the EMA weights")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    generate(cfg, args.ckpt, args.out, num_images=args.num, batch_size=args.batch_size,
             use_ema=not args.no_ema, seed=args.seed)


if __name__ == "__main__":
    main()
