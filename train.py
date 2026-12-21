"""Train one experiment of the paper:  python train.py --config configs/<experiment>.yaml

Extra `key=value` arguments override config entries, e.g. `train.total_steps=2000`.
"""
import argparse

from emf.config import load_config
from emf.runner import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default="auto",
                        help="'auto' (newest checkpoint in the run directory), 'none', or a checkpoint path")
    parser.add_argument("overrides", nargs="*", help="config overrides key=value")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)

    train(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
