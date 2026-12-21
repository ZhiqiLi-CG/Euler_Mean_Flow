"""FID between a directory of generated images and a directory of real images (clean-fid):

    python eval_fid.py --real <celebahq256 image dir> --fake <generated dir>
"""
import argparse

from cleanfid import fid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", required=True)
    parser.add_argument("--fake", required=True)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    score = fid.compute_fid(args.real, args.fake, num_workers=args.num_workers,
                            batch_size=args.batch_size, mode="clean")
    print(f"FID: {score}")


if __name__ == "__main__":
    main()
