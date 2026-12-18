"""Write random point clouds (points on ellipsoids) in the layout of ShapeNetCore.v2.PC15k,
to try the code without the data set:

    python tools/pointcloud/make_synthetic_pointclouds.py --out data/ShapeNetCore.v2.PC15k

creates <out>/<synset id>/{train,val,test}/<name>.npy, each an array of shape (15000, 3).
"""
import argparse
import os

import numpy as np

SYNSETS = {"chair": "03001627", "airplane": "02691156"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--shapes", type=int, default=32, help="shapes per category and split")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    for synset in SYNSETS.values():
        for split in ("train", "val", "test"):
            folder = os.path.join(args.out, synset, split)
            os.makedirs(folder, exist_ok=True)
            for i in range(args.shapes):
                p = rng.normal(size=(15000, 3))
                p = p / np.linalg.norm(p, axis=1, keepdims=True) * rng.uniform(0.1, 0.4, 3)
                np.save(os.path.join(folder, f"{split}_{i:04d}.npy"), p.astype(np.float32))
    print(f"wrote point clouds to {args.out}")


if __name__ == "__main__":
    main()
