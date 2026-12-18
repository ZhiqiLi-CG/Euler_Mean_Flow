"""Write a tiny synthetic SDF data set (random ellipsoids) in the layout read by
`emf_sdf.dataset.ShapeNet_Without_H5` -- for smoke tests and throughput measurements only:

    python tools/sdf/make_synthetic_sdf_data.py --out <dir> --shapes 8

creates <dir>/3D_data_info/ShapeNetV2_point/<category>/{train,val,test}.lst and
<dir>/real_dataset/<category>/<model>.npz with the arrays vol_points, vol_sdf, near_points,
near_sdf, surface_points.
"""
import argparse
import os

import numpy as np

CATEGORIES = ["02691156", "03001627", "04379243"]


def ellipsoid(rng):
    radii = rng.uniform(0.3, 0.8, 3)

    def sdf(p):
        # first-order SDF approximation of an axis-aligned ellipsoid
        k0 = np.linalg.norm(p / radii, axis=1)
        k1 = np.linalg.norm(p / radii ** 2, axis=1)
        return (k0 * (k0 - 1.0) / np.maximum(k1, 1e-8)).astype(np.float32)

    def surface(n):
        d = rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return (d * radii).astype(np.float32)

    return sdf, surface


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--shapes", type=int, default=8, help="shapes per category and split")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    for c in CATEGORIES:
        info = os.path.join(args.out, "3D_data_info", "ShapeNetV2_point", c)
        real = os.path.join(args.out, "real_dataset", c)
        os.makedirs(info, exist_ok=True)
        os.makedirs(real, exist_ok=True)
        for split in ("train", "val", "test"):
            names = [f"{split}_{i:04d}" for i in range(args.shapes)]
            with open(os.path.join(info, split + ".lst"), "w") as f:
                f.write("\n".join(names) + "\n")
            for name in names:
                sdf, surface = ellipsoid(rng)
                vol_points = rng.uniform(-1, 1, (60000, 3)).astype(np.float32)
                surface_points = surface(60000)
                near_points = (surface(20000) + rng.normal(0, 0.02, (20000, 3))).astype(np.float32)
                np.savez(os.path.join(real, name + ".npz"), vol_points=vol_points, vol_sdf=sdf(vol_points),
                         near_points=near_points, near_sdf=sdf(near_points), surface_points=surface_points)
    print(f"wrote synthetic SDF data to {args.out}")


if __name__ == "__main__":
    main()
