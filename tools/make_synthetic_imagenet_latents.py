"""Write a small `vae-sd.zip` with random latents in the layout read by
`emf.data.ImageNetLatentZipDataset` (for smoke tests and throughput measurements only):

    python tools/make_synthetic_imagenet_latents.py --out <dir> --num 2048
"""
import argparse
import io
import json
import os
import zipfile

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--num", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    labels = []
    with zipfile.ZipFile(os.path.join(args.out, "vae-sd.zip"), "w", zipfile.ZIP_STORED) as zf:
        for i in range(args.num):
            name = f"{i // 1000:05d}/img-mean-std-{i:08d}.npy"
            # (8, 32, 32): posterior mean and std; means roughly on the scale of real SD-VAE latents
            arr = np.concatenate([rng.normal(0, 4.0, (4, 32, 32)), np.full((4, 32, 32), 0.1)]).astype(np.float32)
            buf = io.BytesIO()
            np.save(buf, arr)
            zf.writestr(name, buf.getvalue())
            labels.append([name, int(rng.integers(0, 1000))])
        zf.writestr("dataset.json", json.dumps({"labels": labels}))
    print(f"wrote {args.num} synthetic latents to {args.out}/vae-sd.zip")


if __name__ == "__main__":
    main()
