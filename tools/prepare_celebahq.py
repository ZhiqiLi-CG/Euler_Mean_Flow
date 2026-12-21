"""Download CelebA-HQ 256x256 (30,000 images) and write it as PNG files:

    python tools/prepare_celebahq.py --out data/celebahq256/all
"""
import argparse
import glob
import io
import os

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from PIL import Image
from tqdm import tqdm

REPO_ID = "korexyz/celeba-hq-256x256"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache", default=None, help="where to keep the downloaded parquet files")
    args = parser.parse_args()

    root = snapshot_download(REPO_ID, repo_type="dataset", allow_patterns=["data/*.parquet"],
                             local_dir=args.cache)
    files = sorted(glob.glob(os.path.join(root, "data", "*.parquet")))
    os.makedirs(args.out, exist_ok=True)
    n = 0
    for path in files:
        table = pq.ParquetFile(path)
        for batch in tqdm(table.iter_batches(batch_size=256, columns=["image"]), desc=os.path.basename(path)):
            for item in batch.column("image").to_pylist():
                img = Image.open(io.BytesIO(item["bytes"])).convert("RGB")
                assert img.size == (256, 256), img.size
                img.save(os.path.join(args.out, f"{n:05d}.png"))
                n += 1
    print(f"wrote {n} images to {args.out}")


if __name__ == "__main__":
    main()
