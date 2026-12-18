"""Chamfer distance and F-score of the generated SDFs (output of tools/sdf/sample_grids.py):

    python tools/sdf/chamfer_fscore.py --root <dir>

Each SDF grid is turned into a mesh with marching cubes (level 0), 50k points are sampled on it and
compared with (up to) 50k points of the reference surface.  F-score threshold: 0.02.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import torch
import trimesh
from skimage import measure
from tqdm import tqdm


def convert_grid2mesh(grid_data, level=0.0, spacing=(1.0, 1.0, 1.0)):
    """SDF grid (X, Y, Z) on [-1, 1]^3 -> mesh in the same coordinates."""
    grid_data = np.squeeze(grid_data)
    assert grid_data.ndim == 3, f"marching_cubes needs 3D array, got {grid_data.shape}"
    half = (grid_data.shape[0] - 1) / 2.0
    # the grid is traversed in (Z, Y, X) order and the vertices are mapped back to (x, y, z)
    grid_data = np.ascontiguousarray(grid_data.transpose(2, 1, 0))
    verts, faces, normals, values = measure.marching_cubes(grid_data, level=level, spacing=spacing)
    verts = verts[:, [2, 1, 0]]
    verts = (verts - half) / half
    return trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)


def chamfer_separate(x, y):
    diff_xy = torch.cdist(x.contiguous(), y.contiguous(), p=2)  # (B, N, M)
    dist_x = diff_xy.min(dim=2).values  # (B, N)
    dist_y = diff_xy.min(dim=1).values  # (B, M)
    return dist_x, dist_y


def process_subfolder(folder, sample_size=50_000, device="cuda", threshold=0.02):
    sdf_files, origin_files = {}, {}
    for f in folder.iterdir():
        m = re.match(r"^sdf_(\d{4})\.npy$", f.name)
        if m:
            sdf_files[int(m.group(1))] = f
        m = re.match(r"^origin_cond_points_(\d{4})\.npy$", f.name)
        if m:
            origin_files[int(m.group(1))] = f
    common = sorted(set(sdf_files) & set(origin_files))
    chamfers, fscores = [], []
    for idx in tqdm(common, desc=f"[{folder.name}]", ncols=80):
        try:
            mesh = convert_grid2mesh(np.load(sdf_files[idx]))
            pts_multi = np.asarray(mesh.sample(sample_size), dtype=np.float32)
        except Exception as e:   # no zero level set in the generated field
            print(f"skipped {sdf_files[idx]}: {e}")
            continue
        pts_origin = np.load(origin_files[idx]).astype(np.float32)
        if pts_origin.shape[0] > sample_size:
            choice = np.random.choice(pts_origin.shape[0], size=sample_size, replace=False)
            pts_origin = pts_origin[choice]
        x = torch.from_numpy(pts_origin).unsqueeze(0).to(device)
        y = torch.from_numpy(pts_multi).unsqueeze(0).to(device)
        dist1, dist2 = chamfer_separate(x, y)
        chamfers.append((dist1.mean() + dist2.mean()).item())
        recall = torch.sum(dist2 < threshold).float() / dist2.numel()
        precision = torch.sum(dist1 < threshold).float() / dist1.numel()
        if (recall + precision) > 0:
            fscore = 2 * recall * precision / (recall + precision)
        else:
            fscore = torch.tensor(0.0)
        fscores.append(float(fscore))
    return float(np.sum(chamfers)), float(np.sum(fscores)), len(chamfers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--sample-size", type=int, default=50_000)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    total_c, total_f, total_n = 0.0, 0.0, 0
    cat_c, cat_f, cat_n = 0.0, 0.0, 0
    for folder in sorted(p for p in Path(args.root).iterdir() if p.is_dir()):
        sum_c, sum_f, n = process_subfolder(folder, sample_size=args.sample_size, device=device)
        if n == 0:
            continue
        cat_n += 1
        cat_c += sum_c / n
        cat_f += sum_f / n
        total_c += sum_c
        total_f += sum_f
        total_n += n
        print(f"[{folder.name}] Chamfer {sum_c/n:.6f}  F-score {sum_f/n:.6f}  ({n} shapes)")
    if total_n == 0:
        print("no SDF grid with a zero level set found")
        return
    print(f"Mean over shapes:     Chamfer {total_c/total_n:.6f}  F-score {total_f/total_n:.6f}  ({total_n} shapes)")
    print(f"Mean over categories: Chamfer {cat_c/cat_n:.6f}  F-score {cat_f/cat_n:.6f}  ({cat_n} categories)")


if __name__ == "__main__":
    main()
