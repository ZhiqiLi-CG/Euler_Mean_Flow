"""One-step SDF generation for every shape of the test split from 64 of its surface points, with the EMA
weights, and its Chamfer distance, F-score and boundary loss:

    python eval_sdf.py --config configs/sdf_shapenet_emf_x1.yaml --ckpt outputs/sdf_shapenet_emf_x1/epoch_450000.pt

The SDF is evaluated on a 129^3 grid over [-1, 1]^3 and meshed with marching cubes at level 0; 50,000 points sampled
on the mesh are compared with 50,000 points of the shape's surface (Chamfer distance: sum of the two mean
nearest-neighbour distances; F-score at threshold 0.02). The boundary loss is the root mean square of the generated
SDF at 1/30 of the surface points. Chamfer distance and F-score are averaged over the shapes with a zero level set.
"""
import argparse

import numpy as np
import torch
import trimesh
from skimage import measure
from torch.utils.data import DataLoader
from tqdm import tqdm

from emf.config import load_config
from emf.sdf.dataset import build_dataset
from emf.sdf.trainer import NUM_COND, decode_chunked, one_step
from train_sdf import build_model

RES = 128            # the grid has RES + 1 samples per axis
NUM_POINTS = 50000   # points sampled on the generated surface
THRESHOLD = 0.02     # F-score distance threshold
SEED = 42


def surface_points(sdf):
    """Points on the zero level set of an SDF grid over [-1, 1]^3 (None if there is none)."""
    try:
        verts, faces, normals, _ = measure.marching_cubes(sdf, level=0.0)
    except (ValueError, RuntimeError):
        return None
    mesh = trimesh.Trimesh(vertices=(verts - RES / 2) / (RES / 2), faces=faces, vertex_normals=normals)
    return np.asarray(mesh.sample(NUM_POINTS), dtype=np.float32)


def chamfer_fscore(ref, gen):
    d = torch.cdist(ref[None], gen[None])[0]
    d_ref, d_gen = d.min(dim=1).values, d.min(dim=0).values
    precision, recall = (d_ref < THRESHOLD).float().mean(), (d_gen < THRESHOLD).float().mean()
    fscore = 2 * recall * precision / (recall + precision) if recall + precision > 0 else torch.zeros(())
    return (d_ref.mean() + d_gen.mean()).item(), fscore.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True, help="epoch_<step>.pt written by train_sdf.py")
    args = parser.parse_args()
    cfg = load_config(args.config)
    dev = torch.device("cuda")
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = build_model(cfg)
    ema = torch.load(args.ckpt, map_location="cpu", weights_only=False)["ema_state_dict"]
    with torch.no_grad():
        for i, p in enumerate(model.parameters()):
            p.copy_(ema[f"shadow_params.{i}"])
    model.to(dev).eval()

    d = cfg["data"]
    loader = DataLoader(build_dataset("test", d["split_root"], d["sdf_root"]), batch_size=2, shuffle=False, num_workers=4)
    axis = torch.linspace(-1, 1, RES + 1)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(1, -1, 3).to(dev)
    chamfer, fscore, sq_sum, sq_n, empty = [], [], 0.0, 0, 0
    for batch in tqdm(loader, desc="Evaluating"):
        surface, categories = batch[4].to(dev), batch[5].to(dev)
        B, N = surface.shape[:2]
        point_cond = torch.gather(surface, 1, torch.randint(0, N, (B, NUM_COND, 1), device=dev).expand(-1, -1, 3))
        x, t_emb, r_emb = one_step(model, categories, point_cond)
        boundary = torch.gather(surface, 1, torch.randint(0, N, (B, N // 30, 1), device=dev).expand(-1, -1, 3))
        with torch.no_grad():
            b = model.decode(boundary, x, t_emb, r_emb).squeeze(-1)
        sq_sum, sq_n = sq_sum + (b ** 2).sum().item(), sq_n + b.numel()
        sdf = decode_chunked(model, grid.expand(B, -1, -1), x, t_emb, r_emb).reshape(B, RES + 1, RES + 1, RES + 1)
        for j in range(B):
            pts = surface_points(sdf[j].cpu().numpy())
            if pts is None:
                empty += 1
                continue
            c, f = chamfer_fscore(surface[j], torch.from_numpy(pts).to(dev))
            chamfer.append(c)
            fscore.append(f)
    print(f"{len(chamfer) + empty} shapes, {empty} without a zero level set")
    print(f"Chamfer distance: {np.mean(chamfer):.4f}   F-score: {np.mean(fscore):.4f}   "
          f"Boundary loss: {(sq_sum / sq_n) ** 0.5:.4f}")


if __name__ == "__main__":
    main()
