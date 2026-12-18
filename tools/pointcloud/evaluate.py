"""One-step point-cloud generation and its 1-NNA / COV / MMD under the Chamfer distance:

    python tools/pointcloud/evaluate.py --config configs/pointcloud_shapenet_emf_x1.yaml --ckpt <epoch_N.pt> --out <dir>

One point cloud is generated per shape of the validation split; generated and reference clouds are
mapped back to the original coordinates with the statistics of the training split before the
metrics are computed.  The clouds are saved to <out>/samples.npy and <out>/reference.npy.
The metric functions follow PointFlow (https://github.com/stevenygd/PointFlow, MIT License).
"""
import argparse
import os
import sys

import numpy as np
import torch
from accelerate.utils import set_seed
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from emf.config import load_config
from emf_pc.dataset import ShapeNet15kPointClouds
from emf_pc.runner import build


def chamfer_distance(a, b):
    """a: (B, N, 3), b: (B, M, 3) -> (B,) sum of the two mean squared nearest-neighbour distances."""
    d = torch.cdist(a, b) ** 2
    return d.min(2).values.mean(1) + d.min(1).values.mean(1)


def pairwise_chamfer(sample_pcs, ref_pcs, batch_size):
    all_cd = []
    for i in tqdm(range(sample_pcs.shape[0]), desc="pairwise Chamfer"):
        row = []
        for j in range(0, ref_pcs.shape[0], batch_size):
            ref_batch = ref_pcs[j:j + batch_size]
            sample_batch = sample_pcs[i:i + 1].expand(ref_batch.shape[0], -1, -1)
            row.append(chamfer_distance(sample_batch, ref_batch))
        all_cd.append(torch.cat(row).unsqueeze(0))
    return torch.cat(all_cd, dim=0)  # (N_sample, N_ref)


def knn(Mxx, Mxy, Myy, k, sqrt=False):
    n0 = Mxx.size(0)
    n1 = Myy.size(0)
    label = torch.cat((torch.ones(n0), torch.zeros(n1))).to(Mxx)
    M = torch.cat((torch.cat((Mxx, Mxy), 1), torch.cat((Mxy.transpose(0, 1), Myy), 1)), 0)
    if sqrt:
        M = M.abs().sqrt()
    INFINITY = float('inf')
    val, idx = (M + torch.diag(INFINITY * torch.ones(n0 + n1).to(Mxx))).topk(k, 0, False)

    count = torch.zeros(n0 + n1).to(Mxx)
    for i in range(0, k):
        count = count + label.index_select(0, idx[i])
    pred = torch.ge(count, (float(k) / 2) * torch.ones(n0 + n1).to(Mxx)).float()
    return torch.eq(label, pred).float().mean()


def lgan_mmd_cov(all_dist):
    N_sample, N_ref = all_dist.size(0), all_dist.size(1)
    min_val_fromsmp, min_idx = torch.min(all_dist, dim=1)
    min_val, _ = torch.min(all_dist, dim=0)
    mmd = min_val.mean()
    cov = float(min_idx.unique().view(-1).size(0)) / float(N_ref)
    return mmd.item(), cov


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-ema", action="store_true", help="sample with the raw instead of the EMA weights")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    data_cfg = cfg["data"]
    parts = build(cfg, checkpoint=args.ckpt, with_data=False)
    trainer, accelerator = parts["trainer"], parts["accelerator"]
    device = accelerator.device
    if args.no_ema:
        net = accelerator.unwrap_model(parts["model"])
    else:
        net = accelerator.unwrap_model(parts["ema"].model)
    net.eval()

    common = dict(root_dir=data_cfg["path"], categories=data_cfg["category"].split(','),
                  tr_sample_size=data_cfg["npoints"], te_sample_size=data_cfg["npoints"], scale=1.,
                  normalize_per_shape=data_cfg.get("normalize_per_shape", False),
                  normalize_std_per_axis=data_cfg.get("normalize_std_per_axis", False))
    train_set = ShapeNet15kPointClouds(split='train', **common)
    val_set = ShapeNet15kPointClouds(split='val', all_points_mean=train_set.all_points_mean,
                                     all_points_std=train_set.all_points_std, **common)
    loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, drop_last=False)

    set_seed(args.seed)
    samples, refs = [], []
    for data in tqdm(loader, desc="Sampling"):
        x = data['test_points']                                   # (B, N, 3)
        m, s = data['mean'].float(), data['std'].float()
        x0 = torch.randn(x.shape[0], x.shape[2], x.shape[1], device=device)
        gen = trainer.sample_fm_mean(net, x.shape[0], x0).transpose(1, 2)
        samples.append(gen * s + m)
        refs.append(x * s + m)
    samples, refs = torch.cat(samples), torch.cat(refs)
    os.makedirs(args.out, exist_ok=True)
    np.save(os.path.join(args.out, "samples.npy"), samples.numpy())
    np.save(os.path.join(args.out, "reference.npy"), refs.numpy())

    samples, refs = samples.to(device), refs.to(device)
    M_rs = pairwise_chamfer(refs, samples, args.batch_size)
    M_rr = pairwise_chamfer(refs, refs, args.batch_size)
    M_ss = pairwise_chamfer(samples, samples, args.batch_size)
    mmd, cov = lgan_mmd_cov(M_rs.t())
    nna = knn(M_rr, M_rs, M_ss, 1, sqrt=False).item()
    print(f"{samples.shape[0]} generated / {refs.shape[0]} reference point clouds")
    print(f"1-NNA-CD: {100 * nna:.2f} %   COV-CD: {100 * cov:.2f} %   MMD-CD: {mmd:.6f}")


if __name__ == "__main__":
    main()
