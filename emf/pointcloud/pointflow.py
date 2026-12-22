# --------------------------------------------------------
# ShapeNet point clouds (ShapeNetCore.v2.PC15k) and the 1-NNA / COV / MMD metrics,
# adapted from PointFlow: https://github.com/stevenygd/PointFlow (MIT License)
# --------------------------------------------------------
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset

SYNSET = {'airplane': '02691156', 'chair': '03001627'}


class ShapeNet15k(Dataset):
    """One category of ShapeNetCore.v2.PC15k: 15,000 points per shape, the first 10,000 for training and the
    rest for testing, normalised with the mean and the standard deviation of all points of the training split."""

    def __init__(self, root, category, split, npoints=2048, random_subsample=False, mean=None, std=None):
        sub = os.path.join(root, SYNSET[category], split)
        clouds = [np.load(os.path.join(sub, f))[np.newaxis] for f in os.listdir(sub) if f.endswith('.npy')]
        order = list(range(len(clouds)))
        random.Random(38383).shuffle(order)
        points = np.concatenate([clouds[i] for i in order])  # (N, 15000, 3)
        if mean is None:
            mean = points.reshape(-1, 3).mean(axis=0).reshape(1, 1, 3)
            std = points.reshape(-1).std(axis=0).reshape(1, 1, 1)
        self.mean, self.std = mean, std
        points = (points - mean) / std
        self.train_points, self.test_points = points[:, :10000], points[:, 10000:]
        self.npoints, self.random_subsample = npoints, random_subsample

    def __len__(self):
        return len(self.train_points)

    def __getitem__(self, idx):
        """Training points of shape `idx`: `npoints` drawn at random (with replacement) or the first `npoints`."""
        pts = self.train_points[idx]
        sel = np.random.choice(pts.shape[0], self.npoints) if self.random_subsample else np.arange(self.npoints)
        return torch.from_numpy(pts[sel]).float()

    def reference(self):
        """The first `npoints` test points of every shape, in the original coordinates: (N, npoints, 3)."""
        m, s = self.stats()
        return torch.from_numpy(self.test_points[:, :self.npoints]).float() * s + m

    def stats(self):
        return torch.from_numpy(self.mean.reshape(1, 3)).float(), torch.from_numpy(self.std.reshape(1, 1)).float()


def chamfer_distance(a, b):
    """a: (B, N, 3), b: (B, M, 3) -> (B,) sum of the two mean squared nearest-neighbour distances."""
    d = torch.cdist(a, b) ** 2
    return d.min(2).values.mean(1) + d.min(1).values.mean(1)


def pairwise_chamfer(x, y, batch_size=50):
    """(N_x, N_y) matrix of Chamfer distances."""
    rows = []
    for i in range(x.shape[0]):
        row = [chamfer_distance(x[i:i + 1].expand(y[j:j + batch_size].shape[0], -1, -1), y[j:j + batch_size])
               for j in range(0, y.shape[0], batch_size)]
        rows.append(torch.cat(row).unsqueeze(0))
    return torch.cat(rows, dim=0)


def knn(Mxx, Mxy, Myy, k):
    n0, n1 = Mxx.size(0), Myy.size(0)
    label = torch.cat((torch.ones(n0), torch.zeros(n1))).to(Mxx)
    M = torch.cat((torch.cat((Mxx, Mxy), 1), torch.cat((Mxy.transpose(0, 1), Myy), 1)), 0)
    _, idx = (M + torch.diag(float('inf') * torch.ones(n0 + n1).to(Mxx))).topk(k, 0, False)
    count = torch.zeros(n0 + n1).to(Mxx)
    for i in range(k):
        count = count + label.index_select(0, idx[i])
    pred = torch.ge(count, (float(k) / 2) * torch.ones(n0 + n1).to(Mxx)).float()
    return torch.eq(label, pred).float().mean()


def lgan_mmd_cov(all_dist):
    """all_dist: (N_sample, N_ref) -> MMD, COV."""
    min_val_fromsmp, min_idx = torch.min(all_dist, dim=1)
    min_val, _ = torch.min(all_dist, dim=0)
    return min_val.mean().item(), float(min_idx.unique().view(-1).size(0)) / float(all_dist.size(1))


@torch.no_grad()
def point_cloud_metrics(samples, refs):
    """1-NNA (%), COV (%) and MMD under the Chamfer distance between generated and reference clouds."""
    M_rs = pairwise_chamfer(refs, samples)
    M_rr = pairwise_chamfer(refs, refs)
    M_ss = pairwise_chamfer(samples, samples)
    mmd, cov = lgan_mmd_cov(M_rs.t())
    nna = knn(M_rr, M_rs, M_ss, 1).item()
    return 100 * nna, 100 * cov, mmd
