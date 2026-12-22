"""One-step generation of one point cloud per shape of the validation split and its 1-NNA / COV / MMD under the
Chamfer distance, in the original coordinates:

    python eval_pc.py --cat airplane --ckpt outputs/pointcloud_airplane/ema_200000.pt
"""
import argparse
import os

import torch

from emf.pointcloud.flow import build_model, one_step
from emf.pointcloud.lion import load_vae
from emf.pointcloud.pointflow import ShapeNet15k, point_cloud_metrics

DATA = os.environ.get('EMF_DATA', 'data')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cat', required=True, choices=['airplane', 'chair'])
    p.add_argument('--ckpt', required=True, help='ema_<step>.pt written by train_pc.py')
    p.add_argument('--seed', type=int, default=1234)
    a = p.parse_args()
    dev = torch.device('cuda')

    vae, cfg = load_vae(os.path.join(DATA, 'lion_ckpt', 'unconditional', a.cat))
    vae.to(dev)
    model = build_model(vae, cfg)
    model.load_state_dict(torch.load(a.ckpt, map_location='cpu')['ema'])
    model.to(dev).eval()

    root = os.path.join(DATA, 'ShapeNetCore.v2.PC15k')
    train = ShapeNet15k(root, a.cat, 'train')
    val = ShapeNet15k(root, a.cat, 'val', mean=train.mean, std=train.std)
    refs = val.reference()
    m, s = val.stats()
    torch.manual_seed(a.seed)
    samples = one_step(vae, model, refs.shape[0], dev) * s + m
    nna, cov, mmd = point_cloud_metrics(samples.to(dev), refs.to(dev))
    print(f'{samples.shape[0]} generated / {refs.shape[0]} reference point clouds')
    print(f'1-NNA-CD: {nna:.2f} %   COV-CD: {cov:.2f} %   MMD-CD: {mmd:.6f}')


if __name__ == '__main__':
    main()
