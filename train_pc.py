"""Train EMF on ShapeNet point clouds in the latent space of the pretrained LION VAE:

    python train_pc.py --cat airplane --out outputs/pointcloud_airplane

Writes <out>/latest.pt (every 1,000 steps; a run that is started again resumes from it), <out>/ema_<step>.pt
(EMA weights, every --save_int steps and at the end) and <out>/log.txt (step, mean squared residual of the
network on the global latent, of the network on the latent points).
"""
import argparse
import copy
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from emf.pointcloud.flow import build_model, emf_loss, sample_t_r
from emf.pointcloud.lion import load_vae
from emf.pointcloud.pointflow import ShapeNet15k

DATA = os.environ.get('EMF_DATA', 'data')


def save(obj, path):
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cat', required=True, choices=['airplane', 'chair'])
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=200000)
    p.add_argument('--bs', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--lr_steps', type=int, nargs='*', default=[150000],
                   help='steps after which the learning rate is multiplied by --lr_gamma')
    p.add_argument('--lr_gamma', type=float, default=0.2)
    p.add_argument('--ema', type=float, default=0.9999)
    p.add_argument('--save_int', type=int, default=10000)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    dev = torch.device('cuda')
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    vae, cfg = load_vae(os.path.join(DATA, 'lion_ckpt', 'unconditional', a.cat))
    vae.to(dev)
    model = build_model(vae, cfg).to(dev)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    step = 0
    latest = os.path.join(a.out, 'latest.pt')
    if os.path.exists(latest):
        ck = torch.load(latest, map_location='cpu')
        model.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        step = ck['step']
        print(f'resuming at step {step}', flush=True)

    data = ShapeNet15k(os.path.join(DATA, 'ShapeNetCore.v2.PC15k'), a.cat, 'train', random_subsample=True)
    loader = DataLoader(data, batch_size=a.bs, shuffle=True, drop_last=True, num_workers=6, persistent_workers=True)
    dt = 1e-3
    acc, n_acc = [0.0, 0.0], 0
    model.train()
    while step < a.steps:
        for x in loader:
            with torch.no_grad():
                eps, _, _ = vae.encode(x.to(dev))
                zg, zl = vae.decompose_eps(eps)
                style = vae.global2style(zg)
            for g in opt.param_groups:
                g['lr'] = a.lr * a.lr_gamma ** sum(step >= s for s in a.lr_steps)
            losses = []
            for i, (net, z, cond) in enumerate(((model[0], zg, None), (model[1], zl, style))):
                t, r = sample_t_r(z.shape[0], dev)
                sh = [-1] + [1] * (z.dim() - 1)
                noise = torch.randn_like(z)
                xt = t.view(sh) * z + (1 - t.view(sh)) * noise
                loss, mse = emf_loss(lambda q, tt, rr: net(q, tt, rr, cond), xt, t, r, z, noise, dt)
                losses.append(loss)
                acc[i] += mse.item()
            opt.zero_grad(set_to_none=True)
            (losses[0] + losses[1]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - a.ema)
            step += 1
            n_acc += 1
            if step % 500 == 0:
                with open(os.path.join(a.out, 'log.txt'), 'a') as f:
                    f.write(f'{step} {acc[0] / n_acc:.5f} {acc[1] / n_acc:.5f}\n')
                acc, n_acc = [0.0, 0.0], 0
            if step % 1000 == 0 or step == a.steps:
                save({'model': model.state_dict(), 'ema': ema.state_dict(), 'opt': opt.state_dict(), 'step': step}, latest)
            if step % a.save_int == 0 or step == a.steps:
                save({'ema': ema.state_dict(), 'step': step}, os.path.join(a.out, f'ema_{step}.pt'))
            if step >= a.steps:
                break


if __name__ == '__main__':
    main()
