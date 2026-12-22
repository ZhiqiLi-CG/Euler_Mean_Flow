"""Euler Mean Flow in the latent space of the LION VAE: one network on the global latent, one on the latent points
(conditioned on the global latent), both u-predicting."""
import numpy as np
import torch
import torch.nn as nn

from ..utils.loss import adaptive_l2_loss
from .dit import PointDiT
from .lion import GlobalNet


def build_model(vae, cfg):
    """nn.ModuleList([network on the global latent, network on the latent points])."""
    return nn.ModuleList([
        GlobalNet(cfg),
        PointDiT(vae.num_points, vae.latent_dim + vae.input_dim, cfg.latent_pts.style_dim),
    ])


def sample_t_r(b, device, flow_ratio=0.5):
    """t <= r uniform on [0, 1]; for a fraction flow_ratio of the batch r = t."""
    s = np.random.rand(b, 2).astype(np.float32)
    t, r = np.minimum(s[:, 0], s[:, 1]), np.maximum(s[:, 0], s[:, 1])
    idx = np.random.permutation(b)[:int(flow_ratio * b)]
    h = len(idx) // 2
    r[idx[:h]] = t[idx[:h]]
    t[idx[h:]] = r[idx[h:]]
    return torch.tensor(t, device=device), torch.tensor(r, device=device)


def emf_loss(f, x, t, r, z, noise, dt):
    """EMF loss of u = f(x_t, t, r) on x_t = t z + (1 - t) noise; returns (loss, mean squared residual)."""
    sh = [-1] + [1] * (x.dim() - 1)
    _t, _r = t.view(sh), r.view(sh)
    with torch.no_grad():
        new_x = f(x, t, t) * dt + x
        u1 = f(new_x, t + dt, r)
    u2 = f(x, t, r)
    u_tgt = torch.clamp(_r - _t - dt, min=0.0) * (u1 - u2) / dt + (z - noise)
    err = u2 - u_tgt.detach()
    return adaptive_l2_loss(err), (err.detach() ** 2).mean()


@torch.no_grad()
def one_step(vae, model, n, device, batch_size=50):
    """n point clouds (normalised coordinates), each from one step of both networks and the LION decoder."""
    out = []
    for i in range(0, n, batch_size):
        b = min(batch_size, n - i)
        zero, one = torch.zeros(b, device=device), torch.ones(b, device=device)
        n0 = torch.randn(b, vae.args.latent_pts.style_dim, device=device)
        zg = model[0](n0, zero, one) + n0
        n1 = torch.randn(b, vae.num_points * (vae.latent_dim + vae.input_dim), device=device)
        zl = model[1](n1, zero, one, vae.global2style(zg)) + n1
        out.append(vae.sample(num_samples=b, decomposed_eps=[zg, zl]).cpu())
    return torch.cat(out)
