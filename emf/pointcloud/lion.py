"""The pretrained LION VAE and LION's global prior network, imported from a clone of LION
(https://github.com/nv-tlabs/LION, NVIDIA Source Code License) in ./LION.

Only the VAE and the network classes are used. LION's logging and training-loss helpers are replaced by
stand-ins, so that their dependencies need not be installed.
"""
import copy
import importlib
import os
import sys
import types
import warnings

import torch
import torch.nn as nn

LION_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'LION')


def _module(name, path=None, **attrs):
    m = types.ModuleType(name)
    if path is not None:
        m.__path__ = [path]
    m.__dict__.update(attrs)
    sys.modules[name] = m


def _import_model(name):
    module, cls = name.rsplit('.', 1)
    return getattr(importlib.import_module(module), cls)


class _SilentLogger:
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


sys.path.append(LION_ROOT)
_module('loguru', logger=_SilentLogger())
for _pkg in ('models', 'third_party', 'utils'):
    _module(_pkg, os.path.join(LION_ROOT, _pkg))
_module('utils.model_helper', import_model=_import_model, loss_fn=None)
_module('utils.utils')
from default_config import cfg as _default_cfg
from models.score_sde.resnet import PriorSEDrop
from models.vae_adain import Model as LIONVAE


def load_vae(ckpt_dir):
    """Frozen LION VAE from <ckpt_dir>/cfg.yml and <ckpt_dir>/checkpoints/vae_only.pt; returns (vae, cfg)."""
    cfg = _default_cfg.clone()
    cfg.merge_from_file(os.path.join(ckpt_dir, 'cfg.yml'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)  # torch.cuda.amp decorators of LION's point-voxel modules
        vae = LIONVAE(cfg)
    vae.load_state_dict(torch.load(os.path.join(ckpt_dir, 'checkpoints', 'vae_only.pt'), map_location='cpu')['model'])
    return vae.eval().requires_grad_(False), cfg


class GlobalNet(nn.Module):
    """Network on the global latent: LION's global prior (1x1-conv ResNet, no dropout) with a second time embedding for r."""

    def __init__(self, cfg):
        super().__init__()
        sde = cfg.sde.clone()
        sde.dropout = 0.0
        self.net = PriorSEDrop(sde, cfg.latent_pts.style_dim, cfg)
        self.temb_layer_r = copy.deepcopy(self.net.temb_layer)

    def forward(self, x, t, r, style=None):
        n = self.net
        temb = n.temb_layer(n.temb_fun(t)[:, :, None, None]) + self.temb_layer_r(n.temb_fun(r)[:, :, None, None])
        h = n.input_layer(x[:, :, None, None])
        for layer in n.all_modules:
            h = layer(h, temb)
        return n.output_layer(h)[:, :, 0, 0]
