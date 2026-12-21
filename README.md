# Euler Mean Flows

Official code for **Trajectory Consistency for One-Step Generation on Euler Mean Flows**
([arXiv:2602.02571](https://arxiv.org/abs/2602.02571))
by Zhiqi Li, Yuchen Sun, Duowen Chen, Jinjin He and Bo Zhu.

Euler Mean Flows (EMF) train a one-step / few-step flow-map model `u(x_t, t, r)` without
Jacobian-vector products: the trajectory-consistency constraint is replaced by a linear surrogate
built from one local Euler step of the model,

```
x_{t+dt} = x_t + dt * u(x_t, t, t)
u_tgt    = (r - t - dt)_+ * (u(x_{t+dt}, t+dt, r) - u(x_t, t, r)) / dt + (x_1 - x_0)
loss     = adaptive_l2(u(x_t, t, r) - stopgrad(u_tgt))
```

with `x_t = t * x_1 + (1 - t) * x_0`, `x_0 ~ N(0, I)`. The repository contains EMF, its
auxiliary-branch variant and the MeanFlow (JVP) baseline for unconditional latent image generation on
CelebA-HQ 256, and the x1-prediction form of EMF for pixel-space generation with a JiT backbone.

## Install

```bash
git clone https://github.com/ZhiqiLi-CG/Euler_Mean_Flow.git
cd Euler_Mean_Flow
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.10, PyTorch 2.11.0 (CUDA 12.8) and the package versions pinned in
`requirements.txt`, on one GPU.

All commands below are run from the repository root. Data is read from `./data` and runs are
written to `./outputs`; set `EMF_DATA` / `EMF_OUTPUT` (and `EMF_VAE` for a local copy of the VAE)
to use other locations. Any config value can be overridden on the command line, e.g.
`python train.py --config configs/celebahq_latent_emf.yaml data.batch_size=32 seed=1`.
A run that is started again resumes from its newest checkpoint.

## Data

**CelebA-HQ 256** (training data and FID reference). Download the 30,000 images and
encode them with the Stable Diffusion VAE (`stabilityai/sd-vae-ft-mse`):

```bash
python tools/prepare_celebahq.py --out data/celebahq256/all
python tools/encode_celebahq_latents.py --images data/celebahq256/all --out data/celebahq256_sdvae_latents.pt
```

## Experiments

| experiment | paper | config |
|---|---|---|
| EMF, latent DiT-B/2, CelebA-HQ 256 | Tables 5, 6, 11; Fig. 4 | `configs/celebahq_latent_emf.yaml` |
| EMF with auxiliary branch (aux-EMF), latent DiT-B/2, CelebA-HQ 256 | Tables 5, 11; Fig. 3 | `configs/celebahq_latent_emf_aux.yaml` |
| MeanFlow baseline, latent DiT-B/2, CelebA-HQ 256 | Tables 5, 6, 11; Fig. 4 | `configs/celebahq_latent_meanflow.yaml` |
| EMF, x1-prediction, pixel JiT-B/16, CelebA-HQ 256 | Table 7; Fig. 7, 8 | `configs/celebahq_pixel_jit_emf_x1.yaml` |

Each experiment is trained, sampled (one step, EMA weights, 50,000 images) and evaluated
(FID with [clean-fid](https://github.com/GaParmar/clean-fid)) with three commands.

**EMF, latent CelebA-HQ**

```bash
python train.py --config configs/celebahq_latent_emf.yaml
python sample.py --config configs/celebahq_latent_emf.yaml --ckpt outputs/celebahq_latent_emf/epoch_400000.pt --out samples/celebahq_latent_emf
python eval_fid.py --real data/celebahq256/all --fake samples/celebahq_latent_emf
```

**EMF with auxiliary branch, latent CelebA-HQ**

```bash
python train.py --config configs/celebahq_latent_emf_aux.yaml
python sample.py --config configs/celebahq_latent_emf_aux.yaml --ckpt outputs/celebahq_latent_emf_aux/epoch_400000.pt --out samples/celebahq_latent_emf_aux
python eval_fid.py --real data/celebahq256/all --fake samples/celebahq_latent_emf_aux
```

**MeanFlow baseline, latent CelebA-HQ**

```bash
python train.py --config configs/celebahq_latent_meanflow.yaml
python sample.py --config configs/celebahq_latent_meanflow.yaml --ckpt outputs/celebahq_latent_meanflow/epoch_400000.pt --out samples/celebahq_latent_meanflow
python eval_fid.py --real data/celebahq256/all --fake samples/celebahq_latent_meanflow
```

**EMF, x1-prediction, pixel CelebA-HQ**

The network predicts `x_1` and is trained directly on the images in `data/celebahq256/all`. The loss is
the adaptive L2 norm of the x1 residual; `model.kwargs.loss_space=u` divides the residual by `1 - t`
(velocity space) instead. Training uses half precision: a batch whose loss is not finite is dropped, and
training returns to the newest checkpoint if the weights stop being finite.

```bash
python train.py --config configs/celebahq_pixel_jit_emf_x1.yaml
python sample.py --config configs/celebahq_pixel_jit_emf_x1.yaml --ckpt outputs/celebahq_pixel_jit_emf_x1/epoch_600000.pt --out samples/celebahq_pixel_jit_emf_x1
python eval_fid.py --real data/celebahq256/all --fake samples/celebahq_pixel_jit_emf_x1
```

## Citation

```bibtex
@article{li2026euler,
  title   = {Trajectory Consistency for One-Step Generation on Euler Mean Flows},
  author  = {Li, Zhiqi and Sun, Yuchen and Chen, Duowen and He, Jinjin and Zhu, Bo},
  journal = {arXiv preprint arXiv:2602.02571},
  year    = {2026}
}
```

## Acknowledgements

The code builds on [DiT](https://github.com/facebookresearch/DiT),
[JiT](https://github.com/LTH14/JiT) and [MeanFlow](https://arxiv.org/abs/2505.13447). Files adapted from these projects keep
their headers and licences.
