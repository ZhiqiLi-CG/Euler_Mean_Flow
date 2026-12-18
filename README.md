# Euler Mean Flows

Code for **Trajectory Consistency for One-Step Generation on Euler Mean Flows**
Zhiqi Li, Yuchen Sun, Duowen Chen, Jinjin He, Bo Zhu
Paper: https://arxiv.org/abs/2602.02571

Euler Mean Flows (EMF) train a one-step / few-step flow-map model `u(x_t, t, r)` without
Jacobian-vector products. The trajectory-consistency constraint is replaced by a linear surrogate
built from one local Euler step of the model itself:

```
x_{t+dt} = x_t + dt * u(x_t, t, t)                                   (stop-gradient)
u_tgt    = (r - t - dt)_+ * (u(x_{t+dt}, t+dt, r) - u(x_t, t, r)) / dt + (x_1 - x_0)
loss     = adaptive_l2(u(x_t, t, r) - stopgrad(u_tgt))               (Eq. 11, u-prediction)
```

with `x_t = t * x_1 + (1 - t) * x_0`, `x_0 ~ N(0, I)`, and an `x_1`-prediction variant (Eq. 18).
One-step sampling is `x_1 = x_0 + u(x_0, 0, 1)` (u-prediction) or `x_1 = f(x_0, 0, 1)`
(x1-prediction).

## Contents

| path | content |
|---|---|
| `train.py`, `sample.py`, `eval_fid.py` | entry points; an experiment is selected with `--config configs/<name>.yaml` |
| `configs/` | one file per experiment of the paper |
| `emf/models/dit_u.py` | DiT with the EMF u-prediction loss (Eq. 11) |
| `emf/models/dit_u_aux.py` | EMF with an auxiliary `u_{t->t}` branch (Fig. 3) |
| `emf/models/dit_u_meanflow.py` | MeanFlow baseline (JVP loss) on the same DiT |
| `emf/models/dit_u_cond.py` | class-conditional EMF with classifier-free guidance inside the target |
| `emf/models/jit_x1.py` | pixel-space JiT with the EMF x1-prediction loss (Eq. 18) |
| `emf/trainers/` | time sampling, interpolation path, training loop, one-step and RK4 samplers |
| `emf_sdf/`, `tools/sdf/` | SDF generation from surface points (x1-prediction EMF on the Functional Diffusion network) and its metrics |
| `tools/` | latent encoding, synthetic data for smoke tests, speed / memory benchmark |
| `tests/test_equivalence.py` | numerical check of this repository against the original research code |

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision          # pick the build matching your CUDA version
pip install -r requirements.txt
```

Tested with Python 3.10 and PyTorch 2.x (CUDA 12.8 build) on a single GPU. Multi-GPU training
works through `accelerate launch train.py ...`; `data.batch_size` is the batch size *per process*.

Paths are set with three environment variables (or by editing the config / passing overrides):

```bash
export EMF_DATA=/path/to/data          # default ./data
export EMF_OUTPUT=/path/to/outputs     # default ./outputs
export EMF_VAE=stabilityai/sd-vae-ft-mse   # or a local snapshot of it
```

Every config value can be overridden on the command line as `key.subkey=value`, e.g.
`python train.py --config configs/celebahq_latent_emf.yaml data.batch_size=32 seed=1`.
Training writes `training_log.txt`, preview images, `latest.pt` (rolling) and `epoch_<step>.pt`
into the run directory and resumes from the newest checkpoint when it is started again
(`--resume none` to start over).

## Data

**CelebA-HQ 256.** Put the 30,000 images (256x256) in one folder, then encode them once for the
latent experiments:

```bash
python tools/encode_celebahq_latents.py --images $EMF_DATA/celebahq256/all \
    --out $EMF_DATA/celebahq256_sdvae_latents.pt
```

The pixel-space experiment reads the images directly from `$EMF_DATA/celebahq256` (an
`ImageFolder` root, i.e. the images live in a sub-folder such as `all/`). The same image folder
is the FID reference.

**ImageNet 256 latents.** `configs/imagenet_latent_emf.yaml` reads
`$EMF_DATA/imagenet256_latents/vae-sd.zip`: one `.npy` latent per image plus `dataset.json` with
the labels, in the format written by the pre-processing scripts of
[REPA](https://github.com/sihyun-yu/REPA) / [EDM2](https://github.com/NVlabs/edm2) (SD-VAE,
`mean` and `std` stacked on the channel axis; the first 4 channels are used and scaled by
0.18215). `tools/make_synthetic_imagenet_latents.py` writes a random file in the same format for
smoke tests.

**ShapeNet SDF.** `configs/sdf_shapenet_emf_x1.yaml` uses the ShapeNet-CoreV2 SDF samples of
[Functional Diffusion](https://github.com/1zb/functional-diffusion) /
[3DShape2VecSet](https://github.com/1zb/3DShape2VecSet):
`3D_data_info/ShapeNetV2_point/<category>/{train,val,test}.lst` and
`real_dataset/<category>/<model>.npz` with the arrays `vol_points, vol_sdf, near_points, near_sdf,
surface_points`. `tools/sdf/make_synthetic_sdf_data.py` writes random ellipsoids in the same
layout for smoke tests.

## Experiments

| experiment (config name) | paper | train | evaluate |
|---|---|---|---|
| `celebahq_latent_emf` | Tables 5, 6, 11, Fig. 4 — EMF, latent DiT-B/2, CelebA-HQ 256 | `python train.py --config configs/celebahq_latent_emf.yaml` | `sample.py` + `eval_fid.py`, see below |
| `celebahq_latent_emf_aux` | Tables 5, 11 — EMF with auxiliary branch | `python train.py --config configs/celebahq_latent_emf_aux.yaml` | same |
| `celebahq_latent_meanflow` | Tables 5, 6 — MeanFlow baseline (JVP) | `python train.py --config configs/celebahq_latent_meanflow.yaml` | same |
| `imagenet_latent_emf` | Tables 3, 5, 6 — class-conditional EMF, latent DiT-B/2, ImageNet 256 | `accelerate launch train.py --config configs/imagenet_latent_emf.yaml` | same (`sample.py` draws the labels uniformly) |
| `celebahq_pixel_jit_emf_x1` | Tables 4, 7 — EMF x1-prediction, pixel JiT-B/16, CelebA-HQ 256 | `python train.py --config configs/celebahq_pixel_jit_emf_x1.yaml` | same |
| `sdf_shapenet_emf_x1` | Table 9, Fig. 13, 14 — SDF from 64 surface points | `python train.py --config configs/sdf_shapenet_emf_x1.yaml` | `tools/sdf/*`, see below |

One-step FID-50k (clean-fid, EMA weights) of an image experiment:

```bash
python sample.py --config configs/celebahq_latent_emf.yaml \
    --ckpt $EMF_OUTPUT/celebahq_latent_emf/epoch_400000.pt --out gen/celebahq_latent_emf --num 50000
python eval_fid.py --real $EMF_DATA/celebahq256/all --fake gen/celebahq_latent_emf
```

SDF metrics (boundary loss, Chamfer distance, F-score at 0.02):

```bash
python tools/sdf/eval_boundary.py --config configs/sdf_shapenet_emf_x1.yaml --ckpt <epoch_N.pt>
python tools/sdf/sample_grids.py  --config configs/sdf_shapenet_emf_x1.yaml --ckpt <epoch_N.pt> --out gen/sdf
python tools/sdf/chamfer_fscore.py --root gen/sdf
```

Training speed and memory (Table 5): `python tools/benchmark.py --config configs/<name>.yaml`.

## Notes on the settings

The configs carry the values of the research code that produced the paper. Where the code and the
text of the paper differ, the config follows the code unless stated:

- **Auxiliary branch.** `celebahq_latent_emf_aux.yaml` uses the weights of the paper
  (`alpha1 = alpha2 = 1`, 4 auxiliary blocks). The research code also contains runs with
  (0.5, 0.5), (0.7, 0.3) and 3 auxiliary blocks; set `model.alpha1`, `model.alpha2`,
  `model.aux_depth` to select them.
- **ImageNet guidance.** The training target uses `cfg_w = 1.0`, `cfg_k = 0.5`, i.e. an effective
  guidance scale `w / (1 - k) = 2.0`, a label-drop probability of 0.1, the loss
  `sum(||D||^2 / (||D||^2 + 0.01))` and a batch of 128 per process (two processes give the
  batch size 256 of Table 3).
- **Pixel-space JiT.** The loss is the x1-prediction / x1-loss form of Eq. 18 without an
  additional time weighting; time is sampled on the grid `{0, ..., 999} / 1000`.
- **Seeds.** The research code seeded each run from the wall clock; the configs fix `seed: 0`
  (`seed=null` restores the old behaviour).

## Reproduction status

`tests/test_equivalence.py` runs the original research code and this repository side by side
(same seed, same initial weights, same batches, real training loop with fp16 autocast, AdamW,
gradient clipping and EMA) and compares the loss of three training steps, the weights and EMA
weights after them, and the one-step and multi-step samplers for fixed weights and noise.
All six experiments agree bit for bit (maximum absolute difference 0).

| experiment | paper | this repository | status |
|---|---|---|---|
| `celebahq_latent_emf` | FID 10.8 (1 step) | – | numerics identical to the research code; full run in progress |
| `celebahq_latent_emf_aux` | FID 11.7 | – | numerics identical; trained for a few hundred steps only |
| `celebahq_latent_meanflow` | FID 12.4 | – | numerics identical; trained for a few hundred steps only |
| `celebahq_pixel_jit_emf_x1` | FID 30.6 (1 step) | – | numerics identical; full run in progress |
| `imagenet_latent_emf` | FID 7.2 (1 step) | – | numerics identical; run on random latents only (pipeline check), not trained on ImageNet |
| `sdf_shapenet_emf_x1` | CD 0.046, F 0.674, boundary 0.011 | – | numerics identical; run on synthetic shapes only (pipeline check) |

Not part of this repository: the point-cloud experiment (Table 10), functional image generation
(Table 8), the 2D MNIST SDF example, the `u_{t->t+dt}` ablation row of Table 11, the u-prediction
and u-loss JiT variants of Table 7, the optimisation analysis of Sec. 6.1 and multi-step
(2 / 4 / 128-step) mean-flow sampling scripts.

## Acknowledgements

The networks build on [DiT](https://github.com/facebookresearch/DiT),
[JiT](https://github.com/LTH14/JiT), [SiT](https://github.com/willisma/SiT),
[Lightning-DiT](https://github.com/hustvl/LightningDiT),
[Functional Diffusion](https://github.com/1zb/functional-diffusion) and
[3DShape2VecSet](https://github.com/1zb/3DShape2VecSet); the baseline follows
[MeanFlow](https://arxiv.org/abs/2505.13447). The files adapted from these projects keep their
headers and remain under their original licences.

## Citation

```bibtex
@article{li2026euler,
  title   = {Trajectory Consistency for One-Step Generation on Euler Mean Flows},
  author  = {Li, Zhiqi and Sun, Yuchen and Chen, Duowen and He, Jinjin and Zhu, Bo},
  journal = {arXiv preprint arXiv:2602.02571},
  year    = {2026}
}
```
