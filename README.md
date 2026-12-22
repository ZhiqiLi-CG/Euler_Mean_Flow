# Euler Mean Flows

Official code for **Trajectory Consistency for One-Step Generation on Euler Mean Flows**
by Zhiqi Li, Yuchen Sun, Duowen Chen, Jinjin He and Bo Zhu.

[Paper](https://arxiv.org/abs/2602.02571)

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
CelebA-HQ 256, the x1-prediction form of EMF for pixel-space generation with a JiT backbone, EMF for
point-cloud generation on ShapeNet in the latent space of the pretrained LION VAE, and the x1-prediction form
of EMF for SDF generation on ShapeNet from 64 surface points with the Functional Diffusion network.

## Install

```bash
git clone https://github.com/ZhiqiLi-CG/Euler_Mean_Flow.git
cd Euler_Mean_Flow
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.10, PyTorch 2.11.0 (CUDA 12.8) and the package versions pinned in
`requirements.txt`, on one GPU (four for the SDF experiment).

The point-cloud experiment uses the code of [LION](https://github.com/nv-tlabs/LION), cloned into the
repository root. Its point-voxel CUDA operators are compiled on first use, which needs the CUDA toolkit
(`nvcc` on the `PATH`, or `CUDA_HOME` set):

```bash
git clone https://github.com/nv-tlabs/LION.git
git -C LION checkout 7711b3d
```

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

**ShapeNet point clouds.** Download `ShapeNetCore.v2.PC15k.zip` from the
[PointFlow](https://github.com/stevenygd/PointFlow#dataset) data link, unpack it, and download the pretrained
LION VAEs of the two categories:

```bash
unzip ShapeNetCore.v2.PC15k.zip -d data        # data/ShapeNetCore.v2.PC15k/<synset id>/{train,val,test}/*.npy
hf download xiaohui2022/lion_ckpt unconditional/airplane/cfg.yml unconditional/airplane/checkpoints/vae_only.pt \
    unconditional/chair/cfg.yml unconditional/chair/checkpoints/vae_only.pt --local-dir data/lion_ckpt
```

**ShapeNet SDF.** Download the ShapeNet-CoreV2 meshes (the dataset `ShapeNet/ShapeNetCore` on Hugging Face asks
to accept its terms of use first) and compute the SDF samples of every shape with the preprocessing of
[sdf_gen](https://github.com/1zb/sdf_gen), whose split lists are used:

```bash
hf download ShapeNet/ShapeNetCore --repo-type dataset --include "*.zip" --local-dir data/ShapeNetCore
for z in data/ShapeNetCore/*.zip; do unzip -q -n $z '*/models/model_normalized.obj' -d data/ShapeNetCore; done
git clone https://github.com/1zb/sdf_gen.git
git -C sdf_gen checkout 6890bcc
python tools/prepare_shapenet_sdf.py --meshes data/ShapeNetCore --sdf_gen sdf_gen --out data/shapenet_sdf/sdf
cp -r sdf_gen/shapenet_split data/shapenet_sdf/split
```

## Experiments

| experiment | paper | config |
|---|---|---|
| EMF, latent DiT-B/2, CelebA-HQ 256 | Tables 5, 6, 11; Fig. 4 | `configs/celebahq_latent_emf.yaml` |
| EMF with auxiliary branch (aux-EMF), latent DiT-B/2, CelebA-HQ 256 | Tables 5, 11; Fig. 3 | `configs/celebahq_latent_emf_aux.yaml` |
| MeanFlow baseline, latent DiT-B/2, CelebA-HQ 256 | Tables 5, 6, 11; Fig. 4 | `configs/celebahq_latent_meanflow.yaml` |
| EMF, x1-prediction, pixel JiT-B/16, CelebA-HQ 256 | Table 7; Fig. 7, 8 | `configs/celebahq_pixel_jit_emf_x1.yaml` |
| EMF, LION latent space, ShapeNet airplane and chair | Table 10 | arguments of `train_pc.py` below |
| EMF, x1-prediction, SDF from 64 surface points, ShapeNet | Table 9; Fig. 13, 14 | `configs/sdf_shapenet_emf_x1.yaml` |

Each image experiment is trained, sampled (one step, EMA weights, 50,000 images) and evaluated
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

**EMF, ShapeNet point clouds**

Two networks map noise in one step to the two latents of the frozen LION VAE, LION's global prior network to
the global latent and a point-token DiT to the 2,048 latent points, which the LION decoder turns into a point
cloud of 2,048 points. `eval_pc.py` generates one point cloud per shape of the validation split with the EMA
weights and reports 1-NNA, COV and MMD under the Chamfer distance.

```bash
python train_pc.py --cat airplane --out outputs/pointcloud_airplane --steps 200000 --bs 16 --lr 1e-4 --lr_steps 150000 --lr_gamma 0.2
python eval_pc.py --cat airplane --ckpt outputs/pointcloud_airplane/ema_200000.pt
python train_pc.py --cat chair --out outputs/pointcloud_chair --steps 200000 --bs 16 --lr 1e-4 --lr_steps 150000 --lr_gamma 0.2
python eval_pc.py --cat chair --ckpt outputs/pointcloud_chair/ema_200000.pt
```

**EMF, ShapeNet SDF**

The Functional Diffusion network maps a noise function, conditioned on 64 points of a shape's surface and its
category, in one step to the shape's SDF. Training runs four processes with 8 shapes each. `eval_sdf.py` generates
the SDF of every shape of the test split with the EMA weights and reports the Chamfer distance, F-score and
boundary loss.

```bash
accelerate launch --multi_gpu --num_processes 4 train_sdf.py --config configs/sdf_shapenet_emf_x1.yaml
python eval_sdf.py --config configs/sdf_shapenet_emf_x1.yaml --ckpt outputs/sdf_shapenet_emf_x1/epoch_450000.pt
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
[JiT](https://github.com/LTH14/JiT), [MeanFlow](https://arxiv.org/abs/2505.13447),
[PDT](https://github.com/shanemankiw/PDT) and [PointFlow](https://github.com/stevenygd/PointFlow); the point-cloud
experiment uses the code and the pretrained VAEs of [LION](https://github.com/nv-tlabs/LION) (NVIDIA Source Code
License); the SDF experiment uses the network and data pipeline of
[Functional Diffusion](https://github.com/1zb/functional-diffusion) and
[3DShape2VecSet](https://github.com/1zb/3DShape2VecSet) and the preprocessing of
[sdf_gen](https://github.com/1zb/sdf_gen) (MIT License). Files adapted from these projects keep their headers and
licences.
