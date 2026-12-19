# Euler Mean Flows

Official code for **Trajectory Consistency for One-Step Generation on Euler Mean Flows**
Zhiqi Li, Yuchen Sun, Duowen Chen, Jinjin He, Bo Zhu
Paper: https://arxiv.org/abs/2602.02571

Euler Mean Flows (EMF) train a one-step / few-step flow-map model `u(x_t, t, r)` without
Jacobian-vector products: the trajectory-consistency constraint is replaced by a linear surrogate
built from one local Euler step of the model,

```
x_{t+dt} = x_t + dt * u(x_t, t, t)
u_tgt    = (r - t - dt)_+ * (u(x_{t+dt}, t+dt, r) - u(x_t, t, r)) / dt + (x_1 - x_0)
loss     = adaptive_l2(u(x_t, t, r) - stopgrad(u_tgt))
```

with `x_t = t * x_1 + (1 - t) * x_0`, `x_0 ~ N(0, I)`. The repository contains the u-prediction
and x1-prediction variants, the auxiliary-branch variant and MeanFlow (JVP) baselines, for latent
and pixel-space image generation, point-cloud generation and SDF generation.

## Install

```bash
git clone https://github.com/ZhiqiLi-CG/Euler_Mean_Flow.git
cd Euler_Mean_Flow
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.10, PyTorch 2.11.0 (CUDA 12.8) and the package versions pinned in
`requirements.txt`, on one GPU. The point-cloud experiment compiles a small CUDA extension on first
use and therefore needs the CUDA toolkit (`nvcc` on the `PATH`, or `CUDA_HOME` set).

All commands below are run from the repository root. Data is read from `./data` and runs are
written to `./outputs`; set `EMF_DATA` / `EMF_OUTPUT` to use other locations. Any config value can
be overridden on the command line, e.g. `python train.py --config configs/celebahq_latent_emf.yaml data.batch_size=32 seed=1`.
A run that is started again resumes from its newest checkpoint.

## Data

**CelebA-HQ 256** (latent and pixel experiments, FID reference). Download the 30,000 images and
encode them with the Stable Diffusion VAE (`stabilityai/sd-vae-ft-mse`):

```bash
python tools/prepare_celebahq.py --out data/celebahq256/all
python tools/encode_celebahq_latents.py --images data/celebahq256/all --out data/celebahq256_sdvae_latents.pt
```

**ImageNet 256.** Pre-process ImageNet with the scripts of [REPA](https://github.com/sihyun-yu/REPA)
(`preprocessing/dataset_tools.py`), which write 256x256 center crops and their SD-VAE latents, and
store the latents as `data/imagenet256_latents/vae-sd.zip`:

```bash
python dataset_tools.py convert --source=<ILSVRC>/Data/CLS-LOC/train --dest=data/imagenet256/images \
    --resolution=256x256 --transform=center-crop-dhariwal
python dataset_tools.py encode --source=data/imagenet256/images --dest=data/imagenet256_latents/vae-sd.zip
```

**ShapeNet point clouds.** Download `ShapeNetCore.v2.PC15k.zip` from the
[PointFlow](https://github.com/stevenygd/PointFlow) data link and unpack it:

```bash
unzip ShapeNetCore.v2.PC15k.zip -d data        # data/ShapeNetCore.v2.PC15k/<synset id>/{train,val,test}/*.npy
```

**ShapeNet SDF.** The SDF experiment uses the ShapeNet-CoreV2 data of
[Functional Diffusion](https://github.com/1zb/functional-diffusion) /
[3DShape2VecSet](https://github.com/1zb/3DShape2VecSet), placed as

```
data/shapenet_sdf/3D_data_info/ShapeNetV2_point/<category>/{train,val,test}.lst
data/shapenet_sdf/real_dataset/<category>/<model>.npz     # vol_points, vol_sdf, near_points, near_sdf, surface_points
```

To try the code without the data sets, random files in the same formats are written by
`python tools/make_synthetic_imagenet_latents.py --out data/imagenet256_latents`,
`python tools/pointcloud/make_synthetic_pointclouds.py --out data/ShapeNetCore.v2.PC15k` and
`python tools/sdf/make_synthetic_sdf_data.py --out data/shapenet_sdf`.

## Experiments

| experiment | paper | config |
|---|---|---|
| EMF, latent DiT-B/2, CelebA-HQ 256 | Tables 5, 6, 11; Fig. 4 | `configs/celebahq_latent_emf.yaml` |
| EMF with auxiliary branch, latent DiT-B/2, CelebA-HQ 256 | Tables 5, 11 | `configs/celebahq_latent_emf_aux.yaml` |
| MeanFlow baseline, latent DiT-B/2, CelebA-HQ 256 | Tables 5, 6 | `configs/celebahq_latent_meanflow.yaml` |
| EMF, class-conditional latent DiT-B/2, ImageNet 256 | Tables 3, 5, 6 | `configs/imagenet_latent_emf.yaml` |
| EMF (x1-prediction), pixel JiT-B/16, CelebA-HQ 256 | Tables 4, 7 | `configs/celebahq_pixel_jit_emf_x1.yaml` |
| MeanFlow baseline (x1-prediction), pixel JiT-B/16, CelebA-HQ 256 | Table 7 | `configs/celebahq_pixel_jit_meanflow_x1.yaml` |
| Flow-matching baseline (x1-prediction), pixel JiT-B/16, CelebA-HQ 256 | Table 7 | `configs/celebahq_pixel_jit_fm_x1.yaml` |
| EMF (x1-prediction), ShapeNet point clouds, DiT-3D in point space | Sec. 6.2.4 (point-space variant) | `configs/pointcloud_shapenet_emf_x1.yaml` |
| EMF (x1-prediction), SDF from surface points, ShapeNet | Table 9; Fig. 13, 14 | `configs/sdf_shapenet_emf_x1.yaml` |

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

**EMF, latent ImageNet** (the config sets a batch size of 128 per process; the paper uses 256 in total on two GPUs)

```bash
python train.py --config configs/imagenet_latent_emf.yaml
python sample.py --config configs/imagenet_latent_emf.yaml --ckpt outputs/imagenet_latent_emf/epoch_800000.pt --out samples/imagenet_latent_emf
python eval_fid.py --real data/imagenet256/images --fake samples/imagenet_latent_emf
```

**EMF (x1-prediction), pixel CelebA-HQ**

```bash
python train.py --config configs/celebahq_pixel_jit_emf_x1.yaml
python sample.py --config configs/celebahq_pixel_jit_emf_x1.yaml --ckpt outputs/celebahq_pixel_jit_emf_x1/epoch_600000.pt --out samples/celebahq_pixel_jit_emf_x1
python eval_fid.py --real data/celebahq256/all --fake samples/celebahq_pixel_jit_emf_x1
```

**MeanFlow and flow-matching baselines, pixel CelebA-HQ.** Same three commands with
`configs/celebahq_pixel_jit_meanflow_x1.yaml` or `configs/celebahq_pixel_jit_fm_x1.yaml` (and the
matching `outputs/<name>` and `samples/<name>` folders).

**EMF (x1-prediction), ShapeNet point clouds, DiT-3D in point space** (2048 points; `data.category=airplane` selects another
category; the second command generates one cloud per validation shape in one step and reports
1-NNA, COV and MMD under the Chamfer distance)

```bash
python train.py --config configs/pointcloud_shapenet_emf_x1.yaml
python tools/pointcloud/evaluate.py --config configs/pointcloud_shapenet_emf_x1.yaml --ckpt outputs/pointcloud_shapenet_emf_x1/epoch_<N>.pt --out samples/pointcloud_shapenet_emf_x1
```

**EMF (x1-prediction), ShapeNet SDF** (boundary loss, Chamfer distance and F-score of one-step generation;
`<N>` is the training step of the checkpoint)

```bash
python train.py --config configs/sdf_shapenet_emf_x1.yaml
python tools/sdf/eval_boundary.py --config configs/sdf_shapenet_emf_x1.yaml --ckpt outputs/sdf_shapenet_emf_x1/epoch_<N>.pt
python tools/sdf/sample_grids.py --config configs/sdf_shapenet_emf_x1.yaml --ckpt outputs/sdf_shapenet_emf_x1/epoch_<N>.pt --out samples/sdf_shapenet_emf_x1
python tools/sdf/chamfer_fscore.py --root samples/sdf_shapenet_emf_x1
```

Training speed and GPU memory (Table 5) are measured with
`python tools/benchmark.py --config configs/<name>.yaml`.

## Results

One-step FID-50k with the commands above.

| experiment | paper | this code |
|---|---|---|
| EMF, latent DiT-B/2, CelebA-HQ 256 | 10.8 | 10.4 (1 seed) |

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

This code builds on [DiT](https://github.com/facebookresearch/DiT),
[JiT](https://github.com/LTH14/JiT), [SiT](https://github.com/willisma/SiT),
[Lightning-DiT](https://github.com/hustvl/LightningDiT),
[DiT-3D](https://github.com/DiT-3D/DiT-3D), [PVCNN](https://github.com/mit-han-lab/pvcnn),
[PointFlow](https://github.com/stevenygd/PointFlow),
[MeanFlow](https://arxiv.org/abs/2505.13447),
[Functional Diffusion](https://github.com/1zb/functional-diffusion) and
[3DShape2VecSet](https://github.com/1zb/3DShape2VecSet). Files adapted from these projects keep
their headers and licences.
