"""Numerical equivalence check of this code base against the original research code.

For one experiment, the original modules (from a checkout of the research repository,
given with --orig) and the modules of this repository are driven with the same seed,
the same initial weights and the same batches.  Compared are

  * the training-loss values of the first optimisation steps (through the real
    training loops on both sides: time sampling, noising, loss, AdamW, EMA),
  * the model weights after those steps,
  * the sampler outputs (one-step and RK4) for fixed weights and fixed noise.

Usage (GPU, mixed precision as in the experiments):

    python tests/test_equivalence.py --exp celebahq_latent_emf --orig <mean_field checkout, branch DiT>

Experiments and the branch of the original repository they come from:

    celebahq_latent_emf, celebahq_latent_emf_aux, celebahq_latent_meanflow   mean_field @ DiT
    imagenet_latent_emf                                                    mean_field @ ImageNet
    celebahq_pixel_jit_emf_x1                                              mean_field @ JiT_new
    sdf_shapenet_emf_x1                                                    UnifiedMeanFlow @ 3D_new_project
"""
import argparse
import contextlib
import io
import os
import sys
import tempfile
import types

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


class _Permissive(types.ModuleType):
    """Stand-in for the original `hyperparameters` module (which loads datasets from
    hard-coded paths at import time)."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return None


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def perturb_zero_init(model, seed=1234):
    """The networks zero-initialise their output layers; give those layers small random
    values so that losses and samples depend on every part of the network."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad and float(p.abs().max()) == 0.0:
                p.copy_(torch.randn(p.shape, generator=g) * 0.02)


class LossRecorder:
    def __init__(self, model):
        self.values = []
        self.handle = model.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        if isinstance(output, (tuple, list)) and len(output) == 2 and output[0].ndim == 0:
            self.values.append((float(output[0].detach().double()), float(output[1].detach().double())))

    def close(self):
        self.handle.remove()


def cycle(batches):
    while True:
        for b in batches:
            yield b


def max_abs_diff(a, b):
    return float((a.double() - b.double()).abs().max())


def state_diff(m1, m2):
    s1, s2 = m1.state_dict(), m2.state_dict()
    assert s1.keys() == s2.keys(), set(s1.keys()) ^ set(s2.keys())
    return max(max_abs_diff(s1[k], s2[k]) for k in s1)


# --------------------------------------------------------------------------- image experiments
IMAGE_SPECS = {
    # name: (orig model registry, orig model name, orig trainer class, clean family, clean trainer key, kind)
    "celebahq_latent_emf": dict(orig_models="Uncond_DiT_U_models", arch="DiT-B/2", orig_trainer="FM_U",
                                family="dit_emf", trainer="latent_uncond", kwargs={}, batch=64),
    "celebahq_latent_emf_aux": dict(orig_models="Uncond_DiT_U_Aux_models", arch="DiT-B/2", orig_trainer="FM_U",
                                    family="dit_emf_aux", trainer="latent_uncond",
                                    kwargs=dict(aux_depth=4, alpha1=0.7, alpha2=0.3), batch=64),
    "celebahq_latent_meanflow": dict(orig_models="Uncond_DiT_U_Ori_models", arch="DiT-B/2", orig_trainer="FM_U",
                                     family="dit_meanflow", trainer="latent_uncond", kwargs={}, batch=64),
    "imagenet_latent_emf": dict(orig_models="Cond_DiT_U_models", arch="DiT-B/2", orig_trainer="FM_U_Cond",
                                family="dit_emf_cond", trainer="latent_cond", kwargs={}, batch=128,
                                time_dist=['lognorm', -0.4, 1.0]),
    "celebahq_pixel_jit_emf_x1": dict(orig_models="Uncond_JiT_DFM_models", arch="JiT-B/16", orig_trainer="DFM_X1",
                                      family="jit_emf_x1", trainer="pixel_x1", kwargs={}, batch=16, pixel=True),
}


def run_image(exp, orig_root, steps, seed, device):
    from accelerate import Accelerator

    spec = IMAGE_SPECS[exp]
    pixel = spec.get("pixel", False)
    cond = spec["trainer"] == "latent_cond"
    B = spec["batch"]
    C, HW = (3, 256) if pixel else (4, 32)
    time_dist = spec.get("time_dist", ['uniform', -0.4, 1.0])
    flow_ratio = 0.75
    T = 4  # RK4 steps of the ODE sampler in this test

    # fixed data, shared by both sides
    g = torch.Generator().manual_seed(seed)
    batches = []
    for _ in range(steps):
        x = torch.randn(B, C, HW, HW, generator=g)
        if cond:
            batches.append([x, torch.randint(0, 1000, (B,), generator=g)])
        else:
            batches.append([x])
    x0 = torch.randn(8, C, HW, HW, generator=g)

    def fresh_accelerator():
        return Accelerator(gradient_accumulation_steps=1, mixed_precision='fp16' if device == "cuda" else "no")

    # ---------------- original code
    acc_o = fresh_accelerator()
    stub = _Permissive("hyperparameters")
    stub.accelerator = acc_o
    stub.loss_acc_step = 1
    sys.modules["hyperparameters"] = stub
    sys.path.insert(0, orig_root)
    import model as orig_model
    import generative as orig_generative
    sys.path.remove(orig_root)

    seed_all(seed)
    model_o = getattr(orig_model, spec["orig_models"])[spec["arch"]]()
    perturb_zero_init(model_o)
    init_state = {k: v.clone() for k, v in model_o.state_dict().items()}

    def make_optimizer(model):
        return torch.optim.AdamW([{"params": model.parameters(), "lr": 1e-4, "initial_lr": 1e-4}],
                                 betas=(0.9, 0.999), weight_decay=0)

    def run_side(side):
        if side == "orig":
            acc = acc_o
            model = model_o
        else:
            from emf.models import build_model
            acc = fresh_accelerator()
            seed_all(seed)
            model = build_model(spec["family"], spec["arch"], **spec["kwargs"])
            model.load_state_dict(init_state, strict=True)
        optimizer = make_optimizer(model)
        model, optimizer = acc.prepare(model, optimizer)
        if side == "orig":
            ema = orig_model.EMA(model, decay=0.9999)
            trainer = getattr(orig_generative, spec["orig_trainer"])(
                model, ema, img_size=HW, T=T, device=acc.device, time_dist=time_dist,
                flow_ratio=flow_ratio, mean=True, decoder=None, decoder_scale=1.0, channel=C)
        else:
            from emf.models import EMA
            from emf.trainers import TRAINERS
            ema = EMA(model, decay=0.9999)
            trainer = TRAINERS[spec["trainer"]](
                model, ema, acc, img_size=HW, T=T, device=acc.device, time_dist=time_dist,
                flow_ratio=flow_ratio, mean=True, decoder=None, decoder_scale=1.0, channel=C,
                use_continous_time=True, time_steps=1000)
        trainer.fix_x0 = x0.to(acc.device)
        dev_batches = [[x.to(acc.device) for x in b] for b in batches]
        rec = LossRecorder(acc.unwrap_model(model))
        seed_all(seed + 1)
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)   # the original loop appends a log file to the working directory
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    trainer.train(cycle(dev_batches), optimizer, epochs=steps, scheduler=None,
                                  save_int=10 ** 9, sample_int=10 ** 9, save_path=tmp)
            finally:
                os.chdir(cwd)
        rec.close()
        return acc.unwrap_model(model), ema, trainer, rec.values

    model_o_t, ema_o, trainer_o, losses_o = run_side("orig")
    model_c_t, ema_c, trainer_c, losses_c = run_side("clean")

    report = {"losses_orig": losses_o, "losses_clean": losses_c}
    report["loss_max_abs_diff"] = max(abs(a[0] - b[0]) for a, b in zip(losses_o, losses_c))
    report["mse_max_abs_diff"] = max(abs(a[1] - b[1]) for a, b in zip(losses_o, losses_c))
    report["weights_max_abs_diff_after_training"] = state_diff(model_o_t, model_c_t)
    report["ema_max_abs_diff_after_training"] = max(
        max_abs_diff(a, b) for a, b in zip(ema_o.shadow_params, ema_c.shadow_params))

    # samplers: same weights, same noise
    model_c_t.load_state_dict(model_o_t.state_dict(), strict=True)
    x0d = x0.to(trainer_o.device)
    with contextlib.redirect_stdout(io.StringIO()):
        seed_all(seed + 2)
        one_o = trainer_o.sample_fm_mean(model_o_t, x0d.shape[0], x0d)
        seed_all(seed + 2)
        one_c = trainer_c.sample_fm_mean(model_c_t, x0d.shape[0], x0d)
        seed_all(seed + 3)
        ode_o = trainer_o.sample_fm(model_o_t, x0d.shape[0], x0d)
        seed_all(seed + 3)
        ode_c = trainer_c.sample_fm(model_c_t, x0d.shape[0], x0d)
    report["one_step_sampler_max_abs_diff"] = max_abs_diff(one_o, one_c)
    report["one_step_sampler_output_abs_mean"] = float(one_o.abs().mean())
    report["one_step_minus_noise_abs_mean"] = float((one_o - x0).abs().mean())
    report["rk4_sampler_max_abs_diff"] = max_abs_diff(ode_o, ode_c)
    assert len(losses_o) == len(losses_c) == steps
    return report


# --------------------------------------------------------------------------- SDF experiment
def _load_by_path(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_sdf(orig_root, steps, seed, device):
    """Original: UnifiedMeanFlow @ 3D_new_project, directory 3D/ (a reduced network size and
    synthetic point sets are used; the code paths are those of the experiment)."""
    from accelerate import Accelerator

    root3d = os.path.join(orig_root, "3D")
    depth, dim, B = 4, 128, 2
    n_context, n_query, n_surface = 1024 * 4, 2048, 4096

    g = torch.Generator().manual_seed(seed)
    batches = []
    for _ in range(steps):
        batches.append((
            torch.rand(B, n_query, 3, generator=g) * 2 - 1, torch.randn(B, n_query, generator=g) * 0.2,
            torch.rand(B, n_context, 3, generator=g) * 2 - 1, torch.randn(B, n_context, generator=g) * 0.2,
            torch.rand(B, n_surface, 3, generator=g) * 2 - 1, torch.randint(0, 55, (B,), generator=g),
        ))
    grid_query = torch.rand(B, 4096, 3, generator=g) * 2 - 1

    def fresh_accelerator():
        return Accelerator(gradient_accumulation_steps=1, mixed_precision='fp16' if device == "cuda" else "no")

    # the original `utils` package needs VTK / taichi for file output; only its loss helpers matter here
    acc_o = fresh_accelerator()
    stub = _Permissive("hyperparameters")
    stub.accelerator = acc_o
    stub.loss_acc_step = 1
    stub.all_category = list(range(55))
    sys.modules["hyperparameters"] = stub
    orig_loss = _load_by_path("orig_sdf_loss", os.path.join(root3d, "utils", "loss.py"))
    orig_plot = _load_by_path("orig_sdf_plot", os.path.join(root3d, "utils", "plot.py"))
    utils_stub = _Permissive("utils")
    utils_stub.stopgrad = orig_loss.stopgrad
    utils_stub.adaptive_l2_loss = orig_loss.adaptive_l2_loss
    utils_stub.plot_loss_curve = orig_plot.plot_loss_curve
    sys.modules["utils"] = utils_stub
    sys.modules["torchgeometry"] = _Permissive("torchgeometry")
    orig_model_mod = _load_by_path("orig_sdf_model", os.path.join(root3d, "models", "models_ae_cond.py"))
    orig_ema_mod = _load_by_path("orig_sdf_ema", os.path.join(root3d, "models", "ema.py"))
    orig_trainer_mod = _load_by_path("orig_sdf_trainer", os.path.join(root3d, "generative_model", "meanflow_cond.py"))

    seed_all(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        model_o = orig_model_mod.NetworkCondition(depth=depth, dim=dim, all_catogary_num=55)
    perturb_zero_init(model_o)
    init_state = {k: v.clone() for k, v in model_o.state_dict().items()}

    def run_side(side):
        if side == "orig":
            acc, model = acc_o, model_o
        else:
            from emf_sdf.model import NetworkCondition
            acc = fresh_accelerator()
            seed_all(seed)
            model = NetworkCondition(depth=depth, dim=dim, all_catogary_num=55)
            model.load_state_dict(init_state, strict=True)
        optimizer = torch.optim.AdamW([{"params": model.parameters(), "lr": 1e-5, "initial_lr": 1e-5}],
                                      betas=(0.9, 0.999), weight_decay=0)
        model, optimizer = acc.prepare(model, optimizer)
        dev_batches = [tuple(x.to(acc.device) for x in b) for b in batches]
        if side == "orig":
            ema = orig_ema_mod.EMA(model, decay=0.9999)
            trainer = orig_trainer_mod.MeanflowFunctionalCondition(
                model, ema, device=acc.device, time_dist=['uniform', None, None], flow_ratio=0.25)
        else:
            from emf_sdf.ema import EMA
            from emf_sdf.trainer import MeanflowFunctionalCondition
            ema = EMA(model, decay=0.9999)
            trainer = MeanflowFunctionalCondition(
                model, ema, acc, list(range(55)), device=acc.device, time_dist=['uniform', None, None], flow_ratio=0.25)
        rec = LossRecorder(acc.unwrap_model(model))
        seed_all(seed + 1)
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    trainer.train(cycle(dev_batches), optimizer, epochs=steps, scheduler=None,
                                  save_int=10 ** 9, output_obj_int=10 ** 9, save_path=tmp, fix_val=None)
            finally:
                os.chdir(cwd)
        rec.close()
        return acc.unwrap_model(model), ema, trainer, rec.values, dev_batches

    model_o_t, ema_o, trainer_o, losses_o, dev_batches = run_side("orig")
    model_c_t, ema_c, trainer_c, losses_c, _ = run_side("clean")
    report = {"losses_orig": losses_o, "losses_clean": losses_c}
    report["loss_max_abs_diff"] = max(abs(a[0] - b[0]) for a, b in zip(losses_o, losses_c))
    report["mse_max_abs_diff"] = max(abs(a[1] - b[1]) for a, b in zip(losses_o, losses_c))
    report["weights_max_abs_diff_after_training"] = state_diff(model_o_t, model_c_t)
    report["ema_max_abs_diff_after_training"] = max(
        max_abs_diff(a, b) for a, b in zip(ema_o.shadow_params, ema_c.shadow_params))

    model_c_t.load_state_dict(model_o_t.state_dict(), strict=True)
    fix_val = dev_batches[0]
    gq = grid_query.to(fix_val[0].device)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        seed_all(seed + 2)
        one_o = trainer_o.sample(fix_val, model_o_t, gq, n_steps=1)
        seed_all(seed + 2)
        one_c = trainer_c.sample(fix_val, model_c_t, gq, n_steps=1)
        seed_all(seed + 3)
        multi_o = trainer_o.sample(fix_val, model_o_t, gq, n_steps=4)
        seed_all(seed + 3)
        multi_c = trainer_c.sample(fix_val, model_c_t, gq, n_steps=4)
        seed_all(seed + 4)
        ev_o = trainer_o.eval(fix_val, model_o_t, n_steps=1)
        seed_all(seed + 4)
        ev_c = trainer_c.eval(fix_val, model_c_t, n_steps=1)
    report["one_step_sampler_max_abs_diff"] = max_abs_diff(one_o, one_c)
    report["one_step_sampler_output_abs_mean"] = float(one_o.abs().mean())
    report["multi_step_sampler_max_abs_diff"] = max_abs_diff(multi_o, multi_c)
    report["boundary_eval_max_abs_diff"] = max(abs(a - b) for a, b in zip(ev_o, ev_c))
    assert len(losses_o) == len(losses_c) == steps
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--orig", required=True, help="root of the original checkout (see the table above)")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tol", type=float, default=1e-5)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.exp in IMAGE_SPECS:
        report = run_image(args.exp, args.orig, args.steps, args.seed, device)
    elif args.exp == "sdf_shapenet_emf_x1":
        report = run_sdf(args.orig, args.steps, args.seed, device)
    else:
        raise SystemExit(f"unknown experiment {args.exp}")

    print(f"== {args.exp} (device {device}) ==")
    for i, (a, b) in enumerate(zip(report.pop("losses_orig"), report.pop("losses_clean"))):
        print(f"step {i + 1}: loss original {a[0]:.10f}  this repo {b[0]:.10f}   |diff| {abs(a[0] - b[0]):.3e}")
    worst = 0.0
    for k, v in report.items():
        print(f"{k}: {v:.6e}")
        if k.endswith("diff") or "_diff_" in k:
            worst = max(worst, v)
    ok = worst <= args.tol
    print("RESULT:", "PASS" if ok else "FAIL", f"(largest difference {worst:.3e}, tolerance {args.tol:.0e})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
