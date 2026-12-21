"""Builds model / optimiser / EMA / trainer from a config."""
import os
import time

import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, set_seed

from .data import build_dataloader
from .models import EMA, build_model
from .trainers import TRAINERS


def make_lr_lambda(warmup_steps=0, use_lr_decay=False, decay_step_size=15000, decay_gamma=0.9):
    def linear_warmup_and_decay(step):
        if step < warmup_steps and warmup_steps > 0:
            lr = step / warmup_steps  # warm-up linearly from 0 to 1
        elif use_lr_decay:
            step_after_warmup = step - warmup_steps
            decay_factor = step_after_warmup // decay_step_size
            lr = decay_gamma ** decay_factor
        else:
            lr = 1.0  # constant lr
        return lr
    return linear_warmup_and_decay


def build_accelerator(cfg):
    loss_acc_step = cfg.get("loss_acc_step", 1)
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    mp = cfg.get("mixed_precision", "no")
    if mp and mp != "no":
        return Accelerator(gradient_accumulation_steps=loss_acc_step, mixed_precision=mp, kwargs_handlers=[ddp_kwargs])
    return Accelerator(gradient_accumulation_steps=loss_acc_step, kwargs_handlers=[ddp_kwargs])


def find_resume_checkpoint(run_dir):
    """Newest of latest.pt / epoch_*.pt in `run_dir` (by training step), or None."""
    best, best_step = None, -1
    if not os.path.isdir(run_dir):
        return None
    for f in os.listdir(run_dir):
        if f.startswith("epoch_") and f.endswith(".pt"):
            step = int(f[len("epoch_"):-3])
            if step > best_step:
                best, best_step = os.path.join(run_dir, f), step
    latest = os.path.join(run_dir, "latest.pt")
    if os.path.exists(latest):
        step = torch.load(latest, map_location="cpu", weights_only=False)["epoch"]
        if step > best_step:
            best, best_step = latest, step
    return best


def build(cfg, checkpoint=None, load_model_only=False, with_data=True, attempt=0):
    """Returns a dict with accelerator, model, optimizer, scheduler, ema, trainer, dataloader, start_step."""
    accelerator = build_accelerator(cfg)
    data_cfg, flow_cfg, optim_cfg, train_cfg = cfg["data"], cfg["flow"], cfg["optim"], cfg["train"]
    n_x, channel = data_cfg["img_size"], data_cfg["channel"]

    # fixed noise for the preview images
    torch.manual_seed(42)
    fix_x0 = torch.randn((train_cfg.get("validation_batch_size", 50), channel, n_x, n_x))

    seed = cfg.get("seed")
    if seed is None:
        seed = 42 + int(time.time())
    set_seed(seed, device_specific=True)

    model = build_model(cfg["model"]["family"], cfg["model"]["name"], **(cfg["model"].get("kwargs") or {}))

    lr = float(optim_cfg["lr"])
    betas = tuple(optim_cfg.get("betas", (0.9, 0.999)))
    weight_decay = optim_cfg.get("weight_decay", 0)
    optimizer = torch.optim.AdamW(
        [{"params": model.parameters(), "lr": lr, "initial_lr": lr}],
        betas=betas,
        weight_decay=weight_decay,
    )

    ckpt = None
    if checkpoint is not None:
        ckpt = torch.load(checkpoint, weights_only=False, map_location='cpu')
        model.load_state_dict(ckpt['model_state_dict'], strict=True)

    total_params = sum(p.numel() for p in model.parameters())
    if accelerator.is_main_process:
        print(f"Total parameters: {total_params:,}")
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=make_lr_lambda(
        optim_cfg.get("warmup_steps", 0), optim_cfg.get("use_lr_decay", False),
        optim_cfg.get("decay_step_size", 15000), optim_cfg.get("decay_gamma", 0.9)))

    vae, decoder_scale = None, 1.0
    if cfg.get("vae"):
        from diffusers import AutoencoderKL
        vae = AutoencoderKL.from_pretrained(cfg["vae"]["path"])
        vae.eval()
        decoder_scale = cfg["vae"].get("latent_scale", 0.18215)

    dataloader = build_dataloader(data_cfg) if with_data else None
    if vae is not None:
        vae = accelerator.prepare(vae)
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    if dataloader is not None:
        dataloader = accelerator.prepare(dataloader)

    start_step = 0
    if ckpt is not None and not load_model_only:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
            param_group['initial_lr'] = lr
            param_group['weight_decay'] = weight_decay
            param_group['betas'] = betas
        start_step = int(ckpt.get('epoch', 0))

    if start_step or attempt:
        # a resumed run must not replay the data order and noise of the run's first steps
        set_seed(seed + start_step + attempt, device_specific=True)
        if accelerator.scaler is not None and ckpt is not None and 'scaler_state_dict' in ckpt:
            accelerator.scaler.load_state_dict(ckpt['scaler_state_dict'])

    ema = EMA(model, decay=cfg.get("ema_decay", 0.9999))
    if ckpt is not None and not load_model_only:
        # checkpoints written by a multi-process run carry "model.module." keys, single-process ones "model."
        want = "model.module." if any(k.startswith("model.module.") for k in ema.state_dict()) else "model."
        state = {}
        for k, v in ckpt['ema_state_dict'].items():
            if k.startswith("model.module."):
                k = want + k[len("model.module."):]
            elif k.startswith("model."):
                k = want + k[len("model."):]
            state[k] = v
        ema.load_state_dict(state)

    trainer = TRAINERS[cfg["trainer"]](
        model, ema, accelerator, img_size=n_x, T=flow_cfg.get("T", 1000),
        device=accelerator.device, time_dist=flow_cfg.get("time_dist", ['uniform', -0.4, 1.0]),
        flow_ratio=flow_cfg["flow_ratio"], mean=flow_cfg.get("mean", True),
        decoder=vae, decoder_scale=decoder_scale, channel=channel,
        use_continous_time=flow_cfg.get("continuous_time", True),
        time_steps=flow_cfg.get("time_steps", 1000),
        loss_acc_step=cfg.get("loss_acc_step", 1),
    )
    trainer.fix_x0 = fix_x0.to(accelerator.device)

    return dict(accelerator=accelerator, model=model, optimizer=optimizer, scheduler=scheduler,
                ema=ema, trainer=trainer, dataloader=dataloader, start_step=start_step)


def cycle(iterable):
    while True:
        for i in iterable:
            yield i


def train(cfg, resume="auto"):
    run_dir = cfg["output_dir"]
    os.makedirs(run_dir, exist_ok=True)
    checkpoint = None
    if resume == "auto":
        checkpoint = find_resume_checkpoint(run_dir)
    elif resume not in (None, "", "none"):
        checkpoint = resume
    train_cfg = cfg["train"]
    for attempt in range(train_cfg.get("max_rollbacks", 50) + 1):
        parts = build(cfg, checkpoint=checkpoint, attempt=attempt)
        if parts["accelerator"].is_main_process and checkpoint:
            print(f"Resuming from {checkpoint} at step {parts['start_step']}", flush=True)
        status = parts["trainer"].train(
            cycle(parts["dataloader"]), parts["optimizer"], epochs=train_cfg["total_steps"],
            scheduler=parts["scheduler"], save_int=train_cfg["save_int"], sample_int=train_cfg["sample_int"],
            save_path=run_dir, validation_batch_size=train_cfg.get("validation_batch_size", 50),
            start_step=parts["start_step"], latest_int=train_cfg.get("latest_int", 0),
        )
        parts["accelerator"].wait_for_everyone()
        if status != "rollback":
            return
        # non-finite weights or a long run of non-finite losses: continue from the newest checkpoint with new noise
        newest = find_resume_checkpoint(run_dir)
        checkpoint = newest if newest is not None else checkpoint
        del parts
        torch.cuda.empty_cache()
    raise RuntimeError("training kept returning to the same checkpoint")


def generate(cfg, checkpoint, out_dir, num_images=50000, batch_size=64, use_ema=True, seed=0):
    parts = build(cfg, checkpoint=checkpoint, with_data=False)
    accelerator, trainer = parts["accelerator"], parts["trainer"]
    if accelerator.is_main_process:
        set_seed(seed)
        if use_ema:
            trainer.ema.train(False)   # copy the EMA weights into the model
        trainer.generate_images(save_dir=out_dir, total_images=num_images, batch_size=batch_size)
    accelerator.wait_for_everyone()
