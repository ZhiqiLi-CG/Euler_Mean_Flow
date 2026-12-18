"""Point-cloud generation on ShapeNet (DiT-3D backbone), x1-prediction Euler Mean Flow."""
import os
import time

import torch
from accelerate.utils import set_seed
from torch.utils.data import DataLoader

from emf.models.ema import EMA
from emf.runner import build_accelerator, make_lr_lambda, cycle, find_resume_checkpoint
from .dataset import ShapeNet15kPointClouds
from .models import DiT3D_models_WindAttn_X1
from .trainer import FM_X1


def build_model(cfg):
    model_cfg = cfg["model"]
    return DiT3D_models_WindAttn_X1[model_cfg["name"]](
        pretrained=False,
        input_size=model_cfg["voxel_size"],
        window_size=model_cfg.get("window_size", 4),
        window_block_indexes=tuple(model_cfg.get("window_block_indexes", ())),
        num_classes=model_cfg.get("num_classes", 55),
    )


def build(cfg, checkpoint=None, with_data=True):
    accelerator = build_accelerator(cfg)
    data_cfg, optim_cfg = cfg["data"], cfg["optim"]

    dataloader = None
    if with_data:
        dataset = ShapeNet15kPointClouds(
            root_dir=data_cfg["path"],
            categories=data_cfg["category"].split(','), split='train',
            tr_sample_size=data_cfg["npoints"],
            te_sample_size=data_cfg["npoints"],
            scale=1.,
            normalize_per_shape=data_cfg.get("normalize_per_shape", False),
            normalize_std_per_axis=data_cfg.get("normalize_std_per_axis", False),
            random_subsample=True)
        dataloader = DataLoader(dataset, batch_size=data_cfg["batch_size"], shuffle=True, drop_last=True,
                                num_workers=data_cfg.get("num_workers", 0))

    torch.manual_seed(42)
    fix_x0 = torch.randn(
        (cfg["train"].get("validation_batch_size", 50), data_cfg["npoints"], data_cfg.get("dimension", 3))
    ).transpose(1, 2)
    seed = cfg.get("seed")
    if seed is None:
        seed = 42 + int(time.time())
    set_seed(seed, device_specific=True)

    model = build_model(cfg)
    lr = float(optim_cfg["lr"])
    betas = tuple(optim_cfg.get("betas", (0.9, 0.999)))
    weight_decay = optim_cfg.get("weight_decay", 0)
    optimizer = torch.optim.AdamW(
        [{"params": model.parameters(), "lr": lr, "initial_lr": lr}],
        betas=betas, weight_decay=weight_decay,
    )
    ckpt = None
    if checkpoint is not None:
        ckpt = torch.load(checkpoint, weights_only=False, map_location='cpu')
        model.load_state_dict(ckpt['model_state_dict'])
    if accelerator.is_main_process:
        print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=make_lr_lambda(
        optim_cfg.get("warmup_steps", 0), optim_cfg.get("use_lr_decay", False),
        optim_cfg.get("decay_step_size", 15000), optim_cfg.get("decay_gamma", 0.9)))
    if dataloader is not None:
        model, optimizer, scheduler, dataloader = accelerator.prepare(model, optimizer, scheduler, dataloader)
    else:
        model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    start_step = 0
    if ckpt is not None:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_step = int(ckpt.get("epoch", 0))
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
            param_group['initial_lr'] = lr
            param_group['weight_decay'] = weight_decay
            param_group['betas'] = betas

    ema = EMA(model, decay=cfg.get("ema_decay", 0.9999))
    if ckpt is not None:
        ema.load_state_dict(ckpt['ema_state_dict'])

    flow_cfg = cfg["flow"]
    trainer = FM_X1(
        model, ema, accelerator, point_number=data_cfg["npoints"], dimension=data_cfg.get("dimension", 3),
        T=flow_cfg.get("T", 1000), device=accelerator.device, time_dist=['uniform', None, None],
        flow_ratio=flow_cfg["flow_ratio"], mean=flow_cfg.get("mean", True),
        use_continous_time=flow_cfg.get("continuous_time", True), loss_acc_step=cfg.get("loss_acc_step", 1),
    )
    trainer.fix_x0 = fix_x0.to(accelerator.device)
    return dict(accelerator=accelerator, model=model, optimizer=optimizer, scheduler=scheduler, ema=ema,
                trainer=trainer, dataloader=dataloader, start_step=start_step)


def train(cfg, resume="auto"):
    run_dir = cfg["output_dir"]
    os.makedirs(run_dir, exist_ok=True)
    checkpoint = None
    if resume == "auto":
        checkpoint = find_resume_checkpoint(run_dir)
    elif resume not in (None, "", "none"):
        checkpoint = resume
    parts = build(cfg, checkpoint=checkpoint)
    train_cfg = cfg["train"]
    parts["trainer"].train(
        cycle(parts["dataloader"]), parts["optimizer"], epochs=train_cfg["total_steps"],
        scheduler=parts["scheduler"], save_int=int(train_cfg["save_int"]), sample_int=int(train_cfg["sample_int"]),
        save_path=run_dir, validation_batch_size=train_cfg.get("validation_batch_size", 50),
        start_step=parts["start_step"], latest_int=int(train_cfg.get("latest_int", 0)),
    )
    parts["accelerator"].wait_for_everyone()
