"""SDF generation on ShapeNet (Functional Diffusion architecture), x1-prediction Euler Mean Flow."""
import os
import time

import torch
from accelerate.utils import set_seed
from torch.utils.data import DataLoader

from emf.runner import build_accelerator, make_lr_lambda, cycle, find_resume_checkpoint
from .dataset import build_shape_surface_occupancy_dataset
from .ema import EMA
from .model import NetworkCondition
from .trainer import MeanflowFunctionalCondition


def collect_first_per_category(validation_dataloader, all_category):
    """One validation shape per category, used for the preview samples during training."""
    category_to_item = {}
    for batch in validation_dataloader:
        query_points, query_values, context_points, context_values, surface, categories = batch
        B = categories.shape[0]
        for i in range(B):
            cat = int(categories[i].item())
            if cat not in category_to_item:
                category_to_item[cat] = [
                    query_points[i:i+1],
                    query_values[i:i+1],
                    context_points[i:i+1],
                    context_values[i:i+1],
                    surface[i:i+1],
                    categories[i:i+1],
                ]
        if len(category_to_item) >= len(all_category):
            break
    merged = [torch.cat([v[j] for v in category_to_item.values()], dim=0) for j in range(6)]
    return tuple(merged)


def load_ema_state(ema, checkpoint, strict=False):
    """Load EMA weights; handles the 'model.module.' prefix of multi-GPU checkpoints."""
    state_dict = checkpoint["ema_state_dict"]
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("model.module."):
            k = k.replace("model.module.", "model.")
        new_state_dict[k] = v
    ema.load_state_dict(new_state_dict, strict=strict)
    return ema


def build(cfg, checkpoint=None, splits=("train", "val")):
    accelerator = build_accelerator(cfg)
    data_cfg, optim_cfg, train_cfg = cfg["data"], cfg["optim"], cfg["train"]
    os.makedirs(cfg["output_dir"], exist_ok=True)
    bad_log = os.path.join(cfg["output_dir"], "missing_files.log")

    loaders, all_category = {}, None
    if "train" in splits:
        dataset_train = build_shape_surface_occupancy_dataset('train', data_cfg["split_path"], data_cfg["sdf_path"], bad_log)
        loaders["train"] = DataLoader(dataset_train, batch_size=data_cfg["batch_size"], shuffle=True, drop_last=True,
                                      num_workers=data_cfg.get("num_workers", 4))
        all_category = dataset_train.all_category()
    if "val" in splits:
        dataset_val = build_shape_surface_occupancy_dataset('val', data_cfg["split_path"], data_cfg["sdf_path"], bad_log)
        loaders["val"] = DataLoader(dataset_val, batch_size=data_cfg.get("validation_batch_size", 2), shuffle=False,
                                    drop_last=False, num_workers=1)
        if all_category is None:
            all_category = dataset_val.all_category()

    torch.manual_seed(42)
    fix_val = None
    if "train" in splits and "val" in splits:
        fix_val = collect_first_per_category(loaders["val"], all_category)
    seed = cfg.get("seed")
    if seed is None:
        seed = 42 + int(time.time())
    set_seed(seed, device_specific=True)

    model_cfg = cfg["model"]
    model = NetworkCondition(
        depth=model_cfg["depth"],
        dim=model_cfg["dim"],
        all_catogary_num=model_cfg.get("num_categories", 55),
        loss_gamma=model_cfg.get("loss_gamma", 0.5),
        loss_c=float(model_cfg.get("loss_c", 1e-3)),
    )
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
        optim_cfg.get("warmup_steps", 500), optim_cfg.get("use_lr_decay", False),
        optim_cfg.get("decay_step_size", 15000), optim_cfg.get("decay_gamma", 0.9)))
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    for k in loaders:
        loaders[k] = accelerator.prepare(loaders[k])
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
        load_ema_state(ema, ckpt)

    trainer = MeanflowFunctionalCondition(
        model, ema, accelerator, all_category, device=accelerator.device,
        time_dist=['uniform', None, None], flow_ratio=cfg["flow"]["flow_ratio"],
        num_steps=cfg["flow"].get("time_steps", 1000), loss_acc_step=cfg.get("loss_acc_step", 1))
    if fix_val is not None:
        fix_val = tuple(v.to(accelerator.device) for v in fix_val)
    return dict(accelerator=accelerator, model=model, optimizer=optimizer, scheduler=scheduler, ema=ema,
                trainer=trainer, loaders=loaders, fix_val=fix_val, start_step=start_step)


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
        cycle(parts["loaders"]["train"]), parts["optimizer"], epochs=train_cfg["total_steps"],
        scheduler=parts["scheduler"], save_int=int(train_cfg["save_int"]),
        output_obj_int=int(train_cfg["output_obj_int"]), save_path=run_dir, fix_val=parts["fix_val"],
        start_step=parts["start_step"], sample_res=train_cfg.get("sample_res", 50),
    )
    parts["accelerator"].wait_for_everyone()
