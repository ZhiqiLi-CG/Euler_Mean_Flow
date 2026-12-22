"""Training loop and one-step sampler for SDF generation from 64 surface points."""
import os

import torch

from .model import noise_function

NUM_CONTEXT = 1024 * 48   # points at which the context function is represented
NUM_COND = 64             # conditioning surface points


def learning_rate(cfg, step):
    """Learning rate of optimizer step `step` + 1: linear warm-up, then multiplied by lr_gamma at each milestone."""
    o = cfg["optim"]
    lr = float(o["lr"]) * min(1.0, (step + 1) / max(1, o.get("warmup_steps", 0)))
    return lr * o.get("lr_gamma", 1.0) ** sum(step >= m for m in o.get("lr_milestones", []))


def save_checkpoint(path, model, optimizer, ema, step):
    torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "ema_state_dict": ema.state_dict(), "epoch": step}, path + ".tmp")
    os.replace(path + ".tmp", path)


def train(cfg, accelerator, model, ema, optimizer, loader, run_dir, start_step=0):
    """Writes <run_dir>/epoch_<step>.pt every ckpt_int steps and at the end, <run_dir>/latest.pt every save_int steps
    in between (both hold model, optimizer and EMA; a run that is started again resumes from the newer) and log.txt
    (step, learning rate, loss, mean squared residual, averaged over log_int steps)."""
    tc = cfg["train"]
    device = accelerator.device
    acc_loss, acc_mse, n = 0.0, 0.0, 0
    step = start_step
    model.train()
    while step < tc["total_steps"]:
        for batch in loader:
            query_points, query_values, context_points, context_values, surface, categories = [
                b.to(device, non_blocking=True) for b in batch]
            for g in optimizer.param_groups:
                g["lr"] = learning_rate(cfg, step)
            loss, mse = model(context_points, context_values, query_points, query_values, surface, categories,
                              cfg["flow"]["flow_ratio"], num_steps=cfg["flow"]["time_steps"])
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            ema.update_ema()
            optimizer.zero_grad()
            step += 1
            acc_loss, acc_mse, n = acc_loss + loss.item(), acc_mse + mse.item(), n + 1
            if accelerator.is_main_process:
                if step % tc["log_int"] == 0:
                    with open(os.path.join(run_dir, "log.txt"), "a") as f:
                        f.write(f"{step} {learning_rate(cfg, step - 1):.3e} {acc_loss / n:.6f} {acc_mse / n:.6f}\n")
                    acc_loss, acc_mse, n = 0.0, 0.0, 0
                if step % tc["ckpt_int"] == 0 or step == tc["total_steps"]:
                    save_checkpoint(os.path.join(run_dir, f"epoch_{step}.pt"), accelerator.unwrap_model(model), optimizer, ema, step)
                elif step % tc["save_int"] == 0:
                    save_checkpoint(os.path.join(run_dir, "latest.pt"), accelerator.unwrap_model(model), optimizer, ema, step)
            if step % tc["save_int"] == 0:
                accelerator.wait_for_everyone()
            if step >= tc["total_steps"]:
                break
    accelerator.wait_for_everyone()


@torch.no_grad()
def one_step(model, categories, point_cond, noise_res=64):
    """One step from noise (t = 0) to data (r = 1): latent set and time embeddings to decode the SDF with."""
    B, device = point_cond.shape[0], point_cond.device
    context_points = torch.rand(B, NUM_CONTEXT, 3, device=device) * 2 - 1
    noise_grid = torch.randn(B, 1, noise_res, noise_res, noise_res, device=device)
    context_values = noise_function(noise_grid, context_points)
    t_embeddings = model.map_noise(torch.zeros(B, device=device))[:, None]
    r_embeddings = model.map_noise(torch.ones(B, device=device))[:, None]
    cond = model.condition(categories)[:, None]
    x = model.forward_features(context_points, context_values[:, :, None], t_embeddings, r_embeddings, cond, point_cond)
    return x, t_embeddings, r_embeddings


@torch.no_grad()
def decode_chunked(model, queries, x, t_embeddings, r_embeddings, chunk=2 ** 18):
    """model.decode over many query points (e.g. a 129^3 grid), `chunk` points at a time."""
    return torch.cat([model.decode(queries[:, i:i + chunk], x, t_embeddings, r_embeddings)
                      for i in range(0, queries.shape[1], chunk)], dim=1).squeeze(-1)
