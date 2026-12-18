"""Training speed and GPU memory of one experiment (cf. Table 5 of the paper):

    python tools/benchmark.py --config configs/<experiment>.yaml [--steps 200] [--warmup 20]

Reports the mean time per training iteration, the peak GPU memory during an iteration and the
"fixed" memory held between iterations (weights, optimiser state, EMA).
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from emf.config import load_config
from emf.runner import build, cycle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    assert cfg.get("task", "image") == "image"
    parts = build(cfg)
    accelerator, model, optimizer, trainer = parts["accelerator"], parts["model"], parts["optimizer"], parts["trainer"]
    loader = cycle(parts["dataloader"])
    device = accelerator.device
    times, fixed, peak = [], [], []
    for i in range(args.warmup + args.steps):
        batch = next(loader)
        model.train()
        torch.cuda.synchronize()
        fixed.append(torch.cuda.memory_allocated())
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with accelerator.accumulate(model):
            batch, extra = trainer.unpack_batch(batch)
            batch = batch.to(device)
            t, r = trainer.sample_time(batch.shape[0], device)
            beta_weight = trainer.calculate_weight(t, r, trainer.adaptive_s)
            noise, xt = trainer.simulate(t, batch, device)
            loss, mse_loss = trainer.compute_loss(model, xt, t, r, batch, noise, extra, beta_weight)
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            trainer.ema.update_ema()
            optimizer.zero_grad()
            loss.item()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        peak.append(torch.cuda.max_memory_allocated())
    times, fixed, peak = times[args.warmup:], fixed[args.warmup:], peak[args.warmup:]
    gb = 1024 ** 3
    print(f"config: {args.config}  batch size: {cfg['data']['batch_size']}  precision: {cfg.get('mixed_precision')}  "
          f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"speed / iter: {1000 * sum(times) / len(times):.1f} ms   peak memory: {max(peak) / gb:.2f} GB   "
          f"fixed memory: {sum(fixed) / len(fixed) / gb:.2f} GB   (last loss {loss.item():.4f})")


if __name__ == "__main__":
    main()
