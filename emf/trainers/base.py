import os

import numpy as np
import torch
from torchdiffeq import odeint
from torchvision.utils import save_image
from tqdm import tqdm

from ..utils import save_image_row, rescale_minmax, plot_loss_curve, decode_latents_general


class FlowTrainer:
    """Training / sampling loop shared by the image experiments.

    Linear path x_t = t * x_1 + (1 - t) * x_0 with x_0 ~ N(0, I) (t = 0 is noise,
    t = 1 is data).  The loss itself lives in the model's ``forward``; this class
    samples (t, r), builds x_t, steps the optimiser / EMA, writes checkpoints and
    preview images, and implements the samplers.
    """

    def __init__(
        self, model, ema, accelerator, img_size=256, T=1000,
        device='cpu', time_dist=['lognorm', -0.4, 1.0], flow_ratio=0.25, mean=False,
        decoder=None, decoder_scale=1.0, channel=3, use_continous_time=True,
        time_steps=1000, loss_acc_step=1,
    ):
        self.model = model
        self.ema = ema
        self.accelerator = accelerator
        self.loss_acc_step = loss_acc_step
        self.img_size = img_size
        self.T = T
        self.device = device
        self.time_dist = time_dist
        self.flow_ratio = flow_ratio
        self.mean = mean
        self.decoder = decoder
        self.adaptive_s = 0.0
        self.decoder_scale = decoder_scale
        self.channel = channel
        self.time_steps = time_steps          # Delta t = 1 / time_steps
        self.use_continous_time = use_continous_time
        self.fix_x0 = None
        self.max_bad_steps = 200              # consecutive non-finite losses before going back to a checkpoint

    # ------------------------------------------------------------------ time sampler
    def sample_t_r(self, batch_size, device, num_steps=1000):
        """Discrete time steps k / num_steps, k in {0, ..., num_steps}."""
        steps = np.random.randint(0, num_steps + 1, size=(batch_size, 2), dtype=np.int32)

        t_idx = np.minimum(steps[:, 0], steps[:, 1])
        r_idx = np.maximum(steps[:, 0], steps[:, 1])

        # a fraction `flow_ratio` of the batch gets r = t
        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        half = num_selected // 2

        indices_r_eq_t = indices[:half]
        r_idx[indices_r_eq_t] = t_idx[indices_r_eq_t]

        indices_t_eq_r = indices[half:]
        t_idx[indices_t_eq_r] = r_idx[indices_t_eq_r]

        t = torch.tensor(t_idx / num_steps, device=device, dtype=torch.float32)
        r = torch.tensor(r_idx / num_steps, device=device, dtype=torch.float32)

        return t, r

    def sample_t_r_continuous(self, batch_size, device, num_steps=1000):
        """t, r ~ U[0, 1], sorted so that t <= r."""
        steps = np.random.rand(batch_size, 2).astype(np.float32)

        t_idx = np.minimum(steps[:, 0], steps[:, 1])
        r_idx = np.maximum(steps[:, 0], steps[:, 1])

        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        half = num_selected // 2

        indices_r_eq_t = indices[:half]
        r_idx[indices_r_eq_t] = t_idx[indices_r_eq_t]

        indices_t_eq_r = indices[half:]
        t_idx[indices_t_eq_r] = r_idx[indices_t_eq_r]

        t = torch.tensor(t_idx, device=device)
        r = torch.tensor(r_idx, device=device)
        return t, r

    def sample_time(self, batch_size, device):
        if self.use_continous_time:
            return self.sample_t_r_continuous(batch_size, device, self.time_steps)
        return self.sample_t_r(batch_size, device, self.time_steps)

    def simulate(self, t, X, device):
        t = t.view(-1, 1, 1, 1)
        noise = torch.normal(0, 1, size=X.shape).to(device)
        xt = t * X + (1-t) * noise
        return noise, xt

    def calculate_weight(self, t, r, s):
        # beta(dt, s) = 1 - s + lambda * s * (1 - dt);  s = 0 gives beta = 1
        lamb = 3.0/2
        delta_t = (r-t)
        beta = 1-s + lamb*s*(1 - delta_t)
        return beta

    # ------------------------------------------------------------------ hooks
    def unpack_batch(self, batch):
        """-> (x1, extra) where extra is passed on to `compute_loss`."""
        if isinstance(batch, (list, tuple)) and len(batch) >= 1:
            batch = batch[0]
        return batch, None

    def compute_loss(self, model, xt, t, r, x1, noise, extra, beta_weight):
        raise NotImplementedError

    def to_image(self, x):
        """Sampler output -> image tensor in [0, 1] on the CPU."""
        if self.decoder is None:
            return rescale_minmax(x)
        latents = x/self.decoder_scale
        imgs = decode_latents_general(self.decoder, latents, return_type="tensor")
        return imgs.to("cpu")

    def sample_fm(self, unwrapped_model, n_samples=1, x0=None):
        raise NotImplementedError

    def sample_fm_mean(self, unwrapped_model, n_samples, x0=None):
        raise NotImplementedError

    # ------------------------------------------------------------------ training
    def train(
        self, train_loader, optimizer, epochs,
        scheduler=None, save_int=0, sample_int=0, save_path=None,
        validation_batch_size=50, start_step=0, latest_int=0,
    ):
        accelerator = self.accelerator
        loss_acc_step = self.loss_acc_step

        tr_losses = []
        te_losses = []

        model = self.model
        device = self.device

        ii = start_step
        tr_loss, tr_loss_n = 0, 0
        tr_loss_mse = 0
        bad_steps = 0
        log_path = os.path.join(save_path, "training_log.txt")

        with tqdm(range(start_step, epochs), dynamic_ncols=True, disable=not accelerator.is_main_process) as pbar:
            pbar.set_description("Training")
            for step in pbar:
                ii += 1
                batch = next(train_loader)
                model.train()
                with accelerator.accumulate(model):
                    batch, extra = self.unpack_batch(batch)
                    assert self.img_size == batch.shape[2] and self.img_size == batch.shape[3], "image size in the dataset should match the config"
                    assert self.channel == batch.shape[1], "channel size in the dataset should match the config"

                    batch = batch.to(device)
                    batch_size = batch.shape[0]
                    t, r = self.sample_time(batch_size, device)
                    beta_weight = self.calculate_weight(t, r, self.adaptive_s)
                    noise, xt = self.simulate(t, batch, device)
                    loss, mse_loss = self.compute_loss(model, xt, t, r, batch, noise, extra, beta_weight)
                    finite = torch.isfinite(loss.detach()).float()
                    if accelerator.num_processes > 1:
                        finite = accelerator.reduce(finite, reduction="mean")
                    finite = finite.item() == 1.0
                    if finite:
                        accelerator.backward(loss)
                        if accelerator.sync_gradients:
                            accelerator.clip_grad_norm_(
                                model.parameters(),
                                max_norm=1.0
                            )
                            optimizer.step()
                            self.ema.update_ema()
                            optimizer.zero_grad()
                            if scheduler: scheduler.step()
                        tr_loss += loss.item()
                        tr_loss_mse += mse_loss.item()
                        tr_loss_n += 1
                        bad_steps = 0
                    else:
                        # half precision can overflow in the forward pass: drop this batch, keep weights and EMA
                        optimizer.zero_grad()
                        bad_steps += 1
                if accelerator.is_main_process:
                    with open(log_path, "a") as f:
                        f.write(f"{ii} {ii//save_int} {optimizer.param_groups[0]['lr']} {loss.item():.6f}\n")
                accelerator.wait_for_everyone()

                if bad_steps >= self.max_bad_steps or ((ii % save_int == 0 or (latest_int and ii % latest_int == 0)) and not self.weights_finite()):
                    # go back to the newest checkpoint (checkpoints are only written from finite weights)
                    return "rollback"

                if latest_int and ii % latest_int == 0 and accelerator.is_main_process:
                    # rolling checkpoint for resuming
                    self._save(os.path.join(save_path, 'latest.pt'), optimizer, ii)

                if (ii % (save_int*loss_acc_step) == 0):
                    if accelerator.is_main_process:
                        tr_loss /= max(tr_loss_n, 1)
                        tr_loss_mse /= max(tr_loss_n, 1)
                        tr_losses.append(tr_loss)
                        te_losses.append(tr_loss_mse)
                        tr_loss, tr_loss_n = 0.0, 0
                        tr_loss_mse = 0.0
                        plot_loss_curve(tr_losses, os.path.join(save_path, 'loss.pdf'))
                        plot_loss_curve(te_losses, os.path.join(save_path, 'loss_mse.pdf'))

                        unwrapped_model = accelerator.unwrap_model(model)
                        if (ii % (sample_int*loss_acc_step) == 0):
                            self._save(os.path.join(save_path, f'epoch_{ii}.pt'), optimizer, ii)

                        # previews with the raw weights ...
                        with torch.no_grad():
                            if (ii % (sample_int*loss_acc_step) == 0):
                                x0_preds = self.sample_fm(unwrapped_model, validation_batch_size, self.fix_x0)
                                save_image_row(self.to_image(x0_preds), os.path.join(save_path, f"img_{ii}_no_ema.png"))

                            x0_preds = self.sample_fm_mean(unwrapped_model, validation_batch_size, self.fix_x0)
                            save_image_row(self.to_image(x0_preds), os.path.join(save_path, f"img_{ii}_no_ema_one.png"))

                        # ... and with the EMA weights
                        self.ema.train(False)
                        unwrapped_model = accelerator.unwrap_model(model)

                        with torch.no_grad():
                            if (ii % (sample_int*loss_acc_step) == 0):
                                x0_preds = self.sample_fm(unwrapped_model, validation_batch_size, self.fix_x0)
                                save_image_row(self.to_image(x0_preds), os.path.join(save_path, f"img_{ii}_ema.png"))

                            x0_preds = self.sample_fm_mean(unwrapped_model, validation_batch_size, self.fix_x0)
                            save_image_row(self.to_image(x0_preds), os.path.join(save_path, f"img_{ii}_ema_one.png"))

                        self.ema.train(True)
                    accelerator.wait_for_everyone()

    def weights_finite(self):
        model = self.accelerator.unwrap_model(self.model)
        return all(torch.isfinite(p).all().item() for p in model.parameters()) and \
            all(torch.isfinite(p).all().item() for p in self.ema.shadow_params)

    def _save(self, path, optimizer, ii):
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        save_dict = {
            'model_state_dict': unwrapped_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': ii,
            'ema_state_dict': self.ema.state_dict(),
        }
        if self.accelerator.scaler is not None:
            save_dict['scaler_state_dict'] = self.accelerator.scaler.state_dict()
        tmp = path + ".tmp"
        torch.save(save_dict, tmp)
        os.replace(tmp, path)

    # ------------------------------------------------------------------ generation for FID
    def sample_labels(self, n):
        return None

    @torch.no_grad()
    def generate_images(self, save_dir="generated", total_images=50000, batch_size=64, start_index=0):
        """One-step generation of `total_images` PNG files (call after `ema.train(False)`
        to sample with the EMA weights)."""
        model = self.accelerator.unwrap_model(self.model)

        os.makedirs(save_dir, exist_ok=True)
        model.eval()

        generated = 0
        idx = start_index

        while generated < total_images:
            current_bs = min(batch_size, total_images - generated)
            xt = torch.randn((current_bs, self.channel, self.img_size, self.img_size), device=self.device)
            x0 = self.one_step(model, xt, self.sample_labels(current_bs))
            imgs = self.to_image_batch(x0)

            for i in range(current_bs):
                save_image(imgs[i], os.path.join(save_dir, f"{idx:06d}.png"))
                idx += 1
            generated += current_bs
            print(f"Generated {generated}/{total_images}", flush=True)

    def to_image_batch(self, x):
        latents = x/self.decoder_scale
        imgs = decode_latents_general(self.decoder, latents, return_type="tensor")
        return imgs.to("cpu")


def rk4_integrate(ode_func, x0, T):
    t = torch.linspace(0, 1, T + 1, device=x0.device)
    with torch.no_grad():
        z_traj = odeint(ode_func, x0, t, method="rk4")  # [T, N, ...]
        z = z_traj[-1]
    return z
