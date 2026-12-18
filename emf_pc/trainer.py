"""x1-prediction Euler Mean Flow on point clouds: time sampling, training loop and samplers."""
import os

import numpy as np
import torch
from torchdiffeq import odeint
from tqdm import tqdm

from emf.utils import plot_loss_curve
from .visualize import visualize_pointcloud_batch


class FM_X1:
    def __init__(
        self, model, ema, accelerator, point_number=2048, dimension=3, T=1000,
        device='cpu', time_dist=['lognorm', -0.4, 1.0], flow_ratio=0.25, mean=False,
        use_continous_time=True, loss_acc_step=1,
    ):
        self.model = model
        self.ema = ema
        self.accelerator = accelerator
        self.loss_acc_step = loss_acc_step
        self.point_number = point_number
        self.dimension = dimension
        self.device = device
        self.time_dist = time_dist
        self.flow_ratio = flow_ratio
        self.mean = mean
        self.adaptive_s = 0.0
        self.time_steps = T
        self.T = T
        self.use_continous_time = use_continous_time

    def sample_t_r(self, batch_size, device, num_steps=1000):
        # t <= r on the grid {0, ..., num_steps} / num_steps
        steps = np.random.randint(0, num_steps + 1, size=(batch_size, 2), dtype=np.int32)
        t_idx = np.minimum(steps[:, 0], steps[:, 1])
        r_idx = np.maximum(steps[:, 0], steps[:, 1])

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
        # t <= r, uniform on [0, 1]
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

    def simulate(self, t, X, device):
        t = t.view(-1, 1, 1)
        noise = torch.normal(0, 1, size=X.shape).to(device)
        xt = t * X + (1-t) * noise
        return noise, xt

    def calculate_weight(self, t, r, s):
        lamb = 3.0/2
        delta_t = (r-t)
        beta = 1-s + lamb*s*(1 - delta_t)
        return beta

    def _save(self, path, optimizer, step):
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        torch.save({
            'model_state_dict': unwrapped_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': step,
            'ema_state_dict': self.ema.state_dict(),
        }, path)

    def train(
        self, train_loader, optimizer, epochs,
        scheduler=None, save_int=0, sample_int=0, save_path=None,
        validation_batch_size=50, start_step=0, latest_int=0,
    ):
        accelerator, loss_acc_step = self.accelerator, self.loss_acc_step
        tr_losses = []
        te_losses = []
        model = self.model
        device = self.device
        ii = start_step
        tr_loss, tr_loss_n = 0, 0
        tr_loss_mse = 0
        log_path = os.path.join(save_path, "training_log.txt")
        with tqdm(range(start_step, epochs), dynamic_ncols=True) as pbar:
            pbar.set_description("Training")
            for step in pbar:
                ii += 1
                batch = next(train_loader)
                model.train()
                with accelerator.accumulate(model):
                    catogery = batch['cate_idx']
                    batch = batch['train_points'].transpose(1, 2)
                    batch = batch.to(device)
                    batch_size = batch.shape[0]
                    if self.use_continous_time:
                        t, r = self.sample_t_r_continuous(batch_size, device, self.time_steps)
                    else:
                        t, r = self.sample_t_r(batch_size, device, self.time_steps)

                    beta_weight = self.calculate_weight(t, r, self.adaptive_s)
                    noise, xt = self.simulate(t, batch, device)
                    loss, mse_loss = model(xt, t.view(-1, 1), r.view(-1, 1), catogery, batch, beta_weight=beta_weight,
                                           time_steps=self.time_steps, mean=self.mean)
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
                if accelerator.is_main_process:
                    with open(log_path, "a") as f:
                        f.write(f"{ii} {ii//save_int} {optimizer.param_groups[0]['lr']} {loss.item():.6f}\n")
                accelerator.wait_for_everyone()

                if latest_int and ii % latest_int == 0 and accelerator.is_main_process:
                    # rolling checkpoint for resuming
                    self._save(os.path.join(save_path, 'latest.pt'), optimizer, ii)

                if (ii % (save_int*loss_acc_step) == 0):
                    if accelerator.is_main_process:
                        tr_loss /= tr_loss_n
                        tr_loss_mse /= tr_loss_n
                        tr_losses.append(tr_loss)
                        te_losses.append(tr_loss_mse)
                        tr_loss, tr_loss_n = 0.0, 0
                        tr_loss_mse = 0.0
                        plot_loss_curve(tr_losses, os.path.join(save_path, 'loss.pdf'))
                        plot_loss_curve(te_losses, os.path.join(save_path, 'loss_mse.pdf'))
                        unwrapped_model = accelerator.unwrap_model(model)
                        if (ii % (sample_int*loss_acc_step) == 0):
                            self._save(os.path.join(save_path, f'epoch_{ii}.pt'), optimizer, ii)
                        with torch.no_grad():
                            if (ii % (sample_int*loss_acc_step*5) == 0):
                                x0_preds = self.sample_fm(unwrapped_model, validation_batch_size, self.fix_x0)
                                visualize_pointcloud_batch(os.path.join(save_path, f"img_{ii}_no_ema.png"), x0_preds.transpose(1, 2), None, None, None)
                            x0_preds = self.sample_fm_mean(unwrapped_model, validation_batch_size, self.fix_x0)
                            visualize_pointcloud_batch(os.path.join(save_path, f"img_{ii}_no_ema_one.png"), x0_preds.transpose(1, 2), None, None, None)
                        self.ema.train(False)
                        unwrapped_model = accelerator.unwrap_model(model)
                        with torch.no_grad():
                            if (ii % (sample_int*loss_acc_step*5) == 0):
                                x0_preds = self.sample_fm(unwrapped_model, validation_batch_size, self.fix_x0)
                                visualize_pointcloud_batch(os.path.join(save_path, f"img_{ii}_ema.png"), x0_preds.transpose(1, 2), None, None, None)
                            x0_preds = self.sample_fm_mean(unwrapped_model, validation_batch_size, self.fix_x0)
                            visualize_pointcloud_batch(os.path.join(save_path, f"img_{ii}_ema_one.png"), x0_preds.transpose(1, 2), None, None, None)
                        self.ema.train(True)
                    accelerator.wait_for_everyone()

    @torch.no_grad()
    def sample_fm(self, unwrapped_model, n_samples=1, x0=None):
        """RK4 integration of the instantaneous velocity (x1(x, t, t) - x) / (1 - t) with T steps."""
        unwrapped_model.eval()
        t = torch.linspace(0, 1, self.T + 1, device=x0.device)

        def ode_func(t_scalar, z):
            t_batch = torch.full((z.shape[0],), t_scalar, device=z.device)
            out = unwrapped_model.real_forward(z, t_batch, t_batch)
            if isinstance(out, tuple) or isinstance(out, list):
                y = out[0]
            else:
                y = out
            return (y-z)/max(0.001, 1-t_scalar)
        with torch.no_grad():
            z_traj = odeint(ode_func, x0, t, method="rk4")  # [T, N, ...]
            z = z_traj[-1]
        return z.to("cpu")

    @torch.no_grad()
    def sample_fm_mean(self, unwrapped_model, n_samples, x0=None):
        """One-step generation x1 = f(x0, 0, 1)."""
        unwrapped_model.eval()
        x = x0
        n = x.size(0)
        with torch.no_grad():
            one = torch.ones(n, device=self.device)
            zero = torch.zeros(n, device=self.device)
            out = unwrapped_model.real_forward(x, zero, one)
            if isinstance(out, tuple) or isinstance(out, list):
                y = out[0]
            else:
                y = out
            x = y
        return x.to("cpu")
