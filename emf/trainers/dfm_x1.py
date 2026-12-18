import numpy as np
import torch

from .base import FlowTrainer, rk4_integrate
from ..utils import rescale_clamp


class DFM_X1(FlowTrainer):
    """x1-prediction Euler Mean Flow trainer for pixel-space models (JiT)."""

    def sample_time(self, batch_size, device):
        # discrete time steps k / num_steps, k in {0, ..., num_steps - 1}: t, r < 1
        num_steps = self.time_steps
        samples = np.random.randint(0, num_steps, size=(batch_size, 2), dtype=np.int32)
        t_np = np.minimum(samples[:, 0], samples[:, 1])
        r_np = np.maximum(samples[:, 0], samples[:, 1])
        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        half = num_selected // 2
        indices_r_eq_t = indices[:half]
        r_np[indices_r_eq_t] = t_np[indices_r_eq_t]
        indices_t_eq_r = indices[half:]
        t_np[indices_t_eq_r] = r_np[indices_t_eq_r]

        t = torch.tensor(t_np / num_steps, device=device, dtype=torch.float32)
        r = torch.tensor(r_np / num_steps, device=device, dtype=torch.float32)
        return t, r

    def compute_loss(self, model, xt, t, r, x1, noise, extra, beta_weight):
        return model(xt, t.view(-1, 1), r.view(-1, 1), x1, beta_weight=beta_weight, mean=self.mean, time_steps=self.time_steps)

    def to_image(self, x):
        return rescale_clamp(x)

    def to_image_batch(self, x):
        return rescale_clamp(x).to("cpu")

    @torch.no_grad()
    def sample_fm(self, unwrapped_model, n_samples=1, x0=None):
        """Integrate u = (x1_pred - x) / (1 - t) with RK4 over T steps."""
        unwrapped_model.eval()
        if (x0 is None):
            x0 = torch.randn((n_samples, self.channel, self.img_size, self.img_size), device=self.device)

        def ode_func(t_scalar, z):
            t_batch = torch.full((z.shape[0],), t_scalar, device=z.device)
            coef = 1/(1-t_scalar).clamp_min(5e-2)
            return (unwrapped_model.real_forward(z, t_batch, t_batch)-z)*coef

        z = rk4_integrate(ode_func, x0, self.T)
        return z.to("cpu")

    def one_step(self, model, x, labels=None):
        n = x.size(0)
        one = torch.ones(n, device=self.device)
        zero = torch.zeros(n, device=self.device)
        return model.real_forward(x, zero, one)

    @torch.no_grad()
    def sample_fm_mean(self, unwrapped_model, n_samples, x0=None):
        """One-step generation x_1 = x~_{0->1}(x_0)."""
        unwrapped_model.eval()
        if (x0 is None):
            x0 = torch.randn((n_samples, self.channel, self.img_size, self.img_size), device=self.device)
        x = self.one_step(unwrapped_model, x0)
        return x.to("cpu")


class FM_X1(DFM_X1):
    """Same trainer with continuous times t, r ~ U[0, 1] (flow-matching and MeanFlow baselines)."""

    def sample_time(self, batch_size, device):
        samples = np.random.rand(batch_size, 2).astype(np.float32)
        t_np = np.minimum(samples[:, 0], samples[:, 1])
        r_np = np.maximum(samples[:, 0], samples[:, 1])
        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        half = num_selected // 2
        indices_r_eq_t = indices[:half]
        r_np[indices_r_eq_t] = t_np[indices_r_eq_t]
        indices_t_eq_r = indices[half:]
        t_np[indices_t_eq_r] = r_np[indices_t_eq_r]

        t = torch.tensor(t_np, device=device)
        r = torch.tensor(r_np, device=device)
        return t, r
