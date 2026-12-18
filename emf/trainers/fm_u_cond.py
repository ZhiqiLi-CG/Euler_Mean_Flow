import numpy as np
import torch

from .base import FlowTrainer, rk4_integrate


class FM_U_Cond(FlowTrainer):
    """Class-conditional u-prediction Euler Mean Flow (CFG is applied inside the model loss)."""

    def __init__(self, *args, num_classes=1000, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_classes = num_classes

    def sample_t_r_continuous(self, batch_size, device, num_steps=1000):
        if self.time_dist[0] == 'lognorm':
            P_std = self.time_dist[2]
            P_mean = self.time_dist[1]

            rnd_normal = np.random.randn(batch_size, 2).astype(np.float32)

            steps = 1.0 - 1.0 / (1.0 + np.exp(-(rnd_normal * P_std + P_mean)))  # sigmoid

            t_idx = np.minimum(steps[:, 0], steps[:, 1])   # (B,)
            r_idx = np.maximum(steps[:, 0], steps[:, 1])   # (B,)

            num_selected = int(self.flow_ratio * batch_size)
            indices = np.random.permutation(batch_size)[:num_selected]

            r_idx[indices] = t_idx[indices]

            t = torch.tensor(t_idx, device=device)
            r = torch.tensor(r_idx, device=device)
            return t, r
        return super().sample_t_r_continuous(batch_size, device, num_steps)

    def unpack_batch(self, batch):
        label = batch[1]
        batch = batch[0]
        return batch, label

    def compute_loss(self, model, xt, t, r, x1, noise, label, beta_weight):
        return model(xt, t.view(-1, 1), r.view(-1, 1), label, x1-noise, beta_weight=beta_weight, time_steps=self.time_steps, mean=self.mean)

    @torch.no_grad()
    def sample_fm(self, unwrapped_model, n_samples=1, x0=None):
        unwrapped_model.eval()
        if x0 is None:
            x0 = torch.randn(
                (n_samples, self.channel, self.img_size, self.img_size),
                device=self.device
            )

        labels = torch.arange(n_samples, device=self.device, dtype=torch.long)

        def ode_func(t_scalar, z):
            t_batch = torch.full((z.shape[0],), t_scalar, device=z.device)
            out = unwrapped_model.real_forward(z, t_batch, t_batch, labels)
            return out[0] if isinstance(out, (tuple, list)) else out

        z = rk4_integrate(ode_func, x0, self.T)
        return z.cpu()

    def one_step(self, model, x, labels):
        n = x.size(0)
        zero = torch.zeros(n, device=self.device)
        one = torch.ones(n, device=self.device)
        out = model.real_forward(x, zero, one, labels)
        y = out[0] if isinstance(out, (tuple, list)) else out
        return x + y

    @torch.no_grad()
    def sample_fm_mean(self, unwrapped_model, n_samples, x0=None):
        unwrapped_model.eval()
        if x0 is None:
            x0 = torch.randn(
                (n_samples, self.channel, self.img_size, self.img_size),
                device=self.device
            )
        labels = torch.arange(n_samples, device=self.device, dtype=torch.long)
        return self.one_step(unwrapped_model, x0, labels).cpu()

    def sample_labels(self, n):
        # uniformly random class labels for FID
        return torch.randint(0, self.num_classes, (n,), device=self.device, dtype=torch.long)
