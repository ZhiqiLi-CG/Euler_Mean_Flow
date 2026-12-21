import torch

from .base import FlowTrainer, rk4_integrate


class FM_U(FlowTrainer):
    """u-prediction (average velocity) trainer for unconditional latent models:
    Euler Mean Flow, its auxiliary-branch variant and the MeanFlow (JVP) baseline."""

    def compute_loss(self, model, xt, t, r, x1, noise, extra, beta_weight):
        return model(xt, t.view(-1, 1), r.view(-1, 1), x1-noise, beta_weight=beta_weight, time_steps=self.time_steps, mean=self.mean)

    @torch.no_grad()
    def sample_fm(self, unwrapped_model, n_samples=1, x0=None):
        """Integrate the instantaneous velocity u_{t->t} with RK4 over T steps."""
        unwrapped_model.eval()
        if (x0 is None):
            x0 = torch.randn((n_samples, self.channel, self.img_size, self.img_size), device=self.device)

        def ode_func(t_scalar, z):
            t_batch = torch.full((z.shape[0],), t_scalar, device=z.device)
            out = unwrapped_model.real_forward(z, t_batch, t_batch)
            if isinstance(out, tuple) or isinstance(out, list):
                y = out[0]
            else:
                y = out
            return y

        z = rk4_integrate(ode_func, x0, self.T)
        return z.to("cpu")

    def one_step(self, model, x, labels=None):
        n = x.size(0)
        one = torch.ones(n, device=self.device)
        zero = torch.zeros(n, device=self.device)
        out = model.real_forward(x, zero, one)
        if isinstance(out, tuple) or isinstance(out, list):
            y = out[0]
        else:
            y = out
        return y + x

    @torch.no_grad()
    def sample_fm_mean(self, unwrapped_model, n_samples, x0=None):
        """One-step generation x_1 = x_0 + u_{0->1}(x_0)."""
        unwrapped_model.eval()
        if (x0 is None):
            x0 = torch.randn((n_samples, self.channel, self.img_size, self.img_size), device=self.device)
        x = self.one_step(unwrapped_model, x0)
        return x.to("cpu")
