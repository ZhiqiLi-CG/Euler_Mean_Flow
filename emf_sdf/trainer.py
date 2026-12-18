import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm, trange

from emf.utils import plot_loss_curve


class MeanflowFunctionalCondition:
    """Training loop, samplers and boundary-loss evaluation for SDF generation
    conditioned on 64 surface points (Functional Diffusion architecture).

    The noise function is a trilinear interpolation of a 64^3 Gaussian grid; the
    x1-prediction Euler Mean Flow loss lives in `NetworkCondition.forward`.
    """

    def __init__(
            self, model, ema, accelerator, all_category, device='cpu',
            time_dist=['uniform', None, None],
            flow_ratio=1.0, num_steps=1000, loss_acc_step=1,
        ):
        self.model = model
        self.ema = ema
        self.accelerator = accelerator
        self.all_category = all_category
        self.loss_acc_step = loss_acc_step
        self.device = device
        self.time_dist = time_dist
        self.flow_ratio = flow_ratio
        self.num_steps = num_steps
        self.M = 2048

    @torch.no_grad()
    def init(self, x_i, grid, queries, blocks=1):
        return F.grid_sample(grid, queries[:, :, None, None], align_corners=False).squeeze(-1).squeeze(-1).squeeze(1)

    def train(
            self, train_loader,
            optimizer, epochs,
            scheduler=None,
            save_int=0, output_obj_int=500, save_path=None, fix_val=None,
            start_step=0, sample_res=50,
        ):
        accelerator = self.accelerator
        loss_acc_step = self.loss_acc_step
        all_category = self.all_category
        tr_losses = []
        te_losses = []

        model = self.model
        device = self.device

        ii = start_step
        tr_loss, tr_loss_n = 0, 0
        tr_loss_mse = 0
        self.sample_B = len(all_category)
        self.sample_res = sample_res
        x = torch.linspace(-1, 1, self.sample_res)
        y = torch.linspace(-1, 1, self.sample_res)
        z = torch.linspace(-1, 1, self.sample_res)
        X, Y, Z = torch.meshgrid(x, y, z, indexing="ij")
        grid = torch.stack([X, Y, Z], dim=-1)
        coords = grid.reshape(-1, 3)
        sample_query_points = coords.unsqueeze(0).expand(self.sample_B, -1, -1).to(device)
        log_path = os.path.join(save_path, "training_log.txt")

        with tqdm(range(start_step, epochs), dynamic_ncols=True, disable=not accelerator.is_main_process) as pbar:
            pbar.set_description("Training")
            for step in pbar:
                ii += 1
                batch = next(train_loader)
                model.train()

                query_points, query_values, context_points, context_values, surface, categories = batch
                query_points = query_points.to(device, non_blocking=True)
                query_values = query_values.to(device, non_blocking=True)
                context_points = context_points.to(device, non_blocking=True)
                context_values = context_values.to(device, non_blocking=True)
                surface = surface.to(device, non_blocking=True)
                categories = categories.to(device, non_blocking=True)
                loss, mse_loss = model(
                    context_points, context_values, query_points, query_values, surface, categories, step, self.flow_ratio,
                    num_steps=self.num_steps,
                )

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

                if accelerator.is_main_process:
                    with open(log_path, "a") as f:
                        f.write(f"{step} {step//save_int} {optimizer.param_groups[0]['lr']} {loss.item():.6f}\n")
                accelerator.wait_for_everyone()
                tr_loss += loss.item()
                tr_loss_mse += mse_loss.item()
                tr_loss_n += 1
                if (ii % (save_int*loss_acc_step) == 0 or ii == 1):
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
                        save_dict = {
                            'model_state_dict': unwrapped_model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'epoch': ii,
                            'ema_state_dict': self.ema.state_dict(),
                        }
                        ckpt = os.path.join(save_path, f'epoch_{ii}.pt')
                        torch.save(save_dict, ckpt + ".tmp")
                        os.replace(ckpt + ".tmp", ckpt)

                        if (ii % (output_obj_int*loss_acc_step) == 0) and fix_val is not None:
                            # preview SDF grids (one validation shape per category), multi-step and one-step
                            obj_dir = os.path.join(save_path, f"sample_no_ema_{ii}")
                            os.makedirs(obj_dir, exist_ok=True)
                            query_sdf = self.sample(fix_val, unwrapped_model, sample_query_points, n_steps=64)
                            query_sdf = query_sdf.reshape(self.sample_B, self.sample_res, self.sample_res, self.sample_res)
                            np.save(os.path.join(obj_dir, "multi_step_sdf.npy"), query_sdf.detach().cpu().numpy())
                            query_sdf = self.sample(fix_val, unwrapped_model, sample_query_points, n_steps=1)
                            query_sdf = query_sdf.reshape(self.sample_B, self.sample_res, self.sample_res, self.sample_res)
                            np.save(os.path.join(obj_dir, "one_step_sdf.npy"), query_sdf.detach().cpu().numpy())
                    accelerator.wait_for_everyone()

    # ------------------------------------------------------------------ samplers
    def _one_step_features(self, model, B, categories, cond_point, device):
        zeros = torch.zeros(B, device=device)
        ones = torch.ones(B, device=device)
        context_points = torch.rand(B, 1024 * 48, 3, device=device) * 2 - 1
        x_i = torch.rand(B, self.M, 3, device=device) * 2 - 1
        s_i = torch.randn(B, 1, 64, 64, 64, device=device)
        context_sdf = self.init(x_i, s_i, context_points, blocks=2048)
        t_embeddings = model.map_noise(zeros)[:, None]
        r_embeddings = model.map_noise(ones)[:, None]
        cond = model.condition(categories)[:, None]
        x = model.forward_features(context_points, context_sdf[:, :, None],
                                   t_embeddings, r_embeddings, cond, cond_point)
        return x, t_embeddings, r_embeddings

    def _multi_step_features(self, model, B, categories, cond_point, device, n_steps, progress=False):
        t_steps = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
        context_points = torch.rand(B, 1024 * 48, 3, device=device) * 2 - 1
        x_i = torch.rand(B, self.M, 3, device=device) * 2 - 1
        s_i = torch.randn(B, 1, 64, 64, 64, device=device)
        context_sdf = self.init(x_i, s_i, context_points, blocks=2048)
        it = trange(n_steps, desc="Sampling") if progress else range(n_steps)
        for i in it:
            t_embeddings = model.map_noise(t_steps[i].expand(B))[:, None]
            r_embeddings = model.map_noise(t_steps[i].expand(B))[:, None]
            cond = model.condition(categories)[:, None]
            x = model.forward_features(context_points, context_sdf[:, :, None],
                                       t_embeddings, r_embeddings, cond, cond_point)
            context_d = model.decode(context_points, x, t_embeddings, r_embeddings).squeeze(-1)
            context_sdf = context_sdf + (context_d - context_sdf) * (t_steps[i + 1] - t_steps[i]) / (1 - t_steps[i])
        return x, t_embeddings, r_embeddings

    @torch.no_grad()
    def sample(self, fix_val, model, query_points, n_steps=64, max_batch=4):
        """SDF values at `query_points` for the shapes in `fix_val`, conditioned on 64 of
        their surface points; n_steps = 1 is the one-step sampler."""
        _, _, _, _, cond_point, categories = fix_val
        val_query_points = cond_point
        val_sum = 0.0
        val_n = 0
        model.eval()
        device = query_points.device
        origin_B = query_points.shape[0]
        results = []
        idx = torch.randint(0, cond_point.shape[1], (cond_point.shape[0], 64), device=cond_point.device)
        cond_point = torch.gather(cond_point, 1, idx.unsqueeze(-1).expand(-1, -1, 3)).to(cond_point.device)
        for start in range(0, origin_B, max_batch):
            end = min(start + max_batch, origin_B)
            B = end - start
            sub_query_points = query_points[start:end]
            sub_categories = categories[start:end]
            sub_cond_point = cond_point[start:end]
            sub_val_query_points = val_query_points[start:end]

            if n_steps == 1:
                x, t_embeddings, r_embeddings = self._one_step_features(model, B, sub_categories, sub_cond_point, device)
            else:
                x, t_embeddings, r_embeddings = self._multi_step_features(model, B, sub_categories, sub_cond_point, device, n_steps)
            query_d = model.decode(sub_query_points, x, t_embeddings, r_embeddings).squeeze(-1)
            results.append(query_d)
            val_query_d = model.decode(sub_val_query_points, x, t_embeddings, r_embeddings).squeeze(-1)
            diff = (val_query_d)**2
            val_sum += diff.sum().item()
            val_n += diff.shape[1] * diff.shape[0]
        print(f"validation ({n_steps} steps): boundary loss {val_sum/val_n} (rms {(val_sum/val_n)**0.5})")
        query_d_all = torch.cat(results, dim=0)
        return query_d_all

    def eval(self, val_batch, model, n_steps=64):
        """Boundary loss (squared SDF prediction at surface points) and Eikonal residual for one batch.
        Returns (sum of squared surface SDF values, number of points, sum of Eikonal residuals)."""
        query_points, _, _, _, cond_point, categories = val_batch
        val_sum = 0.0
        val_n = 0
        eikonal_loss_sum = 0.0
        model.eval()
        device = cond_point.device
        B = cond_point.shape[0]
        idx = torch.randint(0, cond_point.shape[1], (cond_point.shape[0], cond_point.shape[1]//30), device=cond_point.device)
        val_query_points = torch.gather(cond_point, 1, idx.unsqueeze(-1).expand(-1, -1, 3)).to(cond_point.device)
        idx = torch.randint(0, query_points.shape[1], (query_points.shape[0], cond_point.shape[1]//30), device=query_points.device)
        query_points = torch.gather(query_points, 1, idx.unsqueeze(-1).expand(-1, -1, 3)).to(cond_point.device)

        idx = torch.randint(0, cond_point.shape[1], (cond_point.shape[0], 64), device=cond_point.device)
        cond_point = torch.gather(cond_point, 1, idx.unsqueeze(-1).expand(-1, -1, 3)).to(cond_point.device)
        with torch.no_grad():
            if n_steps == 1:
                x, t_embeddings, r_embeddings = self._one_step_features(model, B, categories, cond_point, device)
            else:
                x, t_embeddings, r_embeddings = self._multi_step_features(model, B, categories, cond_point, device, n_steps)
            val_query_d = model.decode(val_query_points, x, t_embeddings, r_embeddings).squeeze(-1)
            diff = (val_query_d)**2
            val_sum += diff.sum().item()
        with torch.enable_grad():
            query_points.requires_grad_(True)
            query_val = model.decode(query_points, x, t_embeddings, r_embeddings).squeeze(-1)
            grad_outputs = torch.ones_like(query_val)
            grads = torch.autograd.grad(
                outputs=query_val,
                inputs=query_points,
                grad_outputs=grad_outputs,
                create_graph=False,
                retain_graph=False,
                only_inputs=True
            )[0]  # [B, N, 3]
            grad_norm = torch.linalg.norm(grads, dim=-1)
            eikonal_loss = ((grad_norm - 1.0) ** 2).sum().item()
            eikonal_loss_sum += eikonal_loss
        val_n += diff.shape[1]*diff.shape[0]
        return val_sum, val_n, eikonal_loss_sum

    @torch.no_grad()
    def sample_result(
        self, val_batch, model,
        categories_want, output_dir,
        grid_query_point, sample_res, base_ind, n_steps=64
    ):
        """Generate the SDF on a `sample_res`^3 grid for every shape of a validation batch and
        save, per shape, the grid, the 64 conditioning points and the full reference surface."""
        _, _, _, _, cond_point, categories = val_batch
        origin_cond_point = cond_point

        categories_set = set(categories.tolist())
        want_set = set(categories_want)
        if categories_set.isdisjoint(want_set):
            return base_ind
        model.eval()
        device = cond_point.device
        B = cond_point.shape[0]

        idx = torch.randint(0, cond_point.shape[1], (cond_point.shape[0], 64), device=cond_point.device)
        cond_point = torch.gather(cond_point, 1, idx.unsqueeze(-1).expand(-1, -1, 3)).to(cond_point.device)

        if n_steps == 1:
            x, t_embeddings, r_embeddings = self._one_step_features(model, B, categories, cond_point, device)
        else:
            x, t_embeddings, r_embeddings = self._multi_step_features(model, B, categories, cond_point, device, n_steps)
        val_query_d = model.decode(grid_query_point, x, t_embeddings, r_embeddings).squeeze(-1)

        os.makedirs(output_dir, exist_ok=True)
        val_query_d = val_query_d.detach().cpu()
        origin_cond_point_cpu = origin_cond_point.detach().cpu()
        cond_point_cpu = cond_point.detach().cpu()
        categories_cpu = categories.detach().cpu()
        all_ind = base_ind
        for jj in range(B):
            cat = int(categories_cpu[jj].item())
            if cat not in categories_want:
                continue
            all_ind += 1
            sdf_np = val_query_d[jj].numpy().reshape(sample_res, sample_res, sample_res)
            obj_dir = os.path.join(output_dir, f"cat_{cat:04d}")
            os.makedirs(obj_dir, exist_ok=True)
            np.save(os.path.join(obj_dir, f"sdf_{jj+base_ind:04d}.npy"), sdf_np)
            np.save(os.path.join(obj_dir, f"cond_points_{jj+base_ind:04d}.npy"), cond_point_cpu[jj].numpy())
            np.save(os.path.join(obj_dir, f"origin_cond_points_{jj+base_ind:04d}.npy"), origin_cond_point_cpu[jj].numpy())
        return all_ind
