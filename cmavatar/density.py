"""Density control for surface-bound Gaussians. Keep Adam moments and bindings aligned."""

import torch
from torch import nn

from .geometry import build_rotation

ATTRIBUTES = ("xyz", "scaling", "rotation", "opacity", "albedo", "roughness", "reflectance")
DENSITY_STATS = ("xyz_gradient_accum", "denom", "max_radii2D")


class DensityControl:
    def reset_density_stats(self):
        self.xyz_gradient_accum = self._xyz.new_zeros(len(self._xyz), 1)
        self.denom = torch.zeros_like(self.xyz_gradient_accum)
        self.max_radii2D = self._xyz.new_zeros(len(self._xyz))

    @torch.no_grad()
    def _edit_rows(self, mode, selection=None, additions=None):
        """Change only point parameters. Shared networks and their optimizer state are untouched."""
        for group in self.optimizer.param_groups:
            name = group["name"]
            if name not in ATTRIBUTES or (mode == "reset" and name != "opacity"):
                continue
            old = group["params"][0]
            state = self.optimizer.state.pop(old, None)

            def resize(x, moment=False, key=name):
                if mode == "keep":
                    return x[selection]
                if mode == "append":
                    v = additions[key]
                    return torch.cat((x, torch.zeros_like(v) if moment else v))
                if mode == "reset":
                    p = x.sigmoid().clamp_max(0.0049)
                    return torch.zeros_like(x) if moment else torch.log(p / (1 - p))
                raise ValueError(mode)

            new = nn.Parameter(resize(old))
            group["params"][0] = new
            setattr(self, "_" + name, new)
            if state:
                for key in ("exp_avg", "exp_avg_sq"):
                    state[key] = resize(state[key], moment=True)
                self.optimizer.state[new] = state

    @torch.no_grad()
    def prune_points(self, remove):
        remove = remove.to(device=self.device, dtype=torch.bool).reshape(-1)
        if remove.shape != (len(self._xyz),):
            raise ValueError("Pruning mask length does not match Gaussian count")
        count = int(remove.sum())
        if not count or count == len(remove):
            return 0
        keep = ~remove
        self._edit_rows("keep", selection=keep)
        self.binding.keep(keep)
        for attr in DENSITY_STATS:
            setattr(self, attr, getattr(self, attr)[keep])
        return count

    @torch.no_grad()
    def _duplicate(self, selected, copies=1):
        count = int(selected.sum())
        if count == 0:
            return
        values = {name: getattr(self, "_" + name)[selected].repeat(copies, 1) for name in ATTRIBUTES}
        if copies > 1:
            scales = self._scaling.exp()[selected].repeat(copies, 1)
            stds = scales / 2
            samples = torch.normal(torch.zeros_like(stds), stds)
            rotations = build_rotation(self._rotation[selected]).repeat(copies, 1, 1)
            values["xyz"] = torch.bmm(rotations, samples.unsqueeze(-1)).squeeze(-1) + values["xyz"]
            values["scaling"] = torch.log(scales / (0.8 * copies))
        # A child keeps its parent's face, barycentric weights and canonical UV texel support.
        binding = self.binding.select(selected, copies)
        self._edit_rows("append", additions=values)
        self.binding.append(binding)
        self.reset_density_stats()
        if copies > 1:
            self.prune_points(torch.cat((selected, selected.new_zeros(count * copies))))

    @torch.no_grad()
    def densify_and_prune(self, step):
        cfg = self.cfg
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0
        size_limit = cfg.percent_dense * self.extent
        selected = (torch.norm(grads, dim=-1) >= cfg.densify_grad_threshold) & (
            self._scaling.exp().max(1).values <= size_limit
        )
        self._duplicate(selected)
        padded = self._xyz.new_zeros(len(self._xyz))
        padded[: len(grads)] = grads.flatten()
        selected = (padded >= cfg.densify_grad_threshold) & (
            self._scaling.exp().max(1).values > size_limit
        )
        self._duplicate(selected, 2)
        remove = (self._opacity.sigmoid() < 0.005).flatten()
        remove |= self.gaussian_mask.prune_candidates(self.binding, cfg.gaussian_mask_prune_samples)
        if step > cfg.opacity_reset_interval:
            remove |= (self.max_radii2D > 20) | (self._scaling.exp().max(1).values > self.extent)
        self.prune_points(remove)
        torch.cuda.empty_cache()

    @torch.no_grad()
    def update_density(self, step, result):
        visible = result["visibility_filter"]
        self.max_radii2D[visible] = torch.maximum(self.max_radii2D[visible], result["radii"][visible])
        self.xyz_gradient_accum[visible] += torch.norm(
            result["viewspace_points"].grad[visible, :2], dim=-1, keepdim=True
        )
        self.denom[visible] += 1
        if step > self.cfg.densify_from_iter and step % self.cfg.densification_interval == 0:
            self.densify_and_prune(step)
        if step % self.cfg.opacity_reset_interval == 0:
            self._edit_rows("reset")

    @torch.no_grad()
    def finalize_mask(self):
        probability = self.gaussian_mask.keep_probability(self.binding).flatten()
        remove = probability < 0.5
        if remove.all():
            remove[probability.argmax()] = False
        before = len(remove)
        self.prune_points(remove)
        for param in self.gaussian_mask.parameters():
            self.optimizer.state.pop(param, None)
        self.optimizer.param_groups = [
            g for g in self.optimizer.param_groups if g["name"] != "gaussian_mask_uv"
        ]
        self.gaussian_mask = None
        self.gate = None
        self.binding.validate(len(self.neutral))
        return {"before": before, "after": len(self._xyz), "pruned": before - len(self._xyz)}
