"""Shared UV retention logits, hard samples and permanent pruning."""

import torch
from torch import nn
from torch.nn import functional as F


def sample_binary_mask(logits: torch.Tensor, *, training: bool, tau: float = 1.0) -> torch.Tensor:
    """Return a hard keep mask from two-class keep/drop logits."""
    if logits.ndim < 2 or logits.shape[-1] != 2:
        raise ValueError(f"mask logits must end in two classes, got {tuple(logits.shape)}")
    if tau <= 0:
        raise ValueError(f"mask temperature must be positive, got {tau}")
    if training:
        classes = F.gumbel_softmax(F.log_softmax(logits, dim=-1), tau=tau, hard=True, dim=-1)
        return classes[..., 0:1]
    return (logits.argmax(dim=-1, keepdim=True) == 0).to(logits.dtype)


def protect_non_uv_points(mask: torch.Tensor, point_has_uv: torch.Tensor) -> torch.Tensor:
    """Force non-UV points to stay present and block their UV-mask gradient."""
    point_has_uv = point_has_uv.to(device=mask.device, dtype=torch.bool)
    if mask.shape[-2] != point_has_uv.numel():
        raise ValueError(f"mask/point_has_uv mismatch: {mask.shape[-2]} vs {point_has_uv.numel()}")
    shape = (1,) * (mask.ndim - 2) + (point_has_uv.numel(), 1)
    uv_selector = point_has_uv.reshape(shape)
    return torch.where(uv_selector, mask, torch.ones_like(mask))


def squared_mask_loss(mask: torch.Tensor) -> torch.Tensor:
    """MaskGaussian's squared mean number-of-used-Gaussians penalty."""
    if mask.numel() == 0:
        return mask.sum() * 0.0
    return mask.mean().square()


def never_selected_prune_mask(samples: torch.Tensor, point_has_uv: torch.Tensor) -> torch.Tensor:
    """Select UV points that were absent in every stochastic mask sample."""
    if samples.ndim != 3 or samples.shape[-1] != 1:
        raise ValueError(f"mask samples must have shape [S,N,1], got {tuple(samples.shape)}")
    if samples.shape[0] <= 0:
        raise ValueError("at least one mask sample is required")
    point_has_uv = point_has_uv.to(device=samples.device, dtype=torch.bool)
    if samples.shape[1] != point_has_uv.numel():
        raise ValueError(f"samples/point_has_uv mismatch: {samples.shape[1]} vs {point_has_uv.numel()}")
    never_selected = samples.sum(dim=0).squeeze(-1) == 0
    return never_selected & point_has_uv


def sample_uv_map(texture, uv_coords):
    grid = (uv_coords * 2 - 1)[None, :, None, :]
    values = F.grid_sample(texture, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return values[0, :, :, 0].T.contiguous()


class GaussianMask(nn.Module):
    def __init__(self, size=512, tau=1.0):
        super().__init__()
        if size <= 0 or tau <= 0:
            raise ValueError("Mask resolution and temperature must be positive")
        logits = torch.empty(1, 2, size, size)
        logits[:, 0].fill_(10.0)
        logits[:, 1].fill_(1.0)
        self.mask_uv = nn.Parameter(logits)
        self.tau = tau

    def sample_mask_logits(self, uv_coords):
        return sample_uv_map(self.mask_uv, uv_coords)

    def forward(self, binding, training):
        logits = self.sample_mask_logits(binding.uv_coords)
        return protect_non_uv_points(
            sample_binary_mask(logits, training=training, tau=self.tau), binding.point_has_uv
        )

    def keep_probability(self, binding):
        """Return the deterministic retention probability for final pruning."""
        logits = self.sample_mask_logits(binding.uv_coords)
        probability = F.softmax(logits, dim=-1)[..., :1]
        return protect_non_uv_points(probability, binding.point_has_uv)

    @torch.no_grad()
    def prune_candidates(self, binding, sample_times=10):
        if sample_times <= 0:
            raise ValueError("At least one stochastic mask sample is required")
        logits = self.sample_mask_logits(binding.uv_coords)
        samples = sample_binary_mask(
            logits.unsqueeze(0).expand(sample_times, -1, -1), training=True, tau=self.tau
        )
        samples = protect_non_uv_points(samples, binding.point_has_uv)
        return never_selected_prune_mask(samples, binding.point_has_uv)
