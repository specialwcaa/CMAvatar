"""Full CMAvatar hyperparameters. Epochs count complete passes over training frames."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 15
    mask_until_epoch: int = 10
    gaussians_per_face: int = 8
    gaussian_mask_uv_size: int = 512
    gaussian_mask_tau: float = 1.0
    gaussian_mask_prune_samples: int = 10
    gaussian_mask_lr: float = 0.01
    lambda_gaussian_mask: float = 3e-4
    lambda_dssim: float = 0.2
    lambda_normal: float = 0.01
    lambda_tv_roughness: float = 0.02
    lambda_jaw_pose: float = 0.1
    warm_up_iter: int = 1500
    densify_from_iter: int = 1000
    densification_interval: int = 500
    opacity_reset_interval: int = 3000
    densify_grad_threshold: float = 3e-4
    percent_dense: float = 0.01
    position_lr_init: float = 5e-4
    position_lr_final: float = 5e-6
    opacity_lr: float = 0.05
    scaling_lr: float = 0.005
    rotation_lr: float = 0.001
    flame_scale_lr: float = 1e-5
    albedo_lr: float = 0.005
    roughness_lr: float = 0.005
    reflectance_lr: float = 0.005
    envmap_lr: float = 0.05
    smirk_lr: float = 5e-5
    triplane_lr: float = 5e-4
    shape_dirs_lr: float = 3e-7
    expression_dirs_lr: float = 2e-6
    pose_dirs_lr: float = 1e-6
    lbs_weights_lr: float = 2e-4
    shared_flame_lr_warmup: int = 500
    post_prune_lr_scale: float = 0.1

    def __post_init__(self):
        if not 0 < self.mask_until_epoch < self.epochs:
            raise ValueError("Training needs both mask learning and post-pruning fine-tuning.")

    def densify_until(self, frames):
        return min(self.epochs * frames - 500, max(1, int(0.8 * self.mask_until_epoch * frames)))


def field_config():
    return {
        "resolution": 128,
        "channels": 8,
        "hidden": 128,
        "response_bound": 0.8,
        "shape_bound": 0.1,
        "binding_bound": 2.0,
    }
