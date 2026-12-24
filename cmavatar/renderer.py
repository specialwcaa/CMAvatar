"""Deferred rendering adapted from HRAvatar and 3D Gaussian Splatting.
Copyright (c) 2025 Eastbean Zhang. All rights reserved.
Original work at https://github.com/graphdeco-inria/gaussian-splatting
"""

import math
from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=4)
def _camera_pixels(height, width, calibration, device):
    k = np.asarray(calibration, dtype=np.float32).reshape(3, 3)
    i, j = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32), indexing="xy"
    )
    xy1 = np.stack([i, j, np.ones_like(i)], axis=2)
    return torch.tensor(np.dot(xy1, np.linalg.inv(k).T), device=device)


def camera_rays(camera, device):
    height, width = camera.original_image.shape[-2:]
    pixels = _camera_pixels(height, width, tuple(camera.intrinsic_matrix.flatten().tolist()), device)
    r = camera.R.to(device).T.detach()
    t = camera.T.to(device)
    origin = (-r.T @ t.unsqueeze(-1)).flatten()
    rays = (pixels - t[None, None]).reshape(-1, 3) @ r - origin[None]
    return (rays / torch.norm(rays, dim=1, keepdim=True)).reshape(height, width, 3)


def render(camera, model, step=math.inf, *, view=None):
    """Drive the avatar with one frame. Optionally supply a different output camera."""
    from diff_gaussian_rasterization_c10 import (
        GaussianRasterizationSettings,
        GaussianRasterizer,
    )

    model.forward_tracked(camera)
    if view is None:
        view = camera
    device = model.device
    height, width = view.original_image.shape[-2:]
    center = view.camera_center.to(device)
    transform = view.world_view_transform.to(device)
    screen = torch.zeros_like(model._xyz, requires_grad=True) + 0
    if screen.requires_grad:
        screen.retain_grad()
    background = torch.zeros(10, device=device)
    settings = GaussianRasterizationSettings(
        image_height=height,
        image_width=width,
        tanfovx=math.tan(view.FoVx * 0.5),
        tanfovy=math.tan(view.FoVy * 0.5),
        bg=background,
        scale_modifier=1.0,
        viewmatrix=transform,
        projmatrix=view.full_proj_transform.to(device),
        sh_degree=0,
        campos=center,
        prefiltered=False,
        debug=False,
    )
    kwargs = {}
    if model.gate is not None:
        from diff_gaussian_rasterization_c10_mask import (
            GaussianRasterizer as MaskRasterizer,
        )

        rasterizer = MaskRasterizer(raster_settings=settings)
        kwargs["masks"] = model.gate
    else:
        rasterizer = GaussianRasterizer(raster_settings=settings)
    xyz = model.deform_xyz * model.flame_scale
    scales = model._scaling.exp() * model.flame_scale
    rotations = model.rotation()
    normals = model.normals(center, scales)
    albedo, roughness, reflectance = model.materials()
    ones = torch.ones_like(xyz[:, :1])
    depth = (transform.T @ torch.cat([xyz, ones], dim=-1).unsqueeze(-1))[:, 2:3, 0]
    # Each of the ten channels is accumulated with the same visibility weights.
    attributes = torch.cat([albedo, normals, roughness, reflectance, ones, depth], dim=-1)
    maps, radii = rasterizer(
        means3D=xyz,
        means2D=screen,
        shs=None,
        colors_precomp=attributes,
        opacities=model._opacity.sigmoid(),
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None,
        **kwargs,
    )
    albedo, normal, roughness, reflectance, alpha, depth = maps.split([3, 3, 1, 1, 1, 1], dim=0)
    if step == math.inf or step > model.cfg.warm_up_iter:
        n = normal.permute(1, 2, 0)
        n = n / (torch.norm(n, dim=-1, keepdim=True) + 1e-6)
        color = model.envmap.shading(
            albedo, roughness, reflectance, n, -camera_rays(view, device), alpha, background[:3]
        )
    else:
        color = albedo
    # Avoid division by zero on background pixels during backpropagation.
    occupied = alpha > 0
    denom = torch.where(occupied, alpha, torch.ones_like(alpha))
    depth = torch.where(occupied, depth / denom, torch.zeros_like(depth))
    return {
        "render": color,
        "albedo": albedo,
        "roughness": roughness,
        "alpha": alpha,
        "normal": normal,
        "depth": torch.nan_to_num(depth, 0, 0),
        "viewspace_points": screen,
        "visibility_filter": radii > 0,
        "radii": radii,
    }
