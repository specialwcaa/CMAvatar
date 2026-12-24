"""Deferred shading adapted from HRAvatar, using external nvdiffrec render utilities."""

import numpy as np
import nvdiffrast.torch as dr
import torch

from .resources import hravatar_module, hravatar_root

ru = hravatar_module("renderutils", "net_modules/NVDIFFREC/renderutils")


def fresnel(cosine, roughness, reflectance):

    exponent = ((-5.55473) * cosine - 6.98316) * cosine
    return reflectance + (torch.max((1.0 - roughness), reflectance) - reflectance) * pow(2, exponent)


class EnvironmentMap(torch.nn.Module):
    def __init__(self, diffuse_dim, specular_dim, max_mipmap_level=4, device="cuda:0"):
        super().__init__()
        self.diffuse_dim = int(diffuse_dim)
        self.specular_dim = int(specular_dim)
        self.diffuse_map = torch.nn.Parameter(
            torch.ones((6, self.diffuse_dim, self.diffuse_dim, 3), device=device) * 0.5,
            requires_grad=True,
        )
        self.specular_map = torch.nn.Parameter(
            torch.ones((6, self.specular_dim, self.specular_dim, 3), device=device) * 0.5,
            requires_grad=True,
        )
        self.update()

        self._FG_LUT = torch.as_tensor(
            np.fromfile(
                hravatar_root() / "net_modules/NVDIFFREC/irrmaps/bsdf_256_256.bin", dtype=np.float32
            ).reshape(1, 256, 256, 2),
            dtype=torch.float32,
            device=device,
        )
        self._FG_LUT.requires_grad = False
        self.activation = torch.nn.Sigmoid()
        self.max_mipmap_level = max_mipmap_level

    def update(self):
        self.diffuse = ru.diffuse_cubemap(self.diffuse_map)
        self.specular = ru.specular_cubemap(self.specular_map, 1.0)

    def shading(self, albedo, roughness, reflectance, normal, viewdir, alpha, bgcolor):
        """Shade the material maps using outgoing view directions in world space."""

        NoV = torch.sum(normal * viewdir, dim=-1, keepdim=True).clamp_(1e-6, 1)
        NoV = NoV.detach()
        refldir = 2 * normal * NoV - viewdir
        F = fresnel(NoV, roughness[0, ..., None], reflectance[0, ..., None])
        kS = F[None, :, :, 0]

        irradiance = dr.texture(
            self.diffuse[None, ...],
            normal[None].contiguous(),
            filter_mode="linear",
            boundary_mode="cube",
        )[0].permute(2, 0, 1)
        spec = dr.texture(
            self.specular[None, ...],
            refldir[None].contiguous(),
            mip_level_bias=roughness * self.max_mipmap_level,
            filter_mode="linear-mipmap-linear",
            max_mip_level=self.max_mipmap_level,
            boundary_mode="cube",
        )[0].permute(2, 0, 1)

        irradiance, spec = self.activation(irradiance), self.activation(spec)

        fg_uv = torch.cat((NoV, roughness[0, ..., None]), dim=-1)
        envBRDF = dr.texture(self._FG_LUT, fg_uv[None], filter_mode="linear", boundary_mode="clamp")

        diffuse = irradiance * albedo
        spec_int = kS * envBRDF[..., 0] + envBRDF[..., 1]
        specular = spec * spec_int
        return (diffuse + specular) * alpha + bgcolor[:, None, None] * (1 - alpha)
