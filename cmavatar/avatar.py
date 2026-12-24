"""A CMAvatar subject with SplatBlend motion and explicit material attributes."""

from pathlib import Path

import numpy as np
import torch
from roma import quat_product, quat_wxyz_to_xyzw, quat_xyzw_to_wxyz
from torch import nn
from torch.nn import functional as F

from .binding import SurfaceBinding
from .config import field_config
from .density import ATTRIBUTES, DENSITY_STATS, DensityControl
from .flame import batch_rigid_transform, batch_rodrigues, blend_shapes, load_flame_mesh
from .geometry import build_rotation
from .mask import GaussianMask
from .smirk import SMIRK
from .splatblend import (
    SharedFlameField,
    SharedFlameTables,
    frames,
    matvec,
    prepare_face_frames,
    shared_flame_transport,
)

MESH_KEYS = (
    "v_template",
    "expression_dirs",
    "pose_dirs",
    "lbs_weights",
    "triangles",
    "parents",
    "l_eyelid",
    "r_eyelid",
)
SHARED_RATES = {
    "shared_shape_dirs": ("shape_dirs", "shape_dirs_lr"),
    "shared_expression_dirs": ("expression_dirs", "expression_dirs_lr"),
    "shared_pose_dirs": ("pose_dirs", "pose_dirs_lr"),
    "shared_skinning_logits": ("skinning_logits", "lbs_weights_lr"),
}


def cpu_dict(tensors):
    return {k: v.detach().cpu() for k, v in tensors.items()}


def sample_surface(mesh, count):
    """Initialize one fixed barycentric binding per Gaussian, before applying identity shape."""
    faces = mesh["triangles"]
    weights = torch.rand(len(faces), count, 3)
    # Preserve the training random stream for the network initialization. The
    # surface sampler also drew a zero-amplitude normal offset and initial RGB.
    torch.rand(len(faces), count, 1)
    weights = weights / weights.sum(dim=2, keepdim=True)
    triangles = mesh["v_template"][faces]
    points = (weights @ triangles).reshape(-1, 3)
    torch.rand(len(points), 3)
    edges = triangles[:, [0, 0, 1]] - triangles[:, [1, 2, 2]]
    extent = edges.norm(dim=-1).mean() * 4.0
    return points, torch.arange(len(faces)).repeat_interleave(count), weights.reshape(-1, 3), extent


class CMAvatar(DensityControl):
    def __init__(self, assets, pretrained=False):
        from .lighting import EnvironmentMap

        self.device = torch.device("cuda:0")
        self.assets = Path(assets)
        self.flame_params_net = SMIRK(
            self.assets / "smirk/pretrained_models/SMIRK_em1.pt" if pretrained else None
        ).to(self.device)
        self.envmap = EnvironmentMap(16, 32, 3, device=self.device)
        self.material_limits = {
            "max_roughness": 1.0,
            "min_roughness": 0.5,
            "max_reflectance": 0.15,
            "min_reflectance": 0.04,
        }
        self.gaussian_mask = None
        self.gate = None
        self.evaluating = False

    def _set_mesh(self, mesh, neutral=None, joints=None):
        dev = self.device
        self.mesh = {k: mesh[k].to(dev).detach() for k in MESH_KEYS}
        self.mesh["triangles"] = self.mesh["triangles"].long()
        self.mesh["lbs_weights"] = self.mesh["lbs_weights"][:, :5].contiguous()
        if neutral is None:
            self.neutral = (
                self.mesh["v_template"] + blend_shapes(self.identity, mesh["shape_dirs"].to(dev))
            )[0]
            self.joints = (mesh["J_regressor"].to(dev) @ self.neutral)[None]
        else:
            self.neutral = neutral.to(dev)
            self.joints = joints.to(dev)
        self.neutral_frame, self.neutral_valid = frames(self.neutral, self.mesh["triangles"])
        self.eye3 = torch.eye(3, device=dev)
        self.eyelids = []
        for k in ("l_eyelid", "r_eyelid"):
            direction = torch.zeros_like(self.neutral)
            direction[: self.mesh[k].shape[1]] = self.mesh[k][0]
            self.eyelids.append(direction)
        prepare_face_frames(self)

    @classmethod
    def initialize(cls, assets, identity, offset, cfg, train_frames):
        from simple_knn._C import distCUDA2

        self = cls(assets, pretrained=True)
        self.cfg = cfg
        self.train_frames = train_frames
        self.identity = identity.detach().to(self.device)
        self.static_offset = torch.as_tensor(offset).cpu().clone()
        mesh = load_flame_mesh(self.assets, self.static_offset)
        self._set_mesh(mesh)
        points, face_id, bary, self.extent = sample_surface(mesh, cfg.gaussians_per_face)
        self.binding = SurfaceBinding(self.mesh["triangles"], face_id, bary)
        self.binding.attach_uv(self.assets / "flame_model/head_template.obj")
        self.gaussian_mask = GaussianMask(cfg.gaussian_mask_uv_size, cfg.gaussian_mask_tau).to(
            self.device
        )
        points = points.to(self.device)
        n = len(points)
        dist_squared = distCUDA2(points).clamp_min(1e-7)
        self._scaling = nn.Parameter(torch.log(dist_squared.sqrt())[:, None].repeat(1, 3) - 1.0)
        rot = points.new_zeros(n, 4)
        rot[:, 0] = 1
        self._rotation = nn.Parameter(rot)
        alpha = points.new_full((n, 1), 0.1)
        self._opacity = nn.Parameter(torch.log(alpha / (1 - alpha)))
        self._roughness = nn.Parameter(torch.logit(points.new_full((n, 1), 0.9)))
        self._reflectance = nn.Parameter(torch.logit(points.new_full((n, 1), 0.04)))
        self._albedo = nn.Parameter(points.new_zeros(n, 3))
        self.flame_scale = nn.Parameter(points.new_tensor(4.0))
        points.add_(
            self.binding.interpolate(self.neutral) - self.binding.interpolate(self.mesh["v_template"])
        )
        self._xyz = nn.Parameter(points)
        self.field_config = field_config()
        self.field = SharedFlameField(self._xyz, self.field_config)
        self.shared_flame = SharedFlameTables(
            {**self.mesh, "shape_dirs": mesh["shape_dirs"].to(self.device)}
        )
        self.reset_density_stats()
        self.setup_optimizer()
        return self

    @property
    def face_id(self):
        return self.binding.face_id

    @property
    def bary(self):
        return self.binding.bary_coords

    @property
    def count(self):
        return len(self._xyz)

    def setup_optimizer(self):
        cfg = self.cfg
        enc = self.flame_params_net.expression_encoder
        params = []

        def add(name, tensors, rate):
            params.append({"name": name, "params": list(tensors), "lr": rate, "initial_rate": rate})

        add("xyz", [self._xyz], cfg.position_lr_init * self.extent)
        add("opacity", [self._opacity], cfg.opacity_lr)
        add("scaling", [self._scaling], cfg.scaling_lr)
        add("rotation", [self._rotation], cfg.rotation_lr)
        add("flame_scale", [self.flame_scale], cfg.flame_scale_lr)
        add("albedo", [self._albedo], cfg.albedo_lr)
        add("roughness", [self._roughness], cfg.roughness_lr)
        add("reflectance", [self._reflectance], cfg.reflectance_lr)
        add("Envmap", self.envmap.parameters(), cfg.envmap_lr)
        add("flame_params_net_smirk_encoder", enc.encoder.parameters(), cfg.smirk_lr)
        add("flame_params_net_smirk_decoder", enc.expression_layers.parameters(), cfg.smirk_lr)
        add("motion_planes", self.field.planes.parameters(), cfg.triplane_lr)
        add("motion_mlp", self.field.mlp.parameters(), cfg.triplane_lr)
        add(
            "flame_response_heads",
            list(self.field.attachment_head.parameters()) + list(self.field.response_head.parameters()),
            cfg.triplane_lr,
        )
        for group, (attr, rate) in SHARED_RATES.items():
            add(group, [getattr(self.shared_flame, attr)], getattr(cfg, rate))
        if self.gaussian_mask is not None:
            add("gaussian_mask_uv", self.gaussian_mask.parameters(), cfg.gaussian_mask_lr)
        self.optimizer = torch.optim.Adam(params, lr=0.0, eps=1e-15)

    def update_rates(self, step):
        cfg = self.cfg
        t = np.clip(step / max(1, self.train_frames * cfg.epochs - 1000), 0, 1)
        warmup = min(1.0, step / max(1, cfg.shared_flame_lr_warmup))
        factor = cfg.post_prune_lr_scale if step > self.train_frames * cfg.mask_until_epoch else 1.0
        for group in self.optimizer.param_groups:
            name = group["name"]
            lr = group["initial_rate"]
            if name == "xyz":
                lr = float(
                    np.exp(np.log(lr) * (1 - t) + np.log(cfg.position_lr_final * self.extent) * t)
                )
            elif name in SHARED_RATES:
                lr *= warmup
            group["lr"] = lr * factor

    def set_eval(self, state):
        if state and not self.evaluating:
            with torch.no_grad():
                self.envmap.update()
        self.evaluating = state
        self.gate = None

    def forward_tracked(self, camera):
        controls = self.flame_params_net(camera.warped_image.to(self.device))
        pose = camera.full_pose_code.to(self.device).clone()
        self.d_jaw_params = pose[:, 6:9] - controls[:, 50:53]
        pose[:, 6:9] = controls[:, 50:53]
        m = self.mesh
        rot = batch_rodrigues(pose.reshape(-1, 3)).reshape(1, 5, 3, 3)
        v = self.neutral + blend_shapes(controls[:, :50], m["expression_dirs"])[0]
        v = v + blend_shapes((rot[:, 1:] - self.eye3).reshape(1, 36), m["pose_dirs"])[0]
        v = v + self.eyelids[0] * controls[0, 53] + self.eyelids[1] * controls[0, 54]
        _, joints = batch_rigid_transform(rot, self.joints, m["parents"].long(), dtype=torch.float32)
        joints = joints[0]
        transforms = (m["lbs_weights"] @ joints.reshape(5, 16)).reshape(-1, 4, 4)
        posed = matvec(transforms[:, :3, :3], v) + transforms[:, :3, 3]
        self.deform_xyz, self.d_deform_rotation_xyzw = shared_flame_transport(
            self, controls, rot, joints, posed, camera.translation_code
        )
        self.gate = (
            self.gaussian_mask(self.binding, training=not self.evaluating)
            if self.gaussian_mask is not None
            else None
        )

    def rotation(self):
        q = quat_wxyz_to_xyzw(F.normalize(self._rotation))
        return F.normalize(quat_xyzw_to_wxyz(quat_product(self.d_deform_rotation_xyzw, q)))

    def normals(self, center, scales):
        axis = scales.argmin(dim=-1, keepdim=True)
        unit = torch.zeros_like(scales).scatter(1, axis, 1)
        normal = torch.bmm(build_rotation(self.rotation()), unit.unsqueeze(-1)).squeeze(-1)
        flip = ((center[None] - self._xyz) * normal).sum(dim=-1) < 0
        normal[flip] = -normal[flip]
        return normal

    def materials(self):
        limits = self.material_limits

        def scaled(x, k):
            low = limits["min_" + k]
            return x.sigmoid() * (limits["max_" + k] - low) + low

        return (
            self._albedo.sigmoid(),
            scaled(self._roughness, "roughness"),
            scaled(self._reflectance, "reflectance"),
        )

    def _state(self):
        return {
            "static": cpu_dict({"_" + k: getattr(self, "_" + k) for k in ATTRIBUTES}),
            "identity": self.identity.cpu(),
            "mesh_options": {"static_offset": self.static_offset},
            "face_id": self.face_id.int().cpu(),
            "bary_coords": self.bary.cpu(),
            "smirk": cpu_dict(self.flame_params_net.state_dict()),
            "envmap": cpu_dict(self.envmap.state_dict()),
            "flame_scale": self.flame_scale.detach().cpu(),
            "material_limits": self.material_limits,
            "field": cpu_dict(self.field.state_dict()),
            "shared_flame_config": self.field_config,
        }

    def capture(self):
        state = self._state()
        state.update(
            shared_flame=cpu_dict(self.shared_flame.state_dict()),
            gaussian_mask=cpu_dict(self.gaussian_mask.state_dict())
            if self.gaussian_mask is not None
            else None,
            optimizer=self.optimizer.state_dict(),
            density_stats=cpu_dict({k: getattr(self, k) for k in DENSITY_STATS}),
        )
        return state

    def _restore_common(self, state, trainable):
        for key in ATTRIBUTES:
            value = state["static"]["_" + key].to(self.device)
            setattr(self, "_" + key, nn.Parameter(value) if trainable else value)
        scale = state["flame_scale"].to(self.device)
        self.flame_scale = nn.Parameter(scale) if trainable else scale
        self.material_limits = state["material_limits"]
        self.binding = SurfaceBinding(self.mesh["triangles"], state["face_id"], state["bary_coords"])
        if self.count != len(self.face_id):
            raise ValueError("Mismatched surface bindings and attributes")
        self.flame_params_net.load_state_dict(state["smirk"])
        self.envmap.load_state_dict(state["envmap"])
        self.field_config = state["shared_flame_config"]
        if not trainable:
            self.field = SharedFlameField(self._xyz, self.field_config)
        self.field.load_state_dict(state["field"])

    def restore(self, state):
        if not torch.equal(self.identity.cpu(), state["identity"]) or not torch.equal(
            self.static_offset, state["mesh_options"]["static_offset"]
        ):
            raise ValueError("Checkpoint and VHAP identity differ")
        self._restore_common(state, True)
        self.shared_flame.load_state_dict(state["shared_flame"])
        if state["gaussian_mask"] is not None:
            self.binding.attach_uv(self.assets / "flame_model/head_template.obj")
            self.gaussian_mask.load_state_dict(state["gaussian_mask"])
        else:
            self.gaussian_mask = None
        self.setup_optimizer()
        self.optimizer.load_state_dict(state["optimizer"])
        for key in DENSITY_STATS:
            setattr(self, key, state["density_stats"][key].to(self.device))

    @torch.no_grad()
    def export(self, portable=False):
        if self.gaussian_mask is not None:
            raise RuntimeError("Finalize the mask before export")
        state = self._state()
        tables = self.shared_flame.effective(self.identity, self.neutral - self.mesh["v_template"])
        state.update(format="cmavatar_v1", shared_flame=cpu_dict(tables))
        if portable:
            state["stock_flame"] = {
                "mesh": cpu_dict(self.mesh),
                "neutral": self.neutral.cpu(),
                "joints": self.joints.cpu(),
            }
        return state

    @classmethod
    @torch.no_grad()
    def load(cls, path, assets):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (
            state.get("shared_flame_config") != field_config()
            or state.get("inference_gate") is not None
            or "shared_flame" not in state
            or "shape_delta" not in state["shared_flame"]
            or "optimizer" in state
        ):
            raise ValueError("Expected a pruned CMAvatar inference export")
        self = cls(assets)
        self.identity = state["identity"].to(self.device)
        self.static_offset = state["mesh_options"]["static_offset"]
        if "stock_flame" in state:
            pack = state["stock_flame"]
            self._set_mesh(pack["mesh"], pack["neutral"], pack["joints"])
        else:
            self._set_mesh(load_flame_mesh(assets, self.static_offset))
        self._restore_common(state, False)
        self.shared_flame = {k: v.to(self.device) for k, v in state["shared_flame"].items()}
        self.set_eval(True)
        return self
