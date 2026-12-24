"""One spatial field and a shared trainable FLAME table for Gaussian motion."""

import torch
from roma import rotmat_to_unitquat
from torch import nn
from torch.nn import functional as F

from .flame import blend_shapes

CORRECTION_SCALE = 0.01


def sample_triplane(planes, coordinates):
    features = []
    for plane, axes in zip(planes, ((0, 1), (0, 2), (1, 2))):
        grid = coordinates[:, axes].reshape(1, 1, -1, 2)
        samples = F.grid_sample(plane, grid, padding_mode="border", align_corners=True)
        features.append(samples[0, :, 0].T)
    return torch.cat(features, dim=1)


def frames(vertices, faces):
    tri = vertices[faces]
    u = tri[:, 1] - tri[:, 0]
    z = torch.cross(u, tri[:, 2] - tri[:, 0], dim=-1)
    x, n = F.normalize(u, dim=-1), F.normalize(z, dim=-1)
    frame = torch.stack((x, torch.cross(n, x, dim=-1), n), dim=-1)
    ok = z.norm(dim=-1) > 1e-11
    return frame, ok


def matvec(matrix, vec):
    return (matrix @ vec.unsqueeze(-1)).squeeze(-1)


def prepare_face_frames(model):
    triangles = model.neutral[model.mesh["triangles"]]
    edges = triangles[:, 1:] - triangles[:, :1]
    model.rest_face_center = triangles.mean(dim=1)
    model.rest_face_scale = edges.norm(dim=-1).mean(dim=-1, keepdim=True).clamp_min(1e-5)
    model.rest_face_frame = torch.where(
        model.neutral_valid[:, None, None], model.neutral_frame, model.eye3
    )


EXPRESSION_DIM = 50
POSE_DIM = 36
DRIVE_DIM = EXPRESSION_DIM + POSE_DIM
GLOBAL_INPUT_DIM = DRIVE_DIM + 2
CORNER_INPUT_DIM = 9
BATCH_SIZE = 8192


class SharedFlameField(nn.Module):
    def __init__(self, xyz, config):
        super().__init__()
        lo, hi = xyz.detach().amin(0), xyz.detach().amax(0)
        self.register_buffer("center", (lo + hi) / 2)
        self.register_buffer("half_extent", (hi - lo).clamp_min(1e-6) * 0.55)
        channels = config["channels"]
        resolution = config["resolution"]
        width = config["hidden"]
        self.planes = nn.ParameterList(
            [
                nn.Parameter(xyz.new_empty(1, channels, resolution, resolution).normal_(std=0.04))
                for _ in range(3)
            ]
        )
        self.mlp = nn.Sequential(
            nn.Linear(3 * channels + 9, width),
            nn.SiLU(),
            nn.Linear(width, width),
        ).to(xyz)
        self.attachment_head = nn.Linear(width, 4).to(xyz)
        self.response_head = nn.Sequential(
            nn.Linear(width + GLOBAL_INPUT_DIM + CORNER_INPUT_DIM, width),
            nn.SiLU(),
            nn.Linear(width, DRIVE_DIM),
        ).to(xyz)
        for layer in (self.attachment_head, self.response_head[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.response_bound = config["response_bound"]
        self.shape_bound = config["shape_bound"]
        self.binding_bound = config["binding_bound"]

    def forward(self, xyz, local_xyz, bary, global_inputs, corner_motion):
        coordinates = (xyz - self.center) / self.half_extent
        planes = sample_triplane(self.planes, coordinates)
        features = F.silu(self.mlp(torch.cat((planes, coordinates, local_xyz, bary), dim=-1)))
        binding_logits, shape = self.attachment_head(features).split((3, 1), dim=-1)
        weights = (bary.clamp_min(1e-6).log() + self.binding_bound * binding_logits.tanh()).softmax(
            dim=-1
        )
        motion_inputs = torch.cat((features, global_inputs.expand(len(xyz), -1), corner_motion), dim=-1)
        response = self.response_bound * self.response_head(motion_inputs).tanh()
        return weights, self.shape_bound * shape.tanh(), response


class SharedFlameTables(nn.Module):
    """Copy the native bases once and leave the tracker mesh untouched."""

    def __init__(self, mesh):
        super().__init__()
        self.shape_dirs = nn.Parameter(mesh["shape_dirs"].detach().clone())
        self.expression_dirs = nn.Parameter(mesh["expression_dirs"].detach().clone())
        self.pose_dirs = nn.Parameter(mesh["pose_dirs"].detach().clone())
        self.skinning_logits = nn.Parameter(mesh["lbs_weights"].detach().clamp_min(1e-6).log())
        if (self.expression_dirs.shape[-1], self.pose_dirs.shape[-1]) != (EXPRESSION_DIM, POSE_DIM):
            raise ValueError("Expected 50 FLAME expressions and 36 pose features")

    def effective(self, identity, native_shape):
        shape_delta = blend_shapes(identity, self.shape_dirs)[0] - native_shape
        return {
            "shape_delta": shape_delta,
            "expression_dirs": self.expression_dirs,
            "pose_dirs": self.pose_dirs,
            "lbs_weights": self.skinning_logits.softmax(dim=-1),
        }


def interpolate_corners(table, vertex_ids, weights):
    return (table[vertex_ids] * weights.unsqueeze(-1)).sum(dim=1)


def contract_corner_bases(bases, vertex_ids, weights, local_coefficients):
    """Contract each corner separately to limit the temporary gather."""
    result = local_coefficients.new_zeros((len(vertex_ids), 3))
    vectors = local_coefficients.unsqueeze(-1)
    for ids, weight in zip(vertex_ids.unbind(1), weights.unbind(1)):
        offset = torch.bmm(bases[ids], vectors).squeeze(-1)
        result = result + offset * weight.unsqueeze(-1)
    return result


def local_offsets(bases, vertex_ids, weights, local_coefficients):
    offsets = []
    for ids, local_weights, coefficients in zip(
        vertex_ids.split(BATCH_SIZE), weights.split(BATCH_SIZE), local_coefficients.split(BATCH_SIZE)
    ):
        args = (bases, ids, local_weights, coefficients)
        offsets.append(contract_corner_bases(*args))
    return torch.cat(offsets, dim=0)


def shared_flame_transport(model, controls, rotations, joints, posed, translation):
    xyz = model._xyz
    faces = model.face_id
    vertex_ids = model.mesh["triangles"][faces]
    frame = model.rest_face_frame[faces]
    local_xyz = ((xyz - model.rest_face_center[faces]).unsqueeze(1) @ frame).squeeze(1)
    local_xyz = local_xyz / model.rest_face_scale[faces]

    # Read reference motion from the untouched FLAME mesh in the neutral face frame.
    root = joints[0, :3]
    reference_motion = (posed - root[:, 3]) @ root[:, :3] - model.neutral
    corner_motion = (reference_motion[vertex_ids] @ frame).flatten(1) / CORRECTION_SCALE
    expression = controls[0, :EXPRESSION_DIM]
    pose_drive = (rotations[0, 1:] - model.eye3).flatten()
    eyelid_drive = controls[0, 53:55]
    drive = torch.cat((expression, pose_drive))
    weights, shape_gain, gain = model.field(
        xyz, local_xyz, model.bary, torch.cat((drive, eyelid_drive)), corner_motion
    )

    native_shape = model.neutral - model.mesh["v_template"]
    tables = model.shared_flame
    if isinstance(tables, SharedFlameTables):
        tables = tables.effective(model.identity, native_shape)
    bases = torch.cat((tables["expression_dirs"], tables["pose_dirs"]), dim=-1)
    eyelid_offset = model.eyelids[0] * eyelid_drive[0] + model.eyelids[1] * eyelid_drive[1]
    base_offset = bases @ drive + tables["shape_delta"] + eyelid_offset
    canonical = xyz + interpolate_corners(base_offset, vertex_ids, weights)
    canonical = canonical + shape_gain * interpolate_corners(
        native_shape + tables["shape_delta"], vertex_ids, weights
    )
    canonical = canonical + local_offsets(bases, vertex_ids, weights, gain * drive)
    lbs = tables["lbs_weights"]
    skinning_weights = interpolate_corners(lbs, vertex_ids, weights)
    affine = (skinning_weights @ joints[:, :3].flatten(1)).reshape(-1, 3, 4)
    linear = affine[:, :, :3]
    deformed = (linear @ canonical.unsqueeze(-1)).squeeze(-1) + affine[:, :, 3]
    if translation is not None:
        deformed = deformed + translation.to(model.device).reshape(1, 3)
    rotation = rotmat_to_unitquat(linear)
    return deformed, rotation
