"""Fixed FLAME face bindings. UV indices and geometry indices stay separate."""

from pathlib import Path

import torch
from torch import nn


def interpolate_vertices(values, vertex_ids, bary_coords, vertex_dim=0):
    """Interpolate [...,V,C...] without making trainable per-Gaussian copies."""
    if vertex_dim == 0:
        weights = bary_coords.reshape(*bary_coords.shape, *([1] * (values.ndim - 1)))
        return (values[vertex_ids] * weights).sum(1)
    if vertex_dim == 1:
        weights = bary_coords.reshape(1, *bary_coords.shape, *([1] * (values.ndim - 2)))
        return (values[:, vertex_ids] * weights).sum(2)
    raise ValueError("Only unbatched or batch-first vertex tables are supported")


class SurfaceBinding(nn.Module):
    point_buffers = ("face_id", "vertex_ids", "bary_coords", "uv_coords", "point_has_uv")

    def __init__(self, faces, face_id, bary_coords, uv_coords=None, point_has_uv=None):
        super().__init__()
        faces = faces.long()
        face_id = face_id.to(device=faces.device, dtype=torch.long)
        bary_coords = bary_coords.to(device=faces.device)
        self.register_buffer("faces", faces)
        self.register_buffer("face_id", face_id)
        self.register_buffer("vertex_ids", faces[face_id])
        self.register_buffer("bary_coords", bary_coords)
        self.register_buffer(
            "uv_coords",
            torch.zeros(len(face_id), 2, device=faces.device) if uv_coords is None else uv_coords,
        )
        self.register_buffer(
            "point_has_uv",
            torch.zeros(len(face_id), dtype=torch.bool, device=faces.device)
            if point_has_uv is None
            else point_has_uv,
        )
        self.validate()

    def validate(self, vertex_count=None):
        n = len(self.face_id)
        if self.faces.ndim != 2 or self.faces.shape[1] != 3 or (self.faces < 0).any():
            raise ValueError("Invalid FLAME triangle topology")
        if (
            self.face_id.shape != (n,)
            or (self.face_id < 0).any()
            or (self.face_id >= len(self.faces)).any()
        ):
            raise ValueError("Face index out of bounds")
        if self.bary_coords.shape != (n, 3) or self.vertex_ids.shape != (n, 3):
            raise ValueError("Invalid point binding shapes")
        if not torch.equal(self.vertex_ids, self.faces[self.face_id]):
            raise ValueError("Binding does not agree with FLAME geometry topology")
        if not torch.isfinite(self.bary_coords).all() or (self.bary_coords < -1e-6).any():
            raise ValueError("Invalid barycentric weights")
        if not torch.allclose(
            self.bary_coords.sum(-1), torch.ones(n, device=self.faces.device), atol=1e-6
        ):
            raise ValueError("Barycentric weights must sum to one")
        if self.uv_coords.shape != (n, 2) or self.point_has_uv.shape != (n,):
            raise ValueError("Invalid UV binding shapes")
        if vertex_count is not None and self.faces.numel() and self.faces.max() >= vertex_count:
            raise ValueError("Face vertex index out of bounds")

    def interpolate(self, values, vertex_dim=0):
        return interpolate_vertices(values, self.vertex_ids, self.bary_coords, vertex_dim)

    def select(self, indices, repeat=1):
        result = {}
        for name in self.point_buffers:
            value = getattr(self, name)[indices]
            result[name] = value.repeat((repeat,) + (1,) * (value.ndim - 1))
        return result

    def append(self, values):
        for name in self.point_buffers:
            setattr(self, name, torch.cat((getattr(self, name), values[name]), dim=0))

    def keep(self, keep):
        for name in self.point_buffers:
            setattr(self, name, getattr(self, name)[keep])

    def attach_uv(self, template_path):
        """Map OBJ per-corner UVs to actual geometric face/vertex identities.

        Teeth/interior added by HRAvatar have no OBJ UV and remain protected.
        Face ordering and corner permutation need not match the OBJ.
        """
        texcoords, face_uv = [], {}
        for line in Path(template_path).read_text().splitlines():
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "vt":
                texcoords.append([float(fields[1]), float(fields[2])])
            elif fields[0] == "f":
                if len(fields) != 4:
                    raise ValueError("FLAME UV template must contain triangular faces")
                corners = [item.split("/") for item in fields[1:]]
                ids = tuple(int(c[0]) - 1 for c in corners)
                if any(len(c) < 2 or not c[1] for c in corners):
                    raise ValueError("Missing per-corner UV in template")
                key = tuple(sorted(ids))
                if key in face_uv:
                    raise ValueError("Ambiguous duplicate geometry face in UV template")
                face_uv[key] = dict(zip(ids, [int(c[1]) - 1 for c in corners]))
        uv_table = torch.tensor(texcoords, device=self.faces.device, dtype=self.bary_coords.dtype)
        triangle_uv = torch.zeros(len(self.faces), 3, 2, device=self.faces.device)
        has_uv = torch.zeros(len(self.faces), dtype=torch.bool, device=self.faces.device)
        matched = set()
        for index, face in enumerate(self.faces.cpu().tolist()):
            key = tuple(sorted(face))
            if key in face_uv:
                triangle_uv[index] = uv_table[[face_uv[key][v] for v in face]]
                has_uv[index] = True
                matched.add(key)
        if len(matched) != len(face_uv):
            raise ValueError("UV template geometry does not match the loaded FLAME topology")
        self.uv_coords = (triangle_uv[self.face_id] * self.bary_coords[..., None]).sum(1).clamp(0, 1)
        self.point_has_uv = has_uv[self.face_id]
