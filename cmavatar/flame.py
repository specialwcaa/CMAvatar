"""FLAME mesh construction and LBS adapted from HRAvatar."""

import inspect
import pickle
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as tn_F

ver_idx_region = {
    "lip_outside_ring_upper": torch.tensor(
        [1713, 1715, 1716, 1735, 1696, 1694, 1657, 3543, 2774, 2811, 2813, 2850, 2833, 2832, 2830]
    ),
    "lip_outside_ring_lower": torch.tensor(
        [1576, 1577, 1773, 1774, 1795, 1802, 1865, 3503, 2948, 2905, 2898, 2881, 2880, 2713, 2712]
    ),
}


# HRAvatar tooth topology. Face order and winding determine the saved bindings.
# fmt: off
TEETH_FACES = torch.tensor([
    [0, 31, 30], [0, 1, 31], [1, 32, 31], [1, 2, 32],
    [2, 33, 32], [2, 3, 33], [3, 34, 33], [3, 4, 34],
    [4, 35, 34], [4, 5, 35], [5, 36, 35], [5, 6, 36],
    [6, 37, 36], [6, 7, 37], [7, 8, 37], [8, 38, 37],
    [8, 9, 38], [9, 39, 38], [9, 10, 39], [10, 40, 39],
    [10, 11, 40], [11, 41, 40], [11, 12, 41], [12, 42, 41],
    [12, 13, 42], [13, 43, 42], [13, 14, 43], [14, 44, 43],
    [60, 75, 76], [60, 76, 61], [61, 76, 77], [61, 77, 62],
    [62, 77, 78], [62, 78, 63], [63, 78, 79], [63, 79, 64],
    [64, 79, 80], [64, 80, 65], [65, 80, 81], [65, 81, 66],
    [66, 81, 82], [66, 82, 67], [67, 82, 68], [68, 82, 83],
    [68, 83, 69], [69, 83, 84], [69, 84, 70], [70, 84, 85],
    [70, 85, 71], [71, 85, 86], [71, 86, 72], [72, 86, 87],
    [72, 87, 73], [73, 87, 88], [73, 88, 74], [74, 88, 89],
    [75, 30, 76], [76, 30, 31], [76, 31, 77], [77, 31, 32],
    [77, 32, 78], [78, 32, 33], [78, 33, 79], [79, 33, 34],
    [79, 34, 80], [80, 34, 35], [80, 35, 81], [81, 35, 36],
    [81, 36, 82], [82, 36, 37], [82, 37, 38], [82, 38, 83],
    [83, 38, 39], [83, 39, 84], [84, 39, 40], [84, 40, 85],
    [85, 40, 41], [85, 41, 86], [86, 41, 42], [86, 42, 87],
    [87, 42, 43], [87, 43, 88], [88, 43, 44], [88, 44, 89],
    [45, 46, 15], [46, 16, 15], [46, 47, 16], [47, 17, 16],
    [47, 48, 17], [48, 18, 17], [48, 49, 18], [49, 19, 18],
    [49, 50, 19], [50, 20, 19], [50, 51, 20], [51, 21, 20],
    [51, 52, 21], [52, 22, 21], [52, 23, 22], [52, 53, 23],
    [53, 24, 23], [53, 54, 24], [54, 25, 24], [54, 55, 25],
    [55, 26, 25], [55, 56, 26], [56, 27, 26], [56, 57, 27],
    [57, 28, 27], [57, 58, 28], [58, 29, 28], [58, 59, 29],
    [90, 106, 105], [90, 91, 106], [91, 107, 106], [91, 92, 107],
    [92, 108, 107], [92, 93, 108], [93, 109, 108], [93, 94, 109],
    [94, 110, 109], [94, 95, 110], [95, 111, 110], [95, 96, 111],
    [96, 112, 111], [96, 97, 112], [97, 98, 112], [98, 113, 112],
    [98, 99, 113], [99, 114, 113], [99, 100, 114], [100, 115, 114],
    [100, 101, 115], [101, 116, 114], [101, 102, 116], [102, 117, 116],
    [102, 103, 117], [103, 118, 117], [103, 104, 118], [104, 119, 118],
    [105, 106, 45], [106, 46, 45], [106, 107, 46], [107, 47, 46],
    [107, 108, 47], [108, 48, 47], [108, 109, 48], [109, 49, 48],
    [109, 110, 49], [110, 50, 49], [110, 111, 50], [111, 51, 50],
    [111, 112, 51], [112, 52, 51], [112, 53, 52], [112, 113, 53],
    [113, 54, 53], [113, 114, 54], [114, 55, 54], [114, 115, 55],
    [115, 56, 55], [115, 116, 56], [116, 57, 56], [116, 117, 57],
    [117, 58, 57], [117, 118, 58], [118, 59, 58], [118, 119, 59],
], dtype=torch.long)
# fmt: on


def tensor(value, dtype=torch.float32):
    if hasattr(value, "todense"):
        value = value.todense()
    return torch.tensor(np.asarray(value), dtype=dtype)


def load_flame_pickle(file):

    aliases = {
        "bool": bool,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "unicode": str,
        "str": str,
    }
    missing = {name: value for name, value in aliases.items() if name not in np.__dict__}
    np.__dict__.update(missing)

    compat = not hasattr(inspect, "getargspec")
    if compat:
        spec = namedtuple("ArgSpec", "args varargs keywords defaults")

        def getargspec(fn):
            x = inspect.getfullargspec(fn)
            return spec(x.args, x.varargs, x.varkw, x.defaults)

        inspect.getargspec = getargspec
    try:
        return pickle.load(file, encoding="latin1")
    finally:
        if compat:
            del inspect.getargspec
        for name in missing:
            np.__dict__.pop(name, None)


def load_flame_mesh(assets, static_offset):
    """FLAME 2023 Open with HRAvatar teeth, VHAP offsets, then the mouth interior."""
    root = Path(assets) / "flame_model"
    with (root / "flame2023.pkl").open("rb") as file:
        flame = SimpleNamespace(**load_flame_pickle(file))
    parents = tensor(flame.kintree_table[0])
    parents[0] = -1
    dirs = np.asarray(flame.shapedirs, dtype=np.float32)
    mesh = {
        "v_template": tensor(flame.v_template),
        "triangles": tensor(flame.f, torch.long),
        "shape_dirs": tensor(dirs[:, :, :300]),
        "expression_dirs": tensor(dirs[:, :, 300:350]),
        "pose_dirs": tensor(flame.posedirs),
        "J_regressor": tensor(flame.J_regressor),
        "lbs_weights": tensor(flame.weights),
        "parents": parents,
        "l_eyelid": tensor(np.load(root / "l_eyelid.npy", allow_pickle=False))[None],
        "r_eyelid": tensor(np.load(root / "r_eyelid.npy", allow_pickle=False))[None],
    }
    add_teeth(mesh)
    offsets = torch.as_tensor(static_offset, dtype=mesh["v_template"].dtype).detach().cpu()
    if offsets.shape != mesh["v_template"].shape or not offsets.isfinite().all():
        raise ValueError("VHAP static_offset must match every native head and teeth vertex")
    mesh["v_template"] = mesh["v_template"] + offsets
    add_mouth_interior(mesh)
    return mesh


UPPER_LIP = ver_idx_region["lip_outside_ring_upper"]
LOWER_LIP = ver_idx_region["lip_outside_ring_lower"]


def _mouth_frame(mesh):
    upper, lower = mesh["v_template"][UPPER_LIP], mesh["v_template"][LOWER_LIP]
    size = (upper - lower).norm(dim=-1, keepdim=True).mean()
    middle = (upper + lower) / 2
    middle[:, 1] = middle[:, [1]].mean(dim=0, keepdim=True)
    middle[:, 2] -= size * 1.5
    up = torch.tensor([[0, size, 0]])
    front = torch.tensor([[0, 0, size]])
    return middle, up, front


def _append_rings(mesh, rings, faces, joints, expression_scale):
    """Add rows of 15 vertices with neck (1) or jaw (2) skinning."""
    start = len(mesh["v_template"])
    vertices = torch.cat(rings)
    count = len(vertices)
    mesh["v_template"] = torch.cat([mesh["v_template"], vertices])
    mesh["triangles"] = torch.cat([mesh["triangles"], faces + start])
    for key, scale in [("shape_dirs", 1), ("expression_dirs", expression_scale)]:
        dirs = mesh[key]
        mean = (dirs[UPPER_LIP] + dirs[LOWER_LIP]) / 2
        mesh[key] = torch.cat([dirs, (mean * scale).repeat(len(rings), 1, 1)])
    mesh["pose_dirs"] = torch.cat([mesh["pose_dirs"], torch.zeros_like(mesh["pose_dirs"][:count])])
    for key in ("J_regressor", "l_eyelid", "r_eyelid"):
        mesh[key] = torch.cat([mesh[key], torch.zeros_like(mesh[key][:, :count])], dim=1)
    weights = torch.zeros_like(mesh["lbs_weights"][:count])
    weights[torch.arange(count), torch.tensor(joints).repeat_interleave(len(UPPER_LIP))] = 1
    mesh["lbs_weights"] = torch.cat([mesh["lbs_weights"], weights])


def add_teeth(mesh):
    middle, up, front = _mouth_frame(mesh)
    upper_edge = middle + up * 0.1
    lower_edge = middle - up * 0.1 - front * 0.4
    upper_root = upper_edge + up * 2
    lower_root = lower_edge - up * 2
    rings = [
        upper_root,
        lower_root,
        upper_edge,
        lower_edge,
        upper_root - front,
        upper_edge - front,
        lower_root - front,
        lower_edge - front,
    ]
    _append_rings(mesh, rings, TEETH_FACES, [1, 2, 1, 2, 1, 1, 2, 2], expression_scale=1)


def add_mouth_interior(mesh):
    # Recompute the lip frame after applying the tracked static offsets.
    middle, up, front = _mouth_frame(mesh)
    root = middle - up * 0.1 - front * 0.4 - up * 2
    floor = [root - front * j for j in range(2, 6)]
    back = [floor[-1] + up * j for j in range(1, 6)]
    rings = floor + back
    faces = []
    width = len(UPPER_LIP)
    for row in range(len(rings) - 1):
        for col in range(width - 1):
            a = row * width + col
            b = a + width
            faces.extend(((a, b, b + 1), (a, a + 1, b + 1)))
    _append_rings(
        mesh, rings, torch.tensor(faces), [2] * len(floor) + [1] * len(back), expression_scale=0
    )


def blend_shapes(betas, shape_disps):

    blend_shape = torch.einsum("bl,mkl->bmk", [betas, shape_disps])
    return blend_shape


def transform_mat(R, t):

    return torch.cat([tn_F.pad(R, [0, 0, 0, 1]), tn_F.pad(t, [0, 0, 0, 1], value=1)], dim=2)


def batch_rodrigues(rot_vecs, epsilon=1e-8, dtype=torch.float32):

    batch_size = rot_vecs.shape[0]
    device = rot_vecs.device

    angle = torch.norm(rot_vecs + epsilon, dim=1, keepdim=True)
    rot_dir = rot_vecs / angle

    cos = torch.unsqueeze(torch.cos(angle), dim=1)
    sin = torch.unsqueeze(torch.sin(angle), dim=1)

    rx, ry, rz = torch.split(rot_dir, 1, dim=1)

    zeros = torch.zeros((batch_size, 1), dtype=dtype, device=device)
    K = torch.cat([zeros, -rz, ry, rz, zeros, -rx, -ry, rx, zeros], dim=1).view((batch_size, 3, 3))

    ident = torch.eye(3, dtype=dtype, device=device).unsqueeze(dim=0)
    rot_mat = ident + sin * K + (1 - cos) * torch.bmm(K, K)
    return rot_mat


def batch_rigid_transform(rot_mats, joints, parents, dtype=torch.float32):

    joints = torch.unsqueeze(joints, dim=-1)  # N 5 3 1
    rel_joints = joints.clone()
    rel_joints[:, 1:] -= joints[:, parents[1:]]

    transforms_mat = transform_mat(rot_mats.view(-1, 3, 3), rel_joints.reshape(-1, 3, 1)).reshape(
        -1, joints.shape[1], 4, 4
    )

    transform_chain = [transforms_mat[:, 0]]
    for i in range(1, parents.shape[0]):
        curr_res = torch.matmul(transform_chain[parents[i]], transforms_mat[:, i])
        transform_chain.append(curr_res)

    transforms = torch.stack(transform_chain, dim=1)

    posed_joints = transforms[:, :, :3, 3]

    joints_homogen = tn_F.pad(joints, [0, 0, 0, 1])

    rel_transforms = transforms - tn_F.pad(
        torch.matmul(transforms, joints_homogen), [3, 0, 0, 0, 0, 0, 0, 0]
    )

    return posed_joints, rel_transforms
