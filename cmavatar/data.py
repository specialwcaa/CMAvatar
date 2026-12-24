"""Frame-aligned VHAP cameras, black-background input images and SMIRK face crops."""

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .geometry import focal2fov, fov2focal, getProjectionMatrix, getWorld2View2


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_tensors(path, data):
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def frame_paths(root):
    images = sorted((Path(root) / "images").glob("*.png"))
    if not images or [x.stem for x in images] != [f"{i:05d}" for i in range(len(images))]:
        raise ValueError("Expected consecutive images/00000.png, images/00001.png, ...")
    return images


def sequence(root, held_out):
    images = frame_paths(root)
    if not 0 < held_out < len(images):
        raise ValueError("Choose a held-out frame count smaller than the sequence length")
    return {"train": images[:-held_out], "test": images[-held_out:]}


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert_vhap(root, checkpoint, overwrite=False):
    """Convert one upstream VHAP fit using the original camera relocation and scene scale."""
    root = Path(root)
    images = frame_paths(root)
    output = root / "tracked_params.json"
    if (output.exists() or (root / "static_offset.npy").exists()) and not overwrite:
        raise FileExistsError("Existing tracking found. Omit --vhap to reuse it or pass --overwrite.")
    with np.load(checkpoint, allow_pickle=False) as z:
        n = len(images)
        if not np.array_equal(z["timestep_id"].astype(int), np.arange(n)):
            raise ValueError("Input images and VHAP timesteps must correspond one to one.")
        if "dynamic_offset" in z:
            raise ValueError("Expected a VHAP fit with only static offsets.")
        offsets = z["static_offset"].reshape(5143, 3)
        ident = z["shape"].reshape(1, 300)
        expressions = z["expr"]
        pose = np.concatenate(
            [z[k] for k in ("rotation", "neck_pose", "jaw_pose", "eyes_pose")], axis=1
        )
        translation = z["translation"]
        focal = float(z["focal_length"].item()) * 512
        if (
            expressions.shape != (n, 100)
            or pose.shape != (n, 15)
            or translation.shape != (n, 3)
            or not focal > 0
        ):
            raise ValueError("Invalid VHAP expression, pose, translation or camera dimensions")
        if not all(
            np.isfinite(x).all() for x in (ident, offsets, pose, expressions, translation, focal)
        ):
            raise ValueError("Non-finite VHAP parameters")
        avg = translation.mean(axis=0)
        relative = translation - avg
        world = np.eye(4)
        world[:3, 3] = 4 * (avg - np.array([0.0, 0.0, 1.0]))
        data = {"intrinsics": [focal, focal, 256.0, 256.0], "shapecode": ident.tolist()}
        for i, path in enumerate(images):
            data[path.name] = {
                "world_mat": world.tolist(),
                "fullposecode": pose[i : i + 1].tolist(),
                "expcode": expressions[i : i + 1].tolist(),
                "translation": relative[i : i + 1].tolist(),
            }
        tmp = root / "static_offset.tmp.npy"
        np.save(tmp, offsets)
        tmp.replace(root / "static_offset.npy")
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(output)


def cache_frames(root, cache, assets, held_out, overwrite=False):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    from skimage.transform import estimate_transform, warp

    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    config = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(assets / "smirk/face_landmarker.task")),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
        min_face_detection_confidence=0.1,
        min_face_presence_confidence=0.1,
    )
    digest = file_digest(root / "tracked_params.json")
    previous = None
    for split, images in sequence(root, held_out).items():
        folder = cache / split
        folder.mkdir(parents=True, exist_ok=True)
        ready = folder / "complete.json"
        metadata = {
            "frames": len(images),
            "tracking": digest,
            "first": images[0].stem,
            "last": images[-1].stem,
        }
        if ready.exists() and not overwrite:
            info = read_json(ready)
            if (
                any(info.get(k, v) != v for k, v in metadata.items())
                or not {"tracking", "frames"} <= info.keys()
                or not all((folder / (x.stem + ".pt")).is_file() for x in images)
            ):
                raise ValueError("The cache differs from the input split. Rebuild with --overwrite.")
            continue
        ready.unlink(missing_ok=True)
        with vision.FaceLandmarker.create_from_options(config) as detector:
            for path in tqdm(images, desc=f"Preparing {split}"):
                with Image.open(path) as image:
                    if image.size != (512, 512) or image.mode != "RGBA":
                        raise ValueError(f"Expected 512 x 512 RGBA input at {path}")
                    rgba = np.asarray(image, dtype=np.float32) / 255.0
                alpha = rgba[:, :, 3:4]
                rgb = rgba[:, :, :3] * alpha
                result = detector.detect(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=(rgb * 255.0).astype(np.uint8))
                )
                if result.face_landmarks:
                    previous = np.array([[v.x * 512, v.y * 512] for v in result.face_landmarks[0]])
                if previous is None:
                    raise RuntimeError(f"No face detected and no earlier landmarks for {path}")
                left, top = previous.min(0)
                right, bottom = previous.max(0)
                half = int((right - left + bottom - top) / 2 * 1.4) / 2
                x, y = right - (right - left) / 2, bottom - (bottom - top) / 2
                source = np.array([[x - half, y - half], [x - half, y + half], [x + half, y - half]])
                transform = estimate_transform(
                    "similarity", source, np.array([[0, 0], [0, 223], [223, 0]])
                )
                crop = warp(rgb, transform.inverse, output_shape=(224, 224), preserve_range=True)

                def pack(value):
                    return (
                        torch.as_tensor(value, dtype=torch.float32)
                        .permute(2, 0, 1)
                        .mul(255)
                        .byte()
                        .contiguous()
                    )

                save_tensors(folder / (path.stem + ".pt"), (pack(rgb), pack(alpha), pack(crop)[None]))
        write_json(ready, metadata)


@dataclass
class Camera:
    image_name: str
    original_image: torch.Tensor
    gt_alpha_mask: torch.Tensor
    warped_image: torch.Tensor
    full_pose_code: torch.Tensor
    translation_code: torch.Tensor
    world_view_transform: torch.Tensor
    full_proj_transform: torch.Tensor
    camera_center: torch.Tensor
    extrinsic_matrix: torch.Tensor
    intrinsic_matrix: torch.Tensor
    R: torch.Tensor
    T: torch.Tensor
    FoVx: float
    FoVy: float


@lru_cache(maxsize=8)
def camera_geometry(flat_matrix, fx, cx):
    w2c = np.diag(np.array([1, -1, -1, 1], dtype=np.float32)) @ np.asarray(
        flat_matrix, dtype=np.float32
    ).reshape(4, 4)
    R = w2c[:3, :3].T
    T = w2c[:3, 3]
    fovx = 2 * np.arctan2(cx, fx)
    focal = fov2focal(fovx, 512)
    fovy = focal2fov(focal, 512)
    K = torch.tensor([[focal, 0, 256], [0, focal, 256], [0, 0, 1]], dtype=torch.float32)
    view = torch.tensor(getWorld2View2(R, T)).T
    proj = getProjectionMatrix(0.01, 100.0, fovx, fovy).T
    full = view[None].bmm(proj[None])[0]
    return (
        view,
        full,
        view.inverse()[3, :3],
        view.T.contiguous(),
        K,
        torch.tensor(R),
        torch.tensor(T),
        fovx,
        fovy,
    )


class Subject:
    def __init__(self, root, cache, held_out=350):
        root = Path(root)
        self.root = root
        self.cache = Path(cache)
        self.tracking = read_json(root / "tracked_params.json")
        self.identity = torch.tensor(self.tracking["shapecode"], dtype=torch.float32).reshape(1, 300)
        self.offset = np.load(root / "static_offset.npy", allow_pickle=False)
        self.split = sequence(root, held_out)
        self.signature = {
            "tracking": file_digest(root / "tracked_params.json"),
            "static_offset": file_digest(root / "static_offset.npy"),
            "frames": sum(map(len, self.split.values())),
            "held_out": held_out,
        }

    def frames(self, split):
        folder = self.cache / split
        marker = folder / "complete.json"
        if not marker.is_file():
            raise FileNotFoundError(f"Missing {marker}. Run prepare.py first.")
        meta = read_json(marker)
        paths = self.split[split]
        if meta["tracking"] != self.signature["tracking"] or meta["frames"] != len(paths):
            raise ValueError("Image cache and tracking do not match. Run prepare.py --overwrite.")
        return Frames(self.tracking, folder, paths)


class Frames:
    def __init__(self, tracking, folder, paths):
        self.tracking = tracking
        self.folder = folder
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        frame = self.tracking[path.name] if path.name in self.tracking else self.tracking[path.stem]
        fx, _, cx, _ = self.tracking["intrinsics"]
        geometry = camera_geometry(tuple(np.asarray(frame["world_mat"]).ravel()), fx, cx)
        rgb, alpha, *_, crop = torch.load(
            self.folder / (path.stem + ".pt"), map_location="cpu", weights_only=True, mmap=True
        )
        return Camera(
            path.stem,
            rgb.float() / 255.0,
            alpha.float() / 255.0,
            crop.float() / 255.0,
            torch.tensor(frame["fullposecode"], dtype=torch.float32),
            torch.tensor(frame["translation"], dtype=torch.float32),
            *geometry,
        )
