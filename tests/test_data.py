"""Check the image timeline and camera conversion without distributing subject data."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from cmavatar.data import Subject, convert_vhap, sequence


class TrackingTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        images = self.root / "images"
        images.mkdir()
        for i in range(4):
            (images / f"{i:05d}.png").touch()
        self.fit = self.root / "fit.npz"
        self.arrays = {
            "timestep_id": np.arange(4),
            "shape": np.zeros((1, 300)),
            "static_offset": np.zeros((5143, 3)),
            "expr": np.zeros((4, 100)),
            "rotation": np.zeros((4, 3)),
            "neck_pose": np.zeros((4, 3)),
            "jaw_pose": np.ones((4, 3)),
            "eyes_pose": np.zeros((4, 6)),
            "focal_length": np.array([1.5]),
            "translation": np.arange(12, dtype=np.float32).reshape(4, 3),
        }
        np.savez(self.fit, **self.arrays)

    def test_held_out_frames_and_pose_layout(self):
        convert_vhap(self.root, self.fit)
        subject = Subject(self.root, self.root / "cache", held_out=2)
        self.assertEqual([p.stem for p in subject.split["test"]], ["00002", "00003"])
        self.assertEqual(subject.tracking["intrinsics"], [768.0, 768.0, 256.0, 256.0])
        rows = [subject.tracking[f"{i:05d}.png"] for i in range(4)]
        self.assertEqual(rows[0]["fullposecode"][0][6:9], [1.0, 1.0, 1.0])
        self.assertEqual(subject.offset.shape, (5143, 3))
        np.testing.assert_allclose(np.mean([x["translation"][0] for x in rows], axis=0), 0.0)
        with self.assertRaises(FileExistsError):
            convert_vhap(self.root, self.fit)
        with self.assertRaises(FileNotFoundError):
            subject.frames("test")

    def test_unaligned_input_rejected(self):
        self.arrays["timestep_id"][1] = 2
        np.savez(self.fit, **self.arrays)
        with self.assertRaises(ValueError):
            convert_vhap(self.root, self.fit)
        self.assertFalse((self.root / "tracked_params.json").exists())
        with self.assertRaises(ValueError):
            sequence(self.root, 4)
        (self.root / "images/00001.png").unlink()
        with self.assertRaises(ValueError):
            sequence(self.root, 1)
