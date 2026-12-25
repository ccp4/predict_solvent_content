import math
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from copy_number import MAX_N, CopyNumberHead, CopyNumberPredictor, srf_head_columns  # noqa: E402
from srf import SelfRotationFunction, crystallographic_rotations  # noqa: E402


def _threefold_patterson(n: int = 64) -> np.ndarray:
    """Gaussian peaks arranged with exact 3-fold symmetry about z (plus centrosymmetry), origin masked."""
    rng = np.random.default_rng(0)
    base = rng.uniform(-14, 14, size=(12, 3))
    peaks = []
    for k in range(3):
        c, s = math.cos(2 * math.pi * k / 3), math.sin(2 * math.pi * k / 3)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        peaks.append(base @ rot.T)
    peaks = np.concatenate(peaks)
    peaks = np.concatenate([peaks, -peaks])
    x = np.arange(n) - n // 2
    xx, yy, zz = np.meshgrid(x, x, x, indexing="ij")
    vol = np.zeros((n, n, n), np.float32)
    for p in peaks:
        vol += np.exp(-((xx - p[0]) ** 2 + (yy - p[1]) ** 2 + (zz - p[2]) ** 2) / (2 * 1.5 ** 2))
    vol[(xx ** 2 + yy ** 2 + zz ** 2) < 16] = 0.0
    return vol


class TestSelfRotation(unittest.TestCase):
    def test_crystallographic_rotations(self):
        self.assertEqual(len(crystallographic_rotations((50, 60, 70, 90, 90, 90), "P 21 21 21")), 3)
        self.assertEqual(len(crystallographic_rotations((50, 50, 70, 90, 90, 120), "P 31 2 1")), 5)
        self.assertEqual(crystallographic_rotations((50, 60, 70, 90, 90, 90), "P 1"), [])
        # Centrosymmetric (Patterson) groups give the same proper rotations as the crystal point group.
        self.assertEqual(len(crystallographic_rotations((50, 60, 70, 90, 90, 90), "P m m m")), 3)

    def test_threefold_peak_found(self):
        srf = SelfRotationFunction(torch.device("cpu"), grid_size=64, grid_spacing=1.0)
        feats = srf.features(_threefold_patterson(), None, None, origin_to_sigma=10.0)
        self.assertEqual(feats["srf_b18_top_n"], 3.0)
        self.assertGreater(feats["srf_b18_c3_max"], 0.9)
        for col in srf_head_columns():
            self.assertIn(col, feats)


class TestCopyNumberHead(unittest.TestCase):
    def test_candidate_mask_keeps_n1(self):
        head = CopyNumberHead(feat_dim=8, n_srf=0)
        s, valid = head.candidate_solvent(torch.tensor([0.25, 2.0]))  # second: even N=1 implies negative solvent
        self.assertTrue(valid[0, :4].all() and not valid[0, 4:].any())
        self.assertTrue(valid[1, 0] and not valid[1, 1:].any())
        self.assertAlmostEqual(float(s[0, 1]), 50.0, places=4)

    def test_predictor_round_trip(self):
        torch.manual_seed(0)
        head = CopyNumberHead(feat_dim=8, n_srf=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "head.pt")
            torch.save({"states": [head.state_dict()], "feat_dim": 8, "n_srf": 0, "srf_columns": [],
                        "hidden": 128, "dropout": 0.1, "max_n": MAX_N, "args": {}, "summary": []}, path)
            pred = CopyNumberPredictor(path, torch.device("cpu"))
            out = pred.predict(np.zeros(8), 50.0, protomer_mw=20000.0, asu_volume=60000.0, d_min=2.0,
                               point_group_order=4)
        probs = [p for _, p, _ in out["candidates"]]
        self.assertAlmostEqual(sum(probs), 1.0, places=4)
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertTrue(all(s >= 0 or n == 1 for n, _, s in out["candidates"]))
        self.assertTrue(math.isfinite(out["consistency_z"]))


if __name__ == "__main__":
    unittest.main()
