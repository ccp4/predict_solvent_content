import importlib.util
import unittest

import numpy as np
import torch

from embedding_explorer import PROJECTIONS, embed_queries, nearest_neighbours, project

HAVE_MAPS = all(importlib.util.find_spec(m) for m in ("umap", "openTSNE"))


def _clustered(n=300, d=40, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 5, size=(4, d))
    labels = rng.integers(0, 4, size=n)
    x = centres[labels] + rng.normal(0, 1, size=(n, d))
    pred = 30 + 10 * labels + rng.normal(0, 1, size=n)
    return x.astype(np.float32), pred.astype(np.float32), labels


class TestEmbeddingExplorer(unittest.TestCase):
    def test_nearest_neighbours_excludes_self(self):
        x, _, labels = _clustered()
        idx, dist = nearest_neighbours(x, 5, torch.device("cpu"))
        self.assertEqual(idx.shape, (len(x), 5))
        self.assertFalse((idx == np.arange(len(x))[:, None]).any())
        self.assertTrue((np.diff(dist, axis=1) >= -1e-6).all())
        self.assertGreater((labels[idx] == labels[:, None]).mean(), 0.95)

    @unittest.skipUnless(HAVE_MAPS, "umap-learn and openTSNE are needed")
    def test_placing_a_reference_crystal_finds_itself(self):
        x, pred, _ = _clustered()
        coords, models, summary = project("t", x, pred, workers=1, seed=0, trust_n=300)
        for p in PROJECTIONS:
            self.assertEqual(coords[p].shape, (len(x), 2))
        self.assertGreater(summary["trustworthiness_k10"]["pca"], 0.8)
        q = [3, 150]
        placed, idx, dist = embed_queries(models, x[q], pred[q], x, k=3)
        self.assertEqual(idx[:, 0].tolist(), q)
        self.assertLess(float(dist[:, 0].max()), 1e-5)
        np.testing.assert_allclose(placed["pca"], coords["pca"][q], atol=1e-3)
        np.testing.assert_allclose(placed["pca_nosolv"], coords["pca_nosolv"][q], atol=1e-3)


if __name__ == "__main__":
    unittest.main()
