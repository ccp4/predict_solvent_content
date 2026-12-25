from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dl_common import NUM_DL_METADATA
from get_data import augment_patterson_3d
from train import WeightedHuberLoss, check_input_shape, compute_lds_weights
from usolv import UNET_PRESETS, ResidualUNetSE3D, build_unet
from vitsolv import VIT_PRESETS, ViTVNet, build_vitvnet, get_3DReg_config

RNASE_MTZ = Path("/opt/xtal/ccp4-9/examples/rnase/rnase18.mtz")
GERE_MTZ = Path("/opt/xtal/ccp4-9/examples/tutorial/results/gere_nat.mtz")


class TestPriority3DeepLearning(unittest.TestCase):
    def test_3d_cube_augmentation_preserves_exact_origin_and_radii(self):
        """
        Verify all 48 cube-symmetry rotations/reflections keep the Patterson origin
        strictly fixed at [N//2, N//2, N//2] and preserve exact radial distances.
        """
        rng = np.random.default_rng(2026)
        vol = np.zeros((64, 64, 64), dtype=np.float32)
        vol[32, 32, 32] = 99.0
        vol[32 + 10, 32 - 7, 32 + 3] = 42.0
        expected_r2 = 10**2 + (-7) ** 2 + 3**2

        for _ in range(50):
            aug = augment_patterson_3d(vol, rng=rng)
            self.assertEqual(float(aug[32, 32, 32]), 99.0)
            idx = np.argwhere(aug == 42.0)
            self.assertEqual(len(idx), 1)
            dx, dy, dz = idx[0] - 32
            self.assertEqual(int(dx * dx + dy * dy + dz * dz), expected_r2)

    def test_multimodal_fusion_handles_full_partial_and_missing_metadata(self):
        """
        Both ResidualUNetSE3D and ViTVNet must produce finite outputs and finite
        gradients with full metadata, partial-NaN metadata, all-NaN metadata, or None.
        """
        x = torch.randn(2, 1, 64, 64, 64)
        meta_mixed = torch.randn(2, NUM_DL_METADATA)
        meta_mixed[0, 11:] = float("nan")  # Simulate .map missing reflection stats
        meta_mixed[1, :] = float("nan")    # Simulate headerless .npy

        for model in (
            ResidualUNetSE3D(in_channels=1, f_maps=[8, 16, 32, 64, 128]),
            ViTVNet(config=get_3DReg_config(grid_size=64), img_size=(64, 64, 64)),
        ):
            model.fit_metadata_scaler(np.random.randn(16, NUM_DL_METADATA).astype(np.float32))
            model.train()
            out_meta = model(x, meta_mixed)
            self.assertEqual(out_meta.shape, (2, 1))
            self.assertTrue(torch.all(torch.isfinite(out_meta)))
            loss = out_meta.sum()
            loss.backward()
            grad_ok = all(
                p.grad is None or torch.all(torch.isfinite(p.grad))
                for p in model.parameters()
            )
            self.assertTrue(grad_ok)

            model.eval()
            with torch.no_grad():
                out_none = model(x)
                self.assertEqual(out_none.shape, (2, 1))
                self.assertTrue(torch.all(torch.isfinite(out_none)))

    def test_lds_weights_and_huber_outlier_robustness(self):
        """
        Verify Inverse Label-Density Weighting upweights sparse tails relative to the
        ~47% mode, and WeightedHuberLoss grows linearly (not quadratically) on outliers.
        """
        # 20 samples clustered around 0.47, plus 2 tail samples at 0.25 and 0.78
        targets = np.array([0.47] * 20 + [0.25, 0.78], dtype=np.float32)
        weights = compute_lds_weights(targets, bandwidth=0.04)
        self.assertGreater(float(weights[-1]), 2.0 * float(weights[0]))
        self.assertGreater(float(weights[-2]), 2.0 * float(weights[0]))

        huber = WeightedHuberLoss(delta=0.04)
        pred_10pct = torch.tensor([[0.60]])
        pred_50pct = torch.tensor([[1.00]])
        tgt = torch.tensor([[0.50]])
        # A 5x larger outlier error (0.50 vs 0.10) should incur < 6x loss (vs 25x for MSE!)
        ratio = float(huber(pred_50pct, tgt) / huber(pred_10pct, tgt))
        self.assertLess(ratio, 6.5)

    @unittest.skipUnless(RNASE_MTZ.is_file() and GERE_MTZ.is_file(), "CCP4 example MTZs not present")
    def test_end_to_end_multimodal_amp_train_and_pytorch_inference(self):
        """
        End-to-end test of generate_maps -> train.py (AMP + metadata fusion +
        3D cube augmentations + Huber LDS + warmup/cosine) -> predict_solvent_content.py (.pt).
        """
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            in_list = tmp_p / "mtzs.txt"
            in_list.write_text(f"{RNASE_MTZ}\n{GERE_MTZ}\n", encoding="utf-8")
            meta_tsv = tmp_p / "map_metadata.tsv"

            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "generate_maps.py"),
                    str(in_list),
                    "--grid-size",
                    "64",
                    "--output-dir",
                    str(tmp_p),
                    "--metadata-out",
                    str(meta_tsv),
                ],
                check=True,
            )

            tr_txt = tmp_p / "train.txt"
            va_txt = tmp_p / "val.txt"
            tr_txt.write_text(
                f"rnase18 46.7 {tmp_p / 'rnase18.npy'}\n"
                f"gere_nat 52.0 {tmp_p / 'gere_nat.npy'}\n",
                encoding="utf-8",
            )
            va_txt.write_text(f"gere_nat 52.0 {tmp_p / 'gere_nat.npy'}\n", encoding="utf-8")

            for arch in ("unet", "vitvnet"):
                subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "train.py"),
                        str(tr_txt),
                        str(va_txt),
                        arch,
                        "--map-metadata",
                        str(meta_tsv),
                        "--grid-size",
                        "64",
                        "--epochs",
                        "2",
                        "--warmup-epochs",
                        "1",
                        "--batch-size",
                        "2",
                        "--num-workers",
                        "0",
                    ],
                    cwd=str(tmp_p),
                    check=True,
                )
                best_ckpt = tmp_p / "models" / f"best_{arch}.pt"
                self.assertTrue(best_ckpt.is_file())

                proc = subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "predict_solvent_content.py"),
                        str(RNASE_MTZ),
                        str(best_ckpt),
                        "--gpu",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                out_line = proc.stdout.strip()
                self.assertIn("rnase18.mtz:", out_line)
                pred_val = float(out_line.split(":")[-1].strip())
                self.assertGreater(pred_val, 0.0)
                self.assertLess(pred_val, 100.0)


class TestUNetSizes(unittest.TestCase):
    def test_base_preset_matches_original_unet(self):
        """`build_unet(None)` and the base preset keep the original parameter names and shapes,
        so checkpoints saved before --model-size existed still load strictly."""
        original = ResidualUNetSE3D(in_channels=1, f_maps=[16, 32, 64, 128, 256]).state_dict()
        for cfg in (None, UNET_PRESETS["base"]):
            built = build_unet(cfg).state_dict()
            self.assertEqual(list(built), list(original))
            self.assertTrue(all(built[k].shape == original[k].shape for k in original))
        build_unet(None).load_state_dict(original)

    def test_larger_presets_add_capacity_and_run(self):
        x = torch.randn(2, 1, 64, 64, 64)
        meta = torch.randn(2, NUM_DL_METADATA)
        sizes = {}
        for name in ("base", "large", "xlarge"):
            model = build_unet(UNET_PRESETS[name])
            sizes[name] = sum(p.numel() for p in model.parameters())
            n_extra = sum(len(stage.extra_blocks) for stage in model.encoders)
            self.assertEqual(n_extra, (UNET_PRESETS[name]["blocks_per_stage"] - 1) * len(model.encoders))
            model.eval()
            with torch.no_grad():
                out = model(x, meta)
            self.assertEqual(out.shape, (2, 1))
            self.assertTrue(torch.all(torch.isfinite(out)))
        self.assertLess(sizes["base"], sizes["large"])
        self.assertLess(sizes["large"], sizes["xlarge"])



class TestViTSizes(unittest.TestCase):
    def test_presets_share_size_names_with_unet(self):
        """train.py offers one --model-size choice list for both models."""
        self.assertEqual(list(VIT_PRESETS), list(UNET_PRESETS))

    def test_base_preset_matches_original_vitvnet(self):
        """`build_vitvnet(None)` and the base preset keep the original parameter names and shapes,
        so vitvnet checkpoints saved before --model-size existed still load strictly."""
        original = ViTVNet(config=get_3DReg_config(grid_size=64), img_size=(64, 64, 64)).state_dict()
        for cfg in (None, VIT_PRESETS["base"]):
            built = build_vitvnet(cfg, grid_size=64).state_dict()
            self.assertEqual(list(built), list(original))
            self.assertTrue(all(built[k].shape == original[k].shape for k in original))
        build_vitvnet(None, grid_size=64).load_state_dict(original)

    def test_larger_presets_add_capacity_and_run(self):
        x = torch.randn(2, 1, 64, 64, 64)
        meta = torch.randn(2, NUM_DL_METADATA)
        sizes = {}
        for name in ("base", "large", "xlarge"):
            cfg = VIT_PRESETS[name]
            model = build_vitvnet(cfg, grid_size=64)
            sizes[name] = sum(p.numel() for p in model.parameters())
            self.assertEqual(len(model.transformer.encoder.layer), cfg["num_layers"])
            self.assertEqual(model.config.hidden_size, cfg["hidden_size"])
            model.eval()
            with torch.no_grad():
                out = model(x, meta)
            self.assertEqual(out.shape, (2, 1))
            self.assertTrue(torch.all(torch.isfinite(out)))
        self.assertLess(sizes["base"], sizes["large"])
        self.assertLess(sizes["large"], sizes["xlarge"])

    def test_rejects_heads_that_do_not_divide_width(self):
        with self.assertRaises(ValueError):
            get_3DReg_config(grid_size=64, size_config={"hidden_size": 250, "num_heads": 12})

class TestFusionHeadPrecision(unittest.TestCase):
    def test_head_runs_in_float32_under_bfloat16_autocast(self):
        """The fusion head must not round predictions to bfloat16's ~0.2% solvent steps."""
        model = build_unet(UNET_PRESETS["base"]).eval()
        x = torch.randn(2, 1, 64, 64, 64)
        meta = torch.randn(2, NUM_DL_METADATA)
        with torch.no_grad():
            ref = model(x, meta)
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                out = model(x, meta)
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.all(torch.isfinite(out)))
        self.assertLess(float((out - ref).abs().max()), 0.02)


class TestInputShapeCheck(unittest.TestCase):
    def test_rejects_mismatched_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            grid = Path(tmp) / "grid.npy"
            slices = Path(tmp) / "slices.npy"
            np.save(grid, np.zeros((16, 16, 16), dtype=np.float16))
            np.save(slices, np.zeros((12, 16, 16), dtype=np.float16))

            check_input_shape(str(grid), "unet", 16)
            check_input_shape(str(grid), "vitvnet", 16)
            check_input_shape(str(slices), "slicesolv", 16)

            with self.assertRaises(SystemExit) as cm:
                check_input_shape(str(slices), "unet", 16)
            self.assertIn("(12, 16, 16)", str(cm.exception))
            with self.assertRaises(SystemExit):
                check_input_shape(str(grid), "slicesolv", 16)
            with self.assertRaises(SystemExit):
                check_input_shape(str(grid), "unet", 32)


if __name__ == "__main__":
    unittest.main()
