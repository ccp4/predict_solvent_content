from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import gemmi
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from generate_descriptors import (
    DESCRIPTOR_COLUMNS,
    DIFFRACTION_METADATA_COLUMNS,
    PATTERSON_ONLY_COLUMNS,
    calc_radial_shell_descriptors,
    calc_unit_cell_and_asu_descriptors,
    calc_void_and_skeleton_descriptors,
    extract_descriptors_for_file,
    _cached_radial_masks,
)
from patterson import interpolate_and_normalize_patterson

RNASE_MTZ = Path("/opt/xtal/ccp4-9/examples/rnase/rnase18.mtz")


class TestPriority2DescriptorsAndTrees(unittest.TestCase):
    def test_radial_contrast_and_void_edt_discriminate_solvent_packing(self):
        """
        Verify radial variance ratios, radial decay slope, and quiet-zone EDT radii
        cleanly separate high-solvent (isolated intramolecular vectors) from
        low-solvent (dense intermolecular cross-vectors) Patterson maps.
        """
        rng = np.random.default_rng(123)
        grid_size = (128, 128, 128)
        cx = np.arange(128, dtype=np.float32) - 64.0
        r = np.sqrt(
            cx[:, None, None] ** 2 + cx[None, :, None] ** 2 + cx[None, None, :] ** 2
        )
        non_origin = r >= 4.0

        base_noise = rng.normal(0.0, 1.0, size=grid_size).astype(np.float32)

        # High solvent (~75%): strong fluctuations inside r < 22 A, very quiet intermolecular region
        high_solv_map = base_noise * np.exp(
            -((np.maximum(0.0, r - 12.0) / 14.0) ** 2)
        ).astype(np.float32)
        high_solv_map[~non_origin] = 0.0
        high_solv_map[non_origin] = (
            high_solv_map[non_origin] - np.mean(high_solv_map[non_origin])
        ) / np.std(high_solv_map[non_origin])

        # Low solvent (~30%): dense intermolecular cross-vectors extending through 35-60 A
        low_solv_map = base_noise * (0.75 + 0.25 * np.exp(-((r / 30.0) ** 2))).astype(
            np.float32
        )
        low_solv_map[~non_origin] = 0.0
        low_solv_map[non_origin] = (
            low_solv_map[non_origin] - np.mean(low_solv_map[non_origin])
        ) / np.std(low_solv_map[non_origin])

        rad_high = calc_radial_shell_descriptors(
            high_solv_map, grid_spacing=1.0, origin_mask_radius=4.0
        )
        rad_low = calc_radial_shell_descriptors(
            low_solv_map, grid_spacing=1.0, origin_mask_radius=4.0
        )

        self.assertLess(
            rad_high["var_ratio_35_60_to_5_15"],
            0.05 * rad_low["var_ratio_35_60_to_5_15"],
        )
        self.assertLess(
            rad_high["radial_log_var_slope"], rad_low["radial_log_var_slope"] - 0.05
        )

        morph_high = calc_void_and_skeleton_descriptors(
            high_solv_map, non_origin_mask=non_origin
        )
        morph_low = calc_void_and_skeleton_descriptors(
            low_solv_map, non_origin_mask=non_origin
        )
        self.assertGreater(morph_high["frac_flat_02"], morph_low["frac_flat_02"])
        self.assertGreater(morph_high["p90_flat_radius"], morph_low["p90_flat_radius"])

    def test_unit_cell_moments_invariant_to_misassigned_spacegroup_and_spikes(self):
        """
        Simulate inaccurate experimental space-group metadata (P m m m vs P 1) and
        a strong tNCS spike: `uc_*` moments must match regardless of space-group label,
        and `uc_robust_kurtosis` must resist extreme secondary spikes.
        """
        rng = np.random.default_rng(7)
        g_pmmm = gemmi.FloatGrid(48, 48, 48)
        g_pmmm.set_unit_cell(gemmi.UnitCell(48.0, 52.0, 56.0, 90.0, 90.0, 90.0))
        g_pmmm.spacegroup = gemmi.find_spacegroup_by_name("P m m m")
        np.array(g_pmmm, copy=False)[:] = rng.normal(
            0.0, 1.0, size=(48, 48, 48)
        ).astype(np.float32)
        g_pmmm.set_points_around(gemmi.Position(0.0, 0.0, 0.0), radius=2.0, value=40.0)
        g_pmmm.symmetrize_avg()

        # Mis-assign space group as P 1 on an identical copy of the map
        g_p1 = g_pmmm.clone()
        g_p1.spacegroup = gemmi.find_spacegroup_by_name("P 1")

        res_pmmm = interpolate_and_normalize_patterson(
            g_pmmm, grid_size=(64, 64, 64), return_unit_cell_values=True
        )
        res_p1 = interpolate_and_normalize_patterson(
            g_p1, grid_size=(64, 64, 64), return_unit_cell_values=True
        )
        uc_pmmm = calc_unit_cell_and_asu_descriptors(
            res_pmmm.unit_cell_non_origin, res_pmmm.asu_non_origin
        )
        uc_p1 = calc_unit_cell_and_asu_descriptors(
            res_p1.unit_cell_non_origin, res_p1.asu_non_origin
        )

        self.assertAlmostEqual(uc_pmmm["uc_kurtosis"], uc_p1["uc_kurtosis"], places=5)
        self.assertAlmostEqual(uc_pmmm["uc_skew"], uc_p1["uc_skew"], places=5)
        self.assertAlmostEqual(uc_pmmm["uc_iqr"], uc_p1["uc_iqr"], places=5)

        # Inject a 25-sigma pseudo-translation spike and verify uc_robust_kurtosis stays bounded
        spiked = res_p1.unit_cell_non_origin.copy()
        spiked[:10] = 25.0
        uc_spiked = calc_unit_cell_and_asu_descriptors(spiked)
        self.assertGreater(uc_spiked["max_secondary_peak"], 24.0)
        self.assertLess(
            uc_spiked["uc_robust_kurtosis"], 0.25 * uc_spiked["uc_kurtosis"]
        )

    def test_end_to_end_metadata_free_tree_training_and_inference(self):
        """
        Generate metadata-free .npy maps across 25%-80% solvent content, extract
        all 55 descriptors, train RF + HistGBR models via `train_descriptors.py`,
        and run unified inference via `predict_solvent_content.py`.
        """
        rng = np.random.default_rng(99)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            cx = np.arange(64, dtype=np.float32) - 32.0
            r = np.sqrt(
                cx[:, None, None] ** 2 + cx[None, :, None] ** 2 + cx[None, None, :] ** 2
            )

            map_list_lines = []
            train_lines = []
            val_lines = []

            for i in range(24):
                solv_pct = 26.0 + (54.0 * i / 23.0)
                solv_frac = solv_pct / 100.0
                # Simulate packing contrast controlled by solvent fraction
                decay_len = 50.0 * (1.0 - 0.75 * solv_frac)
                bg_floor = max(0.05, 1.0 - 1.1 * solv_frac)
                envelope = bg_floor + (1.0 - bg_floor) * np.exp(
                    -((np.maximum(0.0, r - 6.0) / decay_len) ** 2)
                )
                sim_map = (rng.normal(0.0, 1.0, size=(64, 64, 64)) * envelope).astype(
                    np.float32
                )
                sim_map[32, 32, 32] = 30.0 * (1.0 + solv_frac)
                npy_path = tmp_p / f"sim{i:02d}.npy"
                np.save(npy_path, sim_map.astype(np.float16))
                map_list_lines.append(str(npy_path))
                if i % 4 == 0:
                    val_lines.append(f"sim{i:02d} {solv_pct:.2f} {npy_path}")
                else:
                    train_lines.append(f"sim{i:02d} {solv_pct:.2f} {npy_path}")

            in_list = tmp_p / "maps.txt"
            desc_file = tmp_p / "descriptors.txt"
            meta_tsv = tmp_p / "map_metadata.tsv"
            train_file = tmp_p / "train.txt"
            val_file = tmp_p / "val.txt"
            model_joblib = tmp_p / "descriptor_model.joblib"
            preds_txt = tmp_p / "val_preds.txt"

            in_list.write_text("\n".join(map_list_lines) + "\n", encoding="utf-8")
            train_file.write_text("\n".join(train_lines) + "\n", encoding="utf-8")
            val_file.write_text("\n".join(val_lines) + "\n", encoding="utf-8")

            # Also write standard indexing/scaling diffraction metadata table to test combined training + ablation
            meta_rows = [
                "name\tnpy_path\torigin_to_sigma\tasu_volume\tcell_volume\tasu_equiv_radius\t"
                "cell_min_len\tcell_mid_len\tcell_max_len\tcell_anisotropy\tspacegroup_number\t"
                "point_group_order\tn_symops\tnative_d_min\tused_d_min\td_max\twilson_b_est\t"
                "low_res_intensity_ratio\tacentric_e2_minus_1\tmean_e4"
            ]
            for i in range(24):
                solv_pct = 26.0 + (54.0 * i / 23.0)
                d_min_sim = 1.4 + 2.0 * (solv_pct / 100.0)
                asu_v = 25000.0 / (1.0 - solv_pct / 100.0)
                cell_v = 4.0 * asu_v
                r_eq = ((3.0 * asu_v) / (4.0 * np.pi)) ** (1.0 / 3.0)
                wb = 15.0 + 35.0 * (solv_pct / 100.0)
                meta_rows.append(
                    f"sim{i:02d}\t{tmp_p / f'sim{i:02d}.npy'}\t45.0\t{asu_v:.1f}\t{cell_v:.1f}\t"
                    f"{r_eq:.2f}\t45.0\t60.0\t80.0\t1.78\t19\t4\t4\t{d_min_sim:.2f}\t3.50\t40.0\t"
                    f"{wb:.1f}\t0.45\t0.74\t2.05"
                )
            meta_tsv.write_text("\n".join(meta_rows) + "\n", encoding="utf-8")

            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "generate_descriptors.py"),
                    "--input",
                    str(in_list),
                    "--output",
                    str(desc_file),
                    "--grid-size",
                    "64",
                    "--workers",
                    "2",
                ],
                check=True,
            )

            # Test both combined (Patterson + Diffraction metadata) and Patterson-only modes
            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "train_descriptors.py"),
                    str(train_file),
                    str(val_file),
                    "--descriptors",
                    str(desc_file),
                    "--feature-set",
                    "patterson_only",
                    "--perm-repeats",
                    "0",
                    "--output-model",
                    str(tmp_p / "patt_only.joblib"),
                    "--grid-size",
                    "64",
                ],
                check=True,
            )

            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "train_descriptors.py"),
                    str(train_file),
                    str(val_file),
                    "--descriptors",
                    str(desc_file),
                    "--map-metadata",
                    str(meta_tsv),
                    "--perm-repeats",
                    "2",
                    "--output-model",
                    str(model_joblib),
                    "--predictions-out",
                    str(preds_txt),
                    "--grid-size",
                    "64",
                ],
                check=True,
            )
            self.assertTrue(model_joblib.is_file())
            val_rows = [
                ln.split()
                for ln in preds_txt.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            yt = np.array([float(r[1]) for r in val_rows])
            yp = np.array([float(r[2]) for r in val_rows])
            self.assertGreater(float(np.corrcoef(yt, yp)[0, 1]), 0.90)

            # Unified inference on both a raw .npy and (if available) a real .mtz
            target_infer = str(RNASE_MTZ) if RNASE_MTZ.is_file() else map_list_lines[0]
            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "predict_solvent_content.py"),
                    target_infer,
                    str(model_joblib),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            out_line = proc.stdout.strip()
            self.assertIn(":", out_line)
            pred_val = float(out_line.split(":")[-1].strip())
            self.assertGreater(pred_val, 10.0)
            self.assertLess(pred_val, 95.0)

    @unittest.skipUnless(RNASE_MTZ.is_file(), "CCP4 rnase18.mtz not present")
    def test_diffraction_and_cell_metadata_descriptors_on_mtz(self):
        """
        Verify standard pre-phasing diffraction/cell metadata (native_d_min,
        wilson_b_est, low_res_intensity_ratio, log_asu_volume, sorted cell edges,
        spacegroup_number) are accurately extracted alongside Patterson descriptors.
        """
        desc = extract_descriptors_for_file(str(RNASE_MTZ), grid_size=(64, 64, 64))
        self.assertEqual(len(DESCRIPTOR_COLUMNS), 70)
        self.assertEqual(len(PATTERSON_ONLY_COLUMNS), 55)
        self.assertEqual(len(DIFFRACTION_METADATA_COLUMNS), 15)

        self.assertAlmostEqual(desc["native_d_min"], 1.80, delta=0.05)
        self.assertGreater(desc["wilson_b_est"], 8.0)
        self.assertLess(desc["wilson_b_est"], 45.0)
        self.assertEqual(desc["spacegroup_number"], 19.0)
        self.assertEqual(desc["point_group_order"], 4.0)
        self.assertAlmostEqual(desc["cell_min_len"], 38.79, delta=0.05)
        self.assertAlmostEqual(desc["cell_max_len"], 78.32, delta=0.05)
        self.assertGreater(desc["asu_equiv_radius"], 20.0)
        self.assertGreater(desc["mean_e4"], 1.4)


if __name__ == "__main__":
    unittest.main()
