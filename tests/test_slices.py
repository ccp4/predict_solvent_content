from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import gemmi
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from patterson_slices import (
    detect_harker_or_midcell_fractions,
    extract_12_slices_from_grid,
)
from slicesolv import MultiSlice2DNet

RNASE_MTZ = Path("/opt/xtal/ccp4-9/examples/rnase/rnase18.mtz")
GERE_MTZ = Path("/opt/xtal/ccp4-9/examples/tutorial/results/gere_nat.mtz")


class TestMultiSlice2DPipeline(unittest.TestCase):
    def test_automatic_screw_axis_harker_detection(self):
        """Verify Harker section offsets across orthorhombic, tetragonal, trigonal, hexagonal, and P1."""
        self.assertEqual(
            detect_harker_or_midcell_fractions(gemmi.find_spacegroup_by_name("P 21 21 21")),
            (0.5, 0.5, 0.5),
        )
        self.assertEqual(
            detect_harker_or_midcell_fractions(gemmi.find_spacegroup_by_name("P 41 21 2")),
            (0.5, 0.5, 0.25),
        )
        h_p31 = detect_harker_or_midcell_fractions(gemmi.find_spacegroup_by_name("P 31 2 1"))
        self.assertAlmostEqual(h_p31[2], 1.0 / 3.0, places=5)
        h_p61 = detect_harker_or_midcell_fractions(gemmi.find_spacegroup_by_name("P 61"))
        self.assertAlmostEqual(h_p61[2], 1.0 / 6.0, places=5)
        self.assertEqual(
            detect_harker_or_midcell_fractions(gemmi.find_spacegroup_by_name("P 1")),
            (0.5, 0.5, 0.5),
        )

    def test_large_cell_unclipped_harker_plane_and_origin_masking(self):
        """
        Build a giant monoclinic P 1 21 1 cell with b = 220 A (where b/2 = 110 A lies
        far outside a 128 A Cartesian box) and verify Slice 7 (v = 0.5 Harker plane)
        captures the Harker peak at y = 110 A while central slices mask [64, 64] to 0.
        """
        grid = gemmi.FloatGrid(64, 220, 64)
        grid.set_unit_cell(gemmi.UnitCell(60.0, 220.0, 60.0, 90.0, 104.0, 90.0))
        sg = gemmi.find_spacegroup_by_name("P 1 21 1")
        grid.spacegroup = gemmi.find_spacegroup_by_name("P 1 2/m 1")

        # Strong origin peak at (0, 0, 0) + strong Harker peak on v = 0.5 (y = 110 A)
        grid.set_points_around(gemmi.Position(0.0, 0.0, 0.0), radius=2.5, value=80.0)
        harker_pos = grid.unit_cell.orthogonalize(gemmi.Fractional(0.15, 0.5, -0.10))
        grid.set_points_around(harker_pos, radius=3.0, value=25.0)
        grid.symmetrize_max()

        slices, res = extract_12_slices_from_grid(
            grid, crystal_sg=sg, slice_size=128, grid_spacing=1.0, origin_mask_radius=4.0
        )
        self.assertEqual(slices.shape, (12, 128, 128))
        self.assertGreater(res.origin_to_sigma, 15.0)

        # Central icosahedral slices (0..5) pass through (0,0,0), which is masked to 0.0 at [64, 64]
        for ch in range(6):
            self.assertAlmostEqual(float(slices[ch, 64, 64]), 0.0, places=4)

        # Slice 7 (6 + 1, fractional v = 0.5 Harker plane at y = 110 A) must capture the strong Harker peak!
        self.assertGreater(float(np.max(slices[7])), 8.0)

    def test_multislice_2d_within_family_permutation_invariance(self):
        """
        Permuting views within Family 0 (0..5), Family 1 (6..8), and Family 2 (9..11)
        must yield identical predictions in eval() mode.
        """
        model = MultiSlice2DNet()
        model.eval()
        x = torch.randn(2, 12, 64, 64)
        meta = torch.randn(2, 17)

        perm = [3, 5, 0, 4, 1, 2, 8, 6, 7, 11, 9, 10]
        x_perm = x[:, perm, :, :]
        with torch.no_grad():
            y1 = model(x, meta)
            y2 = model(x_perm, meta)
        self.assertTrue(torch.allclose(y1, y2, atol=1e-5))

    @unittest.skipUnless(RNASE_MTZ.is_file() and GERE_MTZ.is_file(), "CCP4 example MTZs not present")
    def test_end_to_end_generate_slices_train_and_inference(self):
        """
        Verify generate_slices.py produces ~393 KB (12, 128, 128) float16 stacks,
        trains MultiSlice2DNet (`slicesolv`) on GPU, and runs unified inference.
        """
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            in_list = tmp_p / "mtzs.txt"
            in_list.write_text(f"{RNASE_MTZ}\n{GERE_MTZ}\n", encoding="utf-8")
            meta_tsv = tmp_p / "slice_metadata.tsv"

            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "generate_slices.py"),
                    str(in_list),
                    "--output-dir",
                    str(tmp_p),
                    "--metadata-out",
                    str(meta_tsv),
                ],
                check=True,
            )

            rnase_npy = tmp_p / "rnase18.npy"
            self.assertTrue(rnase_npy.is_file())
            arr = np.load(rnase_npy)
            self.assertEqual(arr.shape, (12, 128, 128))
            self.assertEqual(arr.dtype, np.float16)
            # 12 * 128 * 128 * 2 bytes = 393,216 bytes (~384 KB vs 4.2 MB for 128^3 and 67.1 MB for 256^3)
            self.assertLess(rnase_npy.stat().st_size, 405_000)

            tr_txt = tmp_p / "train.txt"
            va_txt = tmp_p / "val.txt"
            tr_txt.write_text(
                f"rnase18 46.7 {tmp_p / 'rnase18.npy'}\n"
                f"gere_nat 52.0 {tmp_p / 'gere_nat.npy'}\n",
                encoding="utf-8",
            )
            va_txt.write_text(f"gere_nat 52.0 {tmp_p / 'gere_nat.npy'}\n", encoding="utf-8")

            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "train.py"),
                    str(tr_txt),
                    str(va_txt),
                    "slicesolv",
                    "--map-metadata",
                    str(meta_tsv),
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

            best_ckpt = tmp_p / "models" / "best_slicesolv.pt"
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


if __name__ == "__main__":
    unittest.main()
