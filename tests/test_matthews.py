from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from getsolv import matthews_probabilities  # noqa: E402

# Reference output of CCP4 9 matthews_coef (P(reso) column, 2 decimals) for
# CELL 60 70 80 90 90 90 / SYMM P212121 / MOLW <mw> / RESO <d_min> / AUTO.
ASU_VOLUME = 60 * 70 * 80 / 4
CCP4_REFERENCE = {
    # (mw, d_min): [(nmol, %solvent, P(reso)), ...]
    (25000, 1.0): [(1, 63.42, 0.18), (2, 26.83, 0.82)],
    (25000, 1.4): [(1, 63.42, 0.67), (2, 26.83, 0.33)],
    (25000, 1.7): [(1, 63.42, 0.88), (2, 26.83, 0.12)],
    (25000, 2.0): [(1, 63.42, 0.95), (2, 26.83, 0.05)],
    (25000, 3.0): [(1, 63.42, 0.98), (2, 26.83, 0.02)],
    (22000, 1.5): [(1, 67.81, 0.01), (2, 35.61, 0.98), (3, 3.42, 0.01)],
    (22000, 2.0): [(1, 67.81, 0.09), (2, 35.61, 0.91), (3, 3.42, 0.00)],
    (22000, 2.5): [(1, 67.81, 0.20), (2, 35.61, 0.79), (3, 3.42, 0.01)],
    (22000, 3.0): [(1, 67.81, 0.36), (2, 35.61, 0.62), (3, 3.42, 0.02)],
}


class TestMatthewsMatchesCCP4(unittest.TestCase):
    def test_probabilities_match_ccp4_matthews_coef(self):
        for (mw, d_min), expected in CCP4_REFERENCE.items():
            with self.subTest(mw=mw, d_min=d_min):
                got = matthews_probabilities(mw, ASU_VOLUME, d_min=d_min)
                self.assertEqual([g[0] for g in got], [e[0] for e in expected])
                for (_, _, solv, p), (_, ref_solv, ref_p) in zip(got, expected):
                    self.assertAlmostEqual(solv, ref_solv, delta=0.1)
                    self.assertAlmostEqual(p, ref_p, delta=0.006)

    def test_probabilities_are_normalised_without_resolution(self):
        got = matthews_probabilities(25000, ASU_VOLUME, d_min=None)
        self.assertAlmostEqual(sum(g[3] for g in got), 1.0, places=9)
        self.assertEqual(max(got, key=lambda g: g[3])[0], 1)


if __name__ == "__main__":
    unittest.main()
