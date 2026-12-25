import argparse
from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from build_dataset import (  # noqa: E402
    build_parser,
    cells_similar,
    cluster_crystal_forms,
    connected_components,
    family_weights,
    find_local_files,
    find_hub_clusters,
    parse_entry,
    quality_filter,
    reduced_primitive_cell,
    select_diverse,
)


def _entry(eid, cell, sg="P 21 21 21", solv=50.0, res=2.0, rfree=0.22, d_low=40.0,
           entities=(("A" * 120, 1),), twin=False, modelled=(300, 290)):
    return {
        "rcsb_id": eid,
        "cell": dict(zip(("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma"), cell)),
        "symmetry": {"space_group_name_H_M": sg, "Int_Tables_number": None},
        "exptl_crystal": [{"density_percent_sol": solv, "density_Matthews": 2.5}],
        "refine": [{"ls_d_res_high": res, "ls_R_factor_R_free": rfree}],
        "reflns": [{"d_resolution_low": d_low}],
        "pdbx_reflns_twin": [{"fraction": 0.3}] if twin else None,
        "pdbx_deposit_group": None,
        "rcsb_accession_info": {"initial_release_date": "2020-01-01T00:00:00Z"},
        "rcsb_entry_info": {
            "molecular_weight": 30.0,
            "deposited_polymer_monomer_count": modelled[0],
            "deposited_modeled_polymer_monomer_count": modelled[1],
            "deposited_polymer_entity_instance_count": 1,
            "polymer_composition": "homomeric protein",
        },
        "polymer_entities": [
            {
                "rcsb_id": f"{eid}_{i + 1}",
                "entity_poly": {"pdbx_seq_one_letter_code_can": seq, "rcsb_entity_polymer_type": "Protein"},
                "rcsb_polymer_entity_container_identifiers": {"asym_ids": ["A"] * n},
            }
            for i, (seq, n) in enumerate(entities)
        ],
    }


def _select_args(**overrides):
    args = build_parser().parse_args(["select"])
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


class TestCrystalForms(unittest.TestCase):
    def test_centred_and_primitive_settings_reduce_to_same_cell(self):
        """C2 cell and its primitive equivalent must compare as the same crystal form."""
        import math
        a, b, c, beta = 112.463, 52.731, 44.299, 102.81
        c2 = reduced_primitive_cell((a, b, c, 90, beta, 90), "C")
        # Explicit primitive basis of the same lattice: a' = (a+b)/2, b' = (-a+b)/2, c' = c.
        va = (a / 2, b / 2, 0.0)
        vb = (-a / 2, b / 2, 0.0)
        vc = (c * math.cos(math.radians(beta)), 0.0, c * math.sin(math.radians(beta)))
        norm = lambda v: math.sqrt(sum(x * x for x in v))
        ang = lambda u, v: math.degrees(math.acos(sum(x * y for x, y in zip(u, v)) / (norm(u) * norm(v))))
        prim = (norm(va), norm(vb), norm(vc), ang(vb, vc), ang(va, vc), ang(va, vb))
        self.assertFalse(cells_similar(c2, prim, 0.01, 0.01))  # unreduced primitive cell differs...
        self.assertTrue(cells_similar(c2, reduced_primitive_cell(prim, "P"), 0.01, 0.01))  # ...until reduced

    def test_near_90_angle_type_flip_is_similar(self):
        self.assertTrue(cells_similar((50, 60, 70, 89.8, 90, 90), (50, 60, 70, 90.2, 90, 90), 0.03, 0.05))

    def test_different_cells_not_similar(self):
        self.assertFalse(cells_similar((50, 60, 70, 90, 90, 90), (50, 60, 80, 90, 90, 90), 0.03, 0.05))

    def test_leader_clustering_collapses_soaks_keeps_new_lattice(self):
        clusters = {"X_1": 0}
        recs = []
        for i, (cell, res) in enumerate([
            ((50.0, 60.0, 70.0, 90, 90, 90), 2.0),
            ((50.3, 60.2, 70.4, 90, 90, 90), 1.5),   # same form, better resolution
            ((50.1, 59.9, 69.8, 90, 90, 90), 2.5),   # same form
            ((80.0, 90.0, 40.0, 90, 90, 90), 2.0),   # different form
        ]):
            e = _entry(f"E{i}", cell, res=res)
            e["polymer_entities"][0]["rcsb_id"] = "X_1"
            rec, reason = parse_entry(e, clusters, 20)
            self.assertEqual(reason, "ok")
            recs.append(rec)
        forms = cluster_crystal_forms(recs, 0.03, 0.05)
        self.assertEqual(sorted(len(f) for f in forms), [1, 3])
        big = max(forms, key=len)
        self.assertEqual(big[0]["id"], "E1")  # best-resolution entry is the representative

    def test_enantiomorph_space_groups_share_lattice_key(self):
        a, _ = parse_entry(_entry("A1", (79, 79, 38, 90, 90, 90), sg="P 43 21 2"), {}, 20)
        b, _ = parse_entry(_entry("B1", (79, 79, 38, 90, 90, 90), sg="P 41 21 2"), {}, 20)
        self.assertEqual(a["lattice_key"], b["lattice_key"])


class TestFiltersAndSelection(unittest.TestCase):
    def test_quality_filter_reasons(self):
        args = _select_args()
        cases = [
            (dict(), None),
            (dict(solv=None), "no_header_solvent"),
            (dict(rfree=0.35), "rfree"),
            (dict(rfree=None), "no_rfree"),
            (dict(d_low=8.0), "low_res_limit"),
            (dict(twin=True), "twinned"),
            (dict(modelled=(300, 200)), "modelled_fraction"),
            (dict(res=3.8), "resolution"),
        ]
        for kw, expected in cases:
            rec, reason = parse_entry(_entry("Q1", (50, 60, 70, 90, 90, 90), **kw), {}, 20)
            self.assertEqual(reason, "ok")
            self.assertEqual(quality_filter(rec, args), expected, kw)

    def test_peptide_only_rejected_at_parse(self):
        rec, reason = parse_entry(_entry("P1", (20, 20, 20, 90, 90, 90), entities=(("ACDEFG", 1),)), {}, 20)
        self.assertIsNone(rec)
        self.assertEqual(reason, "peptide_only")

    def test_composition_uses_sorted_cluster_ids(self):
        e = _entry("C1", (50, 60, 70, 90, 90, 90), entities=(("A" * 50, 1), ("G" * 50, 2)))
        rec, _ = parse_entry(e, {"C1_1": 7, "C1_2": 3}, 20)
        self.assertEqual(rec["composition"], ("3", "7"))

    def test_select_diverse_keeps_best_and_spreads_solvent(self):
        reps = []
        for i, solv in enumerate([50, 51, 52, 30, 75]):
            rec, _ = parse_entry(_entry(f"D{i}", (50, 60, 70, 90, 90, 90), solv=solv, res=1.5 + 0.1 * i), {}, 20)
            reps.append(rec)
        kept = {r["id"] for r in select_diverse(reps, 3)}
        self.assertEqual(kept, {"D0", "D3", "D4"})

    def test_connected_components_link_shared_clusters(self):
        comp = connected_components([("1", "2"), ("2", "3"), ("4",)])
        self.assertEqual(comp[("1", "2")], comp[("2", "3")])
        self.assertNotEqual(comp[("1", "2")], comp[("4",)])

    def test_hub_clusters_do_not_link_unrelated_antigens(self):
        # "fab" pairs with many antigens; "x" and "y" are unrelated antigens.
        comps = [("fab", f"ag{i}") for i in range(30)] + [("fab", "x"), ("fab", "y"), ("fab",), ("x",)]
        hubs = find_hub_clusters(comps, 20)
        self.assertEqual(set(hubs), {"fab"})
        comp = connected_components(comps, hubs)
        self.assertNotEqual(comp[("fab", "x")], comp[("fab", "y")])
        self.assertEqual(comp[("fab", "x")], comp[("x",)])  # still linked through the non-hub antigen
        self.assertNotEqual(comp[("fab",)], comp[("fab", "x")])
        # Without hub detection everything collapses into one component.
        self.assertEqual(len(set(connected_components(comps).values())), 1)

    def test_hub_detection_disabled(self):
        self.assertEqual(find_hub_clusters([("a", "b")], 0), {})


class TestTrainingWeights(unittest.TestCase):
    def test_family_weights_sqrt_downweighting(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.tsv"
            rows = ["pdb_code\tfamily"] + [f"a{i:03d}\tF1" for i in range(4)] + ["b000\tF2"]
            manifest.write_text("\n".join(rows) + "\n")
            names = ["a000", "a001", "a002", "a003", "b000", "zzzz"]
            w = family_weights(names, manifest, power=0.5)
            self.assertAlmostEqual(sum(w) / len(w), 1.0)
            self.assertAlmostEqual(w[0] / w[4], 0.5)       # 1/sqrt(4) vs 1/sqrt(1)
            self.assertAlmostEqual(w[4], w[5])              # missing entry = singleton family
            w1 = family_weights(names, manifest, power=1.0)
            self.assertAlmostEqual(sum(w1[:4]), w1[4])      # power=1: equal total weight per family

    def test_binned_kde_matches_exact(self):
        import numpy as np
        try:
            from train_descriptors import binned_gaussian_kde
        except ImportError as exc:  # heavy optional deps
            self.skipTest(str(exc))
        rng = np.random.default_rng(0)
        y = np.clip(rng.normal(50, 10, 3000), 15, 90)
        exact = np.mean(np.exp(-0.5 * ((y[:, None] - y[None, :]) / 4.0) ** 2), axis=1)
        approx = binned_gaussian_kde(y, 4.0)
        self.assertLess(np.max(np.abs(approx - exact) / exact), 1e-3)


class TestLocalMirror(unittest.TestCase):
    def test_find_local_files_prefers_pdb_format_and_wwpdb_sf_names(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel in ("pdb/0i/pdb10id.ent.gz", "mmCIF/0i/10id.cif.gz", "mmCIF/0i/10ie.cif.gz",
                        "sf/0i/r10idsf.ent.gz", "sf/0i/10ie-sf.cif.gz"):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_bytes(b"x")
            coords, sfs = [root / "pdb", root / "mmCIF"], [root / "sf"]
            c, f = find_local_files("10id", coords, sfs)
            self.assertEqual((c.name, f.name), ("pdb10id.ent.gz", "r10idsf.ent.gz"))
            c, f = find_local_files("10ie", coords, sfs)    # mmCIF-only entry, PDBe-style SF name
            self.assertEqual((c.name, f.name), ("10ie.cif.gz", "10ie-sf.cif.gz"))
            self.assertEqual(find_local_files("10ig", coords, sfs), (None, None))

    def test_link_uses_local_files_and_downloads_only_missing_kinds(self):
        import tempfile
        from unittest import mock
        import build_dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1al0: both local; 7al9: local SF only; 2bc4: nothing local; 3xx1: 404 for SF
            for rel in ("mmCIF/al/1al0.cif.gz", "structure_factors/al/r1al0sf.ent.gz",
                        "structure_factors/al/r7al9sf.ent.gz"):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_bytes(b"local")
            ids = root / "ids.txt"
            ids.write_text("1al0\n7al9\n2bc4\n3xx1\n")
            out = root / "out"
            fetched = []

            def fake_http(url, payload=None, timeout=0, retries=0):
                fetched.append(url.rsplit("/", 1)[-1])
                if url.endswith("3XX1-sf.cif.gz"):
                    raise build_dataset.urllib.error.HTTPError(url, 404, "nf", {}, None)
                return b"remote"

            args = build_parser().parse_args([
                "link", "--ids-file", str(ids), "--out-dir", str(out), "--workers", "1",
                "--coord-root", str(root / "mmCIF"), "--sf-root", str(root / "structure_factors"),
            ])
            with mock.patch.object(build_dataset, "_http", fake_http):
                args.func(args)

            self.assertEqual(sorted(fetched), ["2BC4-sf.cif.gz", "2BC4.cif.gz", "3XX1-sf.cif.gz",
                                               "3XX1.cif.gz", "7AL9.cif.gz"])
            coords = (out / "coord_files.txt").read_text().split()
            sfs = (out / "sf_files.txt").read_text().split()
            self.assertEqual([Path(c).name for c in coords], ["1al0.cif.gz", "7al9.cif.gz", "2bc4.cif.gz"])
            self.assertEqual([Path(f).name for f in sfs], ["1al0.cif.gz", "7al9.cif.gz", "2bc4.cif.gz"])
            self.assertEqual(Path(coords[0]), (root / "mmCIF/al/1al0.cif.gz").resolve())
            self.assertTrue(Path(sfs[1]).is_symlink())
            self.assertEqual(Path(sfs[2]).read_bytes(), b"remote")
            self.assertEqual((out / "missing_ids.txt").read_text().split(), ["3xx1"])


if __name__ == "__main__":
    unittest.main()
