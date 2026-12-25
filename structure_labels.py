#!/usr/bin/env python3
"""
Structural labels per crystal, from the deposited coordinates, for probing learned Patterson embeddings and
training models on new targets. Only training and validation splits are processed; the test split is refused.

Per crystal (protein polymer chains only; the dataset excludes nucleic acids):
  composition   n_chains, n_entities, heteromer, protomer_residues (SEQRES, one copy of each entity),
                disorder_frac (1 - modelled / SEQRES residues), ligand_mass_frac, has_metal, max_ligand_z,
                has_glycan
  secondary     frac_helix, frac_strand, frac_coil (3-state DSSP via pydssp on modelled backbones),
                mean_helix_len, mean_strand_len (residues per segment)
  shape         chain_rg, chain_asphericity, chain_elongation (sqrt of largest/smallest principal moment),
                chain_dmax: residue-weighted means over chains, from C-alpha atoms
  symmetry      has_tncs (two copies of an entity related by a near-pure translation, i.e. rotation within
                10 deg of a crystallographic rotation), ncs_max_fold, has_ncs2, has_ncs3 (proper NCS rotations
                between copies within the ASU: angle within 4 deg of 360/n and screw translation under 2.5 A)
  packing       contact_partners (distinct neighbouring chains, crystal images included, per chain; C-alpha
                within 8 A, at least 3 pairs), crystal_contact_frac (residues with a C-alpha within 8 A of a
                symmetry image)
  annotation    cath_domains (C.A.T.H codes), cath_class_main, pfam (SIFTS), joined with ';'

Also writes <out>.chains.npz: C-alpha coordinates and sequence of each crystal's largest chain, for TM-score
benchmarks.

  python structure_labels.py --split ~/training_data.txt ~/validation_data.txt \
      --coord-files ~/dataset_outdir/coord_files.txt --sifts-dir dataset_build/sifts \
      --out dataset_build/structure_labels.tsv --workers 40
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

METALS = {"LI", "NA", "MG", "K", "CA", "MN", "FE", "CO", "NI", "CU", "ZN", "SR", "CD", "CS", "BA", "HG", "PB", "PT",
          "AU", "AG", "PD", "IR", "OS", "RU", "RH", "W", "MO", "V", "CR", "GD", "TB", "YB", "LU", "SM", "EU", "U",
          "TL", "GA", "IN", "AL", "Y", "LA", "CE", "PR", "ND", "HO", "ER", "TM", "DY", "ZR", "HF", "SB", "BI"}
GLYCANS = {"NAG", "NDG", "MAN", "BMA", "FUC", "FUL", "GAL", "GLA", "GLC", "BGC", "SIA", "XYS", "A2G", "NGA", "MMA"}
WATERS = {"HOH", "WAT", "DOD", "H2O"}
TNCS_MAX_DEG = 10.0
NCS_FOLD_TOL_DEG = 4.0
NCS_MAX_SCREW = 2.5        # A: a proper (point-group) NCS operator is a pure rotation, with no screw translation
NCS_MAX_RMSD = 3.0
CONTACT_CA = 8.0
MIN_SS_RESIDUES = 10

COLUMNS = ["pdb", "n_chains", "n_entities", "heteromer", "protomer_residues", "disorder_frac", "ligand_mass_frac",
           "has_metal", "max_ligand_z", "has_glycan", "frac_helix", "frac_strand", "frac_coil", "mean_helix_len",
           "mean_strand_len", "chain_rg", "chain_asphericity", "chain_elongation", "chain_dmax", "has_tncs",
           "ncs_max_fold", "has_ncs2", "has_ncs3", "contact_partners", "crystal_contact_frac", "cath_domains",
           "cath_class_main", "pfam", "error"]


# --------------------------------------------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------------------------------------------

def _rotation_angle(r: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(r) - 1.0) / 2.0))))


def _screw(r: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    """Translation along the rotation axis of the operator y = R x + t (0 for a pure rotation)."""
    w, v = np.linalg.eig(r)
    axis = np.real(v[:, int(np.argmin(np.abs(w - 1.0)))])
    t = y.mean(0) - r @ x.mean(0)
    return float(abs(t @ axis))


def _kabsch(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
    """Rotation R minimising |R (x - cx) - (y - cy)|, and the RMSD after fitting."""
    xc, yc = x - x.mean(0), y - y.mean(0)
    u, _s, vt = np.linalg.svd(xc.T @ yc)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    rmsd = float(np.sqrt(((xc @ r.T - yc) ** 2).sum(1).mean()))
    return r, rmsd


def _cartesian_cryst_rotations(st) -> List[np.ndarray]:
    orth = np.array(st.cell.orth.mat.tolist())
    frac = np.linalg.inv(orth)
    sg = st.find_spacegroup()
    if sg is None:
        return [np.eye(3)]
    rots = []
    for op in sg.operations():
        r = orth @ (np.array(op.rot, dtype=np.float64) / op.DEN) @ frac
        if not any(np.allclose(r, q, atol=1e-3) for q in rots):
            rots.append(r)
    return rots


def _shape(ca: np.ndarray) -> Tuple[float, float, float, float]:
    c = ca - ca.mean(0)
    lam = np.sort(np.linalg.eigvalsh(c.T @ c / len(c)))[::-1]
    rg = float(math.sqrt(lam.sum()))
    asph = float((lam[0] - 0.5 * (lam[1] + lam[2])) / lam.sum())
    elong = float(math.sqrt(lam[0] / max(lam[2], 1e-6)))
    sub = ca if len(ca) <= 2000 else ca[np.linspace(0, len(ca) - 1, 2000).astype(int)]
    d2 = ((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1)
    return rg, asph, elong, float(math.sqrt(d2.max()))


def _runs(ss: np.ndarray, state: str) -> List[int]:
    out, n = [], 0
    for s in ss:
        if s == state:
            n += 1
        elif n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


# --------------------------------------------------------------------------------------------------------------
# per-crystal labels
# --------------------------------------------------------------------------------------------------------------

def crystal_labels(pdb: str, path: str) -> Tuple[Dict[str, object], Optional[Tuple[np.ndarray, str]]]:
    import gemmi
    import pydssp

    st = gemmi.read_structure(path)
    st.setup_entities()
    st.remove_hydrogens()
    model = st[0]
    out: Dict[str, object] = {"pdb": pdb}

    # Protein polymer chains, grouped by entity.
    ent_of_sub = {}
    seqres_len = {}
    for ent in st.entities:
        if ent.entity_type == gemmi.EntityType.Polymer and ent.polymer_type in (
                gemmi.PolymerType.PeptideL, gemmi.PolymerType.PeptideD):
            for sc in ent.subchains:
                ent_of_sub[sc] = ent.name
            seqres_len[ent.name] = len(ent.full_sequence)
    chains = []  # (entity, chain name, residues list)
    for ch in model:
        poly = ch.get_polymer()
        if len(poly) and poly.subchain_id() in ent_of_sub:
            chains.append((ent_of_sub[poly.subchain_id()], ch.name, poly))
    if not chains:
        raise ValueError("no protein chains")
    ents = sorted({e for e, _, _ in chains})
    out["n_chains"] = len(chains)
    out["n_entities"] = len(ents)
    out["heteromer"] = int(len(ents) > 1)
    out["protomer_residues"] = int(sum(seqres_len.get(e, 0) for e in ents))

    # Backbone, secondary structure, shape.
    n_model, n_seqres, n_h, n_e = 0, 0, 0, 0
    helix_runs, strand_runs, shapes, weights = [], [], [], []
    ca_by_chain: Dict[str, Dict[str, np.ndarray]] = {}
    largest = None
    for ent, name, poly in chains:
        bb, keys, seq = [], [], []
        for r in poly:
            atoms = [r.find_atom(a, "*") for a in ("N", "CA", "C", "O")]
            if all(atoms):
                bb.append([[a.pos.x, a.pos.y, a.pos.z] for a in atoms])
                keys.append(f"{r.seqid.num}{r.seqid.icode}")
                seq.append(gemmi.find_tabulated_residue(r.name).one_letter_code.upper()
                           if gemmi.find_tabulated_residue(r.name) else "X")
        n_seqres += seqres_len.get(ent, len(poly))
        if len(bb) < MIN_SS_RESIDUES:  # peptides: pydssp fails on very short chains
            continue
        bb = np.array(bb, dtype=np.float32)
        ss = pydssp.assign(bb, out_type="c3")
        n_model += len(bb)
        n_h += int((ss == "H").sum())
        n_e += int((ss == "E").sum())
        helix_runs += _runs(ss, "H")
        strand_runs += _runs(ss, "E")
        ca = bb[:, 1].astype(np.float64)
        if len(ca) >= 20:
            shapes.append(_shape(ca))
            weights.append(len(ca))
        ca_by_chain[name] = {"ent": ent, "keys": keys, "ca": ca}
        if largest is None or len(ca) > len(largest[0]):
            largest = (ca.astype(np.float32), "".join(c if c.isalpha() and c != " " else "X" for c in seq))
    if n_model == 0:
        raise ValueError("no complete backbones")
    out["disorder_frac"] = round(max(0.0, 1.0 - n_model / max(n_seqres, 1)), 4)
    out["frac_helix"] = round(n_h / n_model, 4)
    out["frac_strand"] = round(n_e / n_model, 4)
    out["frac_coil"] = round(1.0 - (n_h + n_e) / n_model, 4)
    out["mean_helix_len"] = round(float(np.mean(helix_runs)), 2) if helix_runs else 0.0
    out["mean_strand_len"] = round(float(np.mean(strand_runs)), 2) if strand_runs else 0.0
    if shapes:
        w = np.array(weights, dtype=np.float64)
        s = np.array(shapes)
        for k, col in enumerate(("chain_rg", "chain_asphericity", "chain_elongation", "chain_dmax")):
            out[col] = round(float((s[:, k] * w).sum() / w.sum()), 4)

    # Ligands.
    lig_mass, poly_mass, max_z, metal, glycan = 0.0, 0.0, 0, 0, 0
    for ch in model:
        for r in ch:
            if r.name in WATERS:
                continue
            m = sum(a.element.weight for a in r)
            if r.entity_type == gemmi.EntityType.Polymer:
                poly_mass += m
                continue
            lig_mass += m
            glycan |= int(r.name in GLYCANS)
            for a in r:
                max_z = max(max_z, a.element.atomic_number)
                metal |= int(a.element.name.upper() in METALS)
    out["ligand_mass_frac"] = round(lig_mass / max(lig_mass + poly_mass, 1e-6), 4)
    out["has_metal"] = metal
    out["max_ligand_z"] = max_z
    out["has_glycan"] = glycan

    # NCS / tNCS between copies of the same entity (pairs from the first two copies to all others).
    cryst = _cartesian_cryst_rotations(st)
    by_ent = defaultdict(list)
    for name, d in ca_by_chain.items():
        by_ent[d["ent"]].append(name)
    tncs, folds = 0, set()
    for names in by_ent.values():
        for i in names[:2]:
            for j in names:
                if j == i or (j in names[:2] and j < i):
                    continue
                a, b = ca_by_chain[i], ca_by_chain[j]
                pos_b = {k: n for n, k in enumerate(b["keys"])}
                common = [(n, pos_b[k]) for n, k in enumerate(a["keys"]) if k in pos_b]
                if len(common) < 20:
                    continue
                ia, ib = zip(*common)
                xa, xb = a["ca"][list(ia)], b["ca"][list(ib)]
                r, rmsd = _kabsch(xa, xb)
                if rmsd > NCS_MAX_RMSD:
                    continue
                if min(_rotation_angle(c.T @ r) for c in cryst) < TNCS_MAX_DEG:
                    tncs = 1
                    continue
                theta = _rotation_angle(r)
                if theta < TNCS_MAX_DEG or _screw(r, xa, xb) > NCS_MAX_SCREW:
                    continue
                n = int(round(360.0 / theta))
                if 2 <= n <= 12 and abs(theta - 360.0 / n) < NCS_FOLD_TOL_DEG:
                    folds.add(n)
    out["has_tncs"] = tncs
    out["ncs_max_fold"] = max(folds) if folds else 0
    out["has_ncs2"] = int(2 in folds or 4 in folds or 6 in folds)
    out["has_ncs3"] = int(3 in folds or 6 in folds)

    # Packing, from C-alpha atoms only.
    ca_st = gemmi.Structure()
    ca_st.cell = st.cell
    ca_st.spacegroup_hm = st.spacegroup_hm
    ca_model = gemmi.Model("1")
    for _ent, name, poly in chains:
        c = gemmi.Chain(name)
        for r in poly:
            a = r.find_atom("CA", "*")
            if a:
                nr = gemmi.Residue()
                nr.name, nr.seqid = r.name, r.seqid
                nr.add_atom(a)
                c.add_residue(nr)
        ca_model.add_chain(c)
    ca_st.add_model(ca_model)
    ca_st.setup_cell_images()
    ns = gemmi.NeighborSearch(ca_st[0], ca_st.cell, CONTACT_CA).populate()
    cs = gemmi.ContactSearch(CONTACT_CA)
    cs.ignore = gemmi.ContactSearch.Ignore.AdjacentResidues
    pair_counts: Dict[Tuple[str, str, int], int] = defaultdict(int)
    crystal_res = set()
    for hit in cs.find_contacts(ns):
        c1, c2 = hit.partner1.chain.name, hit.partner2.chain.name
        img = hit.image_idx
        # A pure lattice translation is reported as image 0; detect it from the stored (untranslated) distance.
        if img == 0 and abs(hit.partner1.atom.pos.dist(hit.partner2.atom.pos) - hit.dist) > 0.01:
            img = -1
        if c1 == c2 and img == 0:
            continue
        pair_counts[(c1, c2, img)] += 1
        pair_counts[(c2, c1, img)] += 1
        if img != 0:
            crystal_res.add((c1, str(hit.partner1.residue.seqid)))
            crystal_res.add((c2, str(hit.partner2.residue.seqid)))
    partners = defaultdict(set)
    for (c1, c2, img), n in pair_counts.items():
        if n >= 3:
            partners[c1].add((c2, img))
    n_ca = sum(len(c) for c in ca_model)
    out["contact_partners"] = round(float(np.mean([len(partners[name]) for _e, name, _p in chains])), 3)
    out["crystal_contact_frac"] = round(len(crystal_res) / max(n_ca, 1), 4)
    return out, largest


def _worker(task: Tuple[str, str]):
    pdb, path = task
    try:
        return crystal_labels(pdb, path)
    except Exception as exc:  # one bad entry should not stop the run
        return {"pdb": pdb, "error": f"{type(exc).__name__}: {exc}"[:200]}, None


# --------------------------------------------------------------------------------------------------------------
# SIFTS / CATH annotations
# --------------------------------------------------------------------------------------------------------------

def read_annotations(sifts_dir: Path, wanted: set) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """Per entry: CATH domain codes (C.A.T.H) and Pfam accessions."""
    cath_code = {}
    with open(sifts_dir / "cath-domain-list.txt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            if p[0][:4].lower() in wanted:
                cath_code[p[0]] = ".".join(p[1:5])
    cath, pfam = defaultdict(list), defaultdict(list)
    for fname, col, dest in (("pdb_chain_cath_uniprot.tsv.gz", "CATH_ID", cath), ("pdb_chain_pfam.tsv.gz", "PFAM_ID", pfam)):
        with gzip.open(sifts_dir / fname, "rt", encoding="utf-8") as fh:
            next(fh)  # date line
            for r in csv.DictReader(fh, delimiter="\t"):
                pdb = r["PDB"].lower()
                if pdb not in wanted:
                    continue
                v = cath_code.get(r[col]) if dest is cath else r[col]
                if v and v not in dest[pdb]:
                    dest[pdb].append(v)
    return cath, pfam


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", nargs="+", required=True, help="Training and/or validation split files.")
    p.add_argument("--coord-files", required=True, help="Text file listing coordinate files (<pdb>.cif.gz paths).")
    p.add_argument("--sifts-dir", help="Directory with SIFTS pdb_chain_cath_uniprot / pdb_chain_pfam and "
                                      "cath-domain-list.txt.")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--limit", type=int, help="Only the first N crystals (testing).")
    args = p.parse_args()

    for s in args.split:
        if "test" in Path(s).name.lower():
            raise SystemExit(f"Refusing '{s}': the test split stays untouched until the models are final.")
    names = []
    for s in args.split:
        names += [l.split()[0].lower() for l in open(s, encoding="utf-8") if l.strip() and not l.startswith("#")]
    paths = {}
    for line in open(args.coord_files, encoding="utf-8"):
        line = line.strip()
        if line:
            paths.setdefault(Path(line).name.split(".")[0].removeprefix("pdb").lower(), line)
    tasks = [(n, paths[n]) for n in names if n in paths]
    print(f"{len(tasks)}/{len(names)} crystals have coordinates", flush=True)
    if args.limit:
        tasks = tasks[: args.limit]

    cath, pfam = read_annotations(Path(args.sifts_dir), set(names)) if args.sifts_dir else ({}, {})
    rows, chain_names, chain_ca, chain_seq = [], [], [], []
    with mp.Pool(args.workers) as pool:
        for k, (row, largest) in enumerate(pool.imap(_worker, tasks, chunksize=8)):
            pdb = row["pdb"]
            row["cath_domains"] = ";".join(cath.get(pdb, []))
            classes = [c.split(".")[0] for c in cath.get(pdb, [])]
            row["cath_class_main"] = max(set(classes), key=classes.count) if classes else ""
            row["pfam"] = ";".join(pfam.get(pdb, []))
            rows.append(row)
            if largest is not None:
                chain_names.append(pdb)
                chain_ca.append(largest[0])
                chain_seq.append(largest[1])
            if k % 2000 == 0:
                print(f"{k}/{len(tasks)}", flush=True)
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    lengths = np.array([len(c) for c in chain_ca])
    np.savez(Path(args.out).with_suffix(".chains.npz"), names=np.array(chain_names), lengths=lengths,
             offsets=np.concatenate([[0], np.cumsum(lengths)[:-1]]),
             ca=np.concatenate(chain_ca) if chain_ca else np.zeros((0, 3), np.float32), seq=np.array(chain_seq))
    n_err = sum(1 for r in rows if r.get("error"))
    print(f"Wrote {len(rows)} crystals ({n_err} errors) to {args.out}")


if __name__ == "__main__":
    main()
