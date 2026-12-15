#!/usr/bin/env python3
"""
Extract curated ground-truth crystal solvent content, molecular weights,
Matthews probabilities, and polymer sequences from PDB / mmCIF coordinate files
purely in Python via Gemmi (no subprocesses or temporary cwd files).

Quality filters implemented:
1. True triclinic-to-cubic unit cell volume (`st.cell.volume`) & ASU volume (`volume_per_image()`).
2. Excludes nucleic-acid structures (DNA/RNA/hybrids, whose density ~1.7-2.0 g/cm^3 != 1.35 g/cm^3).
3. Excludes strict-NCS / icosahedral viral capsids.
4. Excludes structures with large detergent/lipid micelle mass (>5% of polymer mass).
5. Enforces consistency between SEQRES polymer MW and modeled atomic polymer MW (<=15% discrepancy).
6. Cross-checks computed solvent % against PDB deposited REMARK 280 / `_exptl_crystal.density_percent_sol`.
"""

import argparse
from glob import glob
import math
import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Set, Tuple
import gemmi
import numpy as np

PROTEIN_DENSITY_G_CM3 = 1.35
AVOGADRO_SCALE = 0.602214076  # N_A * 1e-24 (converts Da / A^3 to g / cm^3)

NUCLEIC_POLYMER_TYPES = {
    gemmi.PolymerType.Dna,
    gemmi.PolymerType.Rna,
    gemmi.PolymerType.DnaRnaHybrid,
    gemmi.PolymerType.Pna,
}

NUCLEOTIDE_RESNAMES: Set[str] = {
    "A", "C", "G", "U", "I", "DA", "DC", "DG", "DT", "DU", "DI",
    "AMP", "CMP", "GMP", "UMP",
}

# Common crystallization detergents / lipids whose bulk disordered micelles distort solvent %
DETERGENT_LIPID_RESNAMES: Set[str] = {
    "BOG", "BNG", "DDM", "LMT", "UDM", "TDM", "LDA", "LDAO", "C8E", "C10",
    "C12", "CE9", "SDS", "LHG", "LMG", "OLC", "OLA", "CLR", "CHS", "PC1",
    "PLC", "PEK", "CDL", "HTG", "NGU", "det", "FOS", "DPC", "CHAP", "37X",
}

# Common crystallization buffer / precipitant / cryoprotectant molecules (part of bulk solvent)
SOLVENT_BUFFER_RESNAMES: Set[str] = {
    "HOH", "DOD", "WAT", "SO4", "PO4", "GOL", "EDO", "PEG", "PGE", "PG4",
    "1PE", "P6G", "MPD", "DMS", "ACT", "ACY", "FMT", "TRS", "EPE", "MES",
    "HEP", "CIT", "TAR", "CL", "NA", "K", "LI", "BR", "IOD", "NO3", "SCN",
    "CAC", "BME", "DTT", "NH4", "URE", "IPA", "EOH", "MOH",
}

# Kantardjieff & Rupp (2003), Protein Sci. 12:1865-1871: the resolution-dependent
# Matthews probabilities used by CCP4 MATTHEWS_COEF (P(reso) column).  Parameters
# are the authors' published file, verbatim:
#   https://www.ruppweb.org/mattprob/mattprob_params.dat  (B. Rupp, June 1 2003)
# Each protein column covers all data at or better than its `binmax`; a query
# resolution uses the first column with d_min <= binmax (the last column, all
# data to 5 A, for worse or missing resolution).  Fit function, from the file:
#   P(V_M) = yo + a * exp(-exp(-z) - z*s + 1),  z = (V_M - xc) / w
# Checked against CCP4 9 matthews_coef: max |dP(reso)| < 0.01 over 108 cases
# (0.9-6.0 A, 9-47 kDa), within its 2-decimal output precision.  Note that
# CCP4's resolution-free P(tot) uses a curve not in this file, so with no
# resolution these probabilities match neither column exactly.
_KR2003_PROTEIN = [
    # (binmax, yo, xc, w, a, s)
    (1.199, 0.085, 2.052, 0.213, 28.38, 0.953),
    (1.501, 0.312, 2.102, 0.214, 102.7, 0.807),
    (1.650, 0.400, 2.122, 0.220, 187.5, 0.775),
    (1.801, 0.503, 2.132, 0.225, 339.3, 0.702),
    (1.901, 0.597, 2.140, 0.226, 434.1, 0.648),
    (2.001, 0.729, 2.155, 0.231, 540.5, 0.640),
    (2.201, 1.052, 2.171, 0.236, 686.2, 0.635),
    (2.401, 1.781, 2.182, 0.241, 767.9, 0.589),
    (2.601, 2.852, 2.191, 0.242, 835.9, 0.584),
    (2.801, 3.386, 2.192, 0.244, 856.9, 0.542),
    (3.101, 3.841, 2.205, 0.244, 854.0, 0.500),
    (3.501, 4.281, 2.211, 0.244, 849.6, 0.485),
    (5.001, 4.592, 2.210, 0.245, 846.7, 0.480),
]


def _kr2003_params(d_min: Optional[float]) -> Tuple[float, float, float, float, float]:
    """(yo, xc, w, a, s) for the resolution bin CCP4 MATTHEWS_COEF would use."""
    if d_min is not None and math.isfinite(d_min) and d_min > 0.0:
        for binmax, *params in _KR2003_PROTEIN:
            if d_min <= binmax:
                return tuple(params)  # type: ignore[return-value]
    return tuple(_KR2003_PROTEIN[-1][1:])  # type: ignore[return-value]


def kr2003_vm_pdf(vm: float, d_min: Optional[float] = None) -> float:
    """Unnormalised Kantardjieff & Rupp (2003) probability density of V_M (A^3/Da)."""
    yo, xc, w, a, s = _kr2003_params(d_min)
    z = (vm - xc) / w
    z = max(-20.0, min(50.0, z))  # avoid overflow in exp(-z) far from the peak
    return yo + a * math.exp(-math.exp(-z) - z * s + 1.0)


def solvent_pct_from_asu_mw(
    mw_asu: float,
    asu_volume: float,
    density: float = PROTEIN_DENSITY_G_CM3,
) -> float:
    """Compute solvent percentage for macromolecular mass `mw_asu` (Da) in `asu_volume` (A^3)."""
    if mw_asu <= 0.0 or asu_volume <= 0.0:
        return float("nan")
    protein_fraction = mw_asu / (AVOGADRO_SCALE * density * asu_volume)
    return 100.0 * (1.0 - protein_fraction)


def matthews_probabilities(
    protomer_mw: float,
    asu_volume: float,
    d_min: Optional[float] = None,
    density: float = PROTEIN_DENSITY_G_CM3,
) -> List[Tuple[int, float, float, float]]:
    """
    Evaluate integer copy numbers N = 1, 2, ... in `asu_volume` for `protomer_mw` (Da),
    as CCP4 MATTHEWS_COEF does: every N with positive solvent content, scored by the
    Kantardjieff & Rupp (2003) V_M density for resolution `d_min` and normalised over N.

    Returns list of `(nmol, vm, solvent_pct, normalized_prob)`.
    """
    if protomer_mw <= 0.0 or asu_volume <= 0.0:
        return []

    raw_candidates: List[Tuple[int, float, float, float]] = []
    for nmol in range(1, 1001):
        mw_tot = nmol * protomer_mw
        solv_pct = solvent_pct_from_asu_mw(mw_tot, asu_volume, density=density)
        if solv_pct <= 0.0:
            break
        vm = asu_volume / mw_tot
        raw_candidates.append((nmol, vm, solv_pct, kr2003_vm_pdf(vm, d_min)))

    total_p = sum(item[3] for item in raw_candidates)
    if total_p <= 0.0:
        return []
    return [(n, vm, s_pct, p / total_p) for n, vm, s_pct, p in raw_candidates]


def _extract_header_solvent_and_resolution(
    st: gemmi.Structure,
    coord_path: Path,
) -> Tuple[Optional[float], float]:
    """Extract deposited solvent % (REMARK 280 / mmCIF) and high-resolution limit."""
    d_min = float(st.resolution) if st.resolution and st.resolution > 0 else float("nan")
    header_solv: Optional[float] = None

    name_lower = coord_path.name.lower()
    if name_lower.endswith((".cif", ".cif.gz", ".mmcif", ".mmcif.gz")):
        try:
            block = gemmi.cif.read(str(coord_path)).sole_block()
            vs_val = block.find_value("_exptl_crystal.density_percent_sol")
            if vs_val and not gemmi.cif.is_null(vs_val):
                header_solv = float(gemmi.cif.as_number(vs_val))
            if not math.isfinite(d_min) or d_min <= 0:
                for rtag in ("_refine.ls_d_res_high", "_reflns.d_resolution_high"):
                    rv = block.find_value(rtag)
                    if rv and not gemmi.cif.is_null(rv):
                        val = float(gemmi.cif.as_number(rv))
                        if val > 0:
                            d_min = val
                            break
        except Exception:
            pass
    else:
        remark_280_re = re.compile(r"SOLVENT CONTENT,\s*VS\s*\(%\)\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
        for rem in st.raw_remarks:
            if "280" in rem:
                m = remark_280_re.search(rem)
                if m:
                    try:
                        header_solv = float(m.group(1))
                        break
                    except ValueError:
                        pass

    return header_solv, d_min


def _parse_external_fasta_mw(fasta_path: Path) -> Tuple[float, List[str]]:
    """Compute protomer MW and clean 1-letter sequences from an external FASTA file."""
    records: List[str] = []
    current: List[str] = []
    with open(fasta_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    records.append("".join(current))
                    current = []
            else:
                current.append(line)
        if current:
            records.append("".join(current))

    total_mw = 0.0
    for seq in records:
        seq3 = gemmi.expand_one_letter_sequence(seq, gemmi.ResidueKind.AA)
        if seq3:
            total_mw += gemmi.calculate_sequence_weight(seq3, 110.0)
    return total_mw, records


def analyze_structure(
    coord_path: Path,
    fasta_path: Optional[Path] = None,
    max_mw_discrepancy: float = 0.15,
    max_detergent_frac: float = 0.05,
    max_header_diff: float = 10.0,
) -> Tuple[Optional[Dict], Optional[str]]:
    """
    Analyze a single PDB/mmCIF structure and validate crystal solvent content.

    Returns `(record_dict, None)` if valid, or `(None, rejection_reason)` if filtered out.
    """
    st = gemmi.read_structure(str(coord_path))
    if len(st) == 0:
        return None, "empty_model"

    st.setup_entities()
    st.add_entity_types()
    st.assign_subchains()

    sg = st.find_spacegroup()
    if sg is None or not st.cell.is_crystal() or st.cell.volume <= 1.0:
        return None, "invalid_crystal_symmetry_or_cell"

    # 1. Exclude strict NCS / icosahedral viral capsids
    if any(not op.given for op in st.ncs):
        return None, "strict_ncs_or_virus"

    # 2. Exclude nucleic acid crystals (different partial specific volume from protein)
    for ent in st.entities:
        if ent.entity_type == gemmi.EntityType.Polymer and ent.polymer_type in NUCLEIC_POLYMER_TYPES:
            return None, "contains_nucleic_acid_entity"

    model = st[0]
    for chain in model:
        poly = chain.get_polymer()
        if poly:
            if any(res.name.strip() in NUCLEOTIDE_RESNAMES for res in poly):
                return None, "contains_nucleotide_residues"

    # 3. Compute modeled polymer MW, bound ligand MW, and detergent MW in ASU
    model_polymer_mw = 0.0
    bound_ligand_mw = 0.0
    detergent_mw = 0.0
    modeled_sequences_1letter: List[str] = []

    for chain in model:
        poly = chain.get_polymer()
        poly_subchain = poly.subchain_id() if poly else None
        if poly and len(poly) > 0:
            res_names = [res.name for res in poly]
            raw_chain_mw = gemmi.calculate_sequence_weight(res_names, 110.0)
            # Weight by average occupancy & special-position multiplicity of CA / backbone atoms
            atom_weights: List[float] = []
            for res in poly:
                # De-duplicate altlocs per atom name by summing occupancies capped at 1.0
                by_name: Dict[str, float] = {}
                spec_mult = 1.0
                for atom in res:
                    if atom.is_hydrogen():
                        continue
                    n_mates = st.cell.is_special_position(atom.pos)
                    if n_mates > 0:
                        spec_mult = 1.0 / float(n_mates + 1)
                    by_name[atom.name] = min(1.0, by_name.get(atom.name, 0.0) + atom.occ)
                if by_name:
                    atom_weights.append(float(np.mean(list(by_name.values()))) * spec_mult)
            occ_factor = float(np.mean(atom_weights)) if atom_weights else 1.0
            model_polymer_mw += raw_chain_mw * occ_factor
            one_letter = gemmi.one_letter_code(res_names)
            if one_letter:
                modeled_sequences_1letter.append(one_letter)

        # Non-polymer ligands / cofactors / detergents
        for res in chain:
            if poly_subchain and res.subchain == poly_subchain:
                continue
            rname = res.name.strip().upper()
            if res.is_water() or rname in SOLVENT_BUFFER_RESNAMES:
                continue
            # Sum atomic mass accounting for occupancy and special positions
            res_mass = 0.0
            seen_alt: Dict[str, float] = {}
            elem_weight: Dict[str, float] = {}
            spec_scale: Dict[str, float] = {}
            for atom in res:
                n_mates = st.cell.is_special_position(atom.pos)
                sp = 1.0 / float(n_mates + 1) if n_mates > 0 else 1.0
                seen_alt[atom.name] = min(1.0, seen_alt.get(atom.name, 0.0) + atom.occ)
                elem_weight[atom.name] = atom.element.weight
                spec_scale[atom.name] = sp
            for aname, occ in seen_alt.items():
                res_mass += occ * elem_weight[aname] * spec_scale[aname]

            if rname in DETERGENT_LIPID_RESNAMES:
                detergent_mw += res_mass
            else:
                bound_ligand_mw += res_mass

    if model_polymer_mw <= 100.0:
        return None, "no_protein_polymer"

    if detergent_mw / model_polymer_mw > max_detergent_frac:
        return None, f"excess_detergent_mass({detergent_mw / model_polymer_mw:.2f})"

    # 4. Compute SEQRES polymer MW and check consistency with modeled polymer MW
    seqres_polymer_mw = 0.0
    entity_sequences_1letter: List[str] = []
    unique_entity_mw_sum = 0.0

    subchain_counts: Dict[str, int] = {}
    for chain in model:
        poly = chain.get_polymer()
        if poly and len(poly) > 0:
            subchain_counts[poly.subchain_id()] = subchain_counts.get(poly.subchain_id(), 0) + 1

    has_complete_seqres = True
    for ent in st.entities:
        if ent.entity_type != gemmi.EntityType.Polymer:
            continue
        n_copies = sum(subchain_counts.get(sc_id, 0) for sc_id in ent.subchains)
        if n_copies == 0:
            continue
        if ent.full_sequence:
            seq_names = [gemmi.Entity.first_mon(mon) for mon in ent.full_sequence]
            ent_mw = gemmi.calculate_sequence_weight(seq_names, 110.0)
            seqres_polymer_mw += ent_mw * n_copies
            unique_entity_mw_sum += ent_mw
            s1 = gemmi.one_letter_code(seq_names)
            if s1:
                entity_sequences_1letter.append(s1)
        else:
            has_complete_seqres = False

    if has_complete_seqres and seqres_polymer_mw > 0.0:
        mw_discrepancy = abs(seqres_polymer_mw - model_polymer_mw) / max(
            seqres_polymer_mw, model_polymer_mw
        )
        if mw_discrepancy > max_mw_discrepancy:
            return None, f"seqres_model_mw_discrepancy({mw_discrepancy:.3f})"
        reference_asu_mw = seqres_polymer_mw + bound_ligand_mw
    else:
        mw_discrepancy = float("nan")
        reference_asu_mw = model_polymer_mw + bound_ligand_mw

    cell_volume = float(st.cell.volume)
    asu_volume = float(st.cell.volume_per_image())
    real_solv = solvent_pct_from_asu_mw(reference_asu_mw, asu_volume)
    model_only_solv = solvent_pct_from_asu_mw(model_polymer_mw + bound_ligand_mw, asu_volume)

    if not math.isfinite(real_solv) or real_solv < 10.0 or real_solv > 92.0:
        return None, f"unphysical_solvent_pct({real_solv:.2f})"

    header_solv, d_min = _extract_header_solvent_and_resolution(st, coord_path)
    if header_solv is not None and math.isfinite(header_solv) and 5.0 < header_solv < 95.0:
        # Compare against both SEQRES-based and model-based solvent % (PDB depositors vary in convention)
        best_diff = min(abs(real_solv - header_solv), abs(model_only_solv - header_solv))
        if best_diff > max_header_diff:
            return None, f"header_solv_mismatch(calc={real_solv:.1f},hdr={header_solv:.1f})"

    # 5. Protomer MW for Matthews probability comparison
    fasta_seqs: List[str] = []
    protomer_mw = 0.0
    if fasta_path is not None and fasta_path.is_file():
        protomer_mw, fasta_seqs = _parse_external_fasta_mw(fasta_path)
    if protomer_mw <= 0.0:
        if unique_entity_mw_sum > 0.0:
            protomer_mw = unique_entity_mw_sum
        else:
            # Fallback: deduplicate modeled chain sequences
            unique_modeled = sorted(set(modeled_sequences_1letter), key=len, reverse=True)
            for s1 in unique_modeled:
                seq3 = gemmi.expand_one_letter_sequence(s1, gemmi.ResidueKind.AA)
                protomer_mw += gemmi.calculate_sequence_weight(seq3, 110.0)

    matt_table = matthews_probabilities(protomer_mw, asu_volume, d_min=d_min)
    if matt_table:
        best_matt = max(matt_table, key=lambda item: item[3])
        matt_nmol = best_matt[0]
        matt_solv = best_matt[2]
        matt_expected_solv = sum(item[2] * item[3] for item in matt_table)
    else:
        matt_nmol = 0
        matt_solv = float("nan")
        matt_expected_solv = float("nan")

    sequences_out = fasta_seqs or entity_sequences_1letter or sorted(set(modeled_sequences_1letter))
    ops = sg.operations()
    pdb_code = coord_path.name.split(".")[0].removeprefix("pdb").lower()

    return {
        "pdb_code": pdb_code,
        "real_solv": real_solv,
        "model_solv": model_only_solv,
        "header_solv": header_solv if header_solv is not None else float("nan"),
        "matthews_solv_map": matt_solv,
        "matthews_solv_expected": matt_expected_solv,
        "matt_nmol": matt_nmol,
        "real_nmol": round(reference_asu_mw / protomer_mw) if protomer_mw > 0 else 0,
        "protomer_mw": protomer_mw,
        "asu_mw": reference_asu_mw,
        "mw_discrepancy": mw_discrepancy,
        "cell_volume": cell_volume,
        "asu_volume": asu_volume,
        "spacegroup_number": int(sg.number),
        "spacegroup_hm": str(sg.hm),
        "point_group_order": max(1, len(ops.sym_ops)),
        "resolution": d_min,
        "sequences": sequences_out,
    }, None


def _discover_coordinate_files(pdb_input: str) -> List[Path]:
    p = Path(pdb_input)
    if p.is_file():
        if p.suffix.lower() == ".txt":
            with open(p, "r", encoding="utf-8") as f:
                return [Path(line.split()[0]) for line in f if line.strip()]
        return [p]
    if p.is_dir():
        found: List[Path] = []
        for root, dirs, files in os.walk(p):
            dirs.sort()
            for fname in sorted(files):
                if fname.lower().endswith((".pdb", ".pdb.gz", ".ent", ".ent.gz", ".cif", ".cif.gz")):
                    found.append(Path(root) / fname)
        return found
    return [Path(x) for x in sorted(glob(pdb_input))]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract quality-filtered crystal solvent content labels and metadata."
    )
    parser.add_argument(
        "pdb_input",
        nargs="?",
        default="/home/msp91671/pdb_maps_ent/data1/ccp4/db/pdb",
        help="Directory, glob, single PDB/mmCIF file, or .txt list of coordinate files.",
    )
    parser.add_argument(
        "--fasta-dir",
        type=Path,
        default=Path("sequences"),
        help="Optional root directory of external FASTA files (`sequences/<mid>/<code>.fasta`).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results.tsv"),
        help="Curated output TSV file (default: results.tsv).",
    )
    parser.add_argument(
        "--fasta-out",
        type=Path,
        default=Path("curated_sequences.fasta"),
        help="Output FASTA of curated protein chains for sequence-identity clustering.",
    )
    parser.add_argument(
        "--rejected-log",
        type=Path,
        default=Path("rejected_entries.tsv"),
        help="Log of filtered-out entries and reasons.",
    )
    parser.add_argument("--max-mw-discrepancy", type=float, default=0.15)
    parser.add_argument("--max-detergent-frac", type=float, default=0.05)
    parser.add_argument("--max-header-diff", type=float, default=10.0)
    args = parser.parse_args()

    coord_files = _discover_coordinate_files(args.pdb_input)
    existing_codes: Set[str] = set()
    write_header = not args.output.exists() or args.output.stat().st_size == 0
    if not write_header:
        with open(args.output, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split("\t")
                if parts and parts[0] != "pdb_code":
                    existing_codes.add(parts[0].lower())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        open(args.output, "a", encoding="utf-8") as out_f,
        open(args.fasta_out, "a", encoding="utf-8") as fasta_f,
        open(args.rejected_log, "a", encoding="utf-8") as rej_f,
    ):
        if write_header:
            out_f.write(
                "pdb_code\treal_solv\tmodel_solv\theader_solv\tmatthews_solv_map\t"
                "matthews_solv_expected\tmatt_nmol\treal_nmol\tprotomer_mw\tasu_mw\t"
                "mw_discrepancy\tcell_volume\tasu_volume\tspacegroup_number\t"
                "point_group_order\tresolution\n"
            )

        for cpath in coord_files:
            raw_code = cpath.name.split(".")[0].removeprefix("pdb").lower()
            if raw_code in existing_codes:
                continue

            fasta_candidate = None
            if args.fasta_dir.is_dir():
                mid = raw_code[1:3] if len(raw_code) >= 3 else ""
                for cand in (
                    args.fasta_dir / mid / f"{raw_code}.fasta",
                    args.fasta_dir / f"{raw_code}.fasta",
                ):
                    if cand.is_file():
                        fasta_candidate = cand
                        break

            try:
                rec, reason = analyze_structure(
                    coord_path=cpath,
                    fasta_path=fasta_candidate,
                    max_mw_discrepancy=args.max_mw_discrepancy,
                    max_detergent_frac=args.max_detergent_frac,
                    max_header_diff=args.max_header_diff,
                )
            except Exception as exc:
                rej_f.write(f"{raw_code}\tparse_error:{exc}\n")
                continue

            if rec is None:
                rej_f.write(f"{raw_code}\t{reason}\n")
                continue

            code = rec["pdb_code"]
            out_f.write(
                f"{code}\t{rec['real_solv']:.3f}\t{rec['model_solv']:.3f}\t"
                f"{rec['header_solv']:.3f}\t{rec['matthews_solv_map']:.3f}\t"
                f"{rec['matthews_solv_expected']:.3f}\t{rec['matt_nmol']}\t"
                f"{rec['real_nmol']}\t{rec['protomer_mw']:.2f}\t{rec['asu_mw']:.2f}\t"
                f"{rec['mw_discrepancy']:.4f}\t{rec['cell_volume']:.2f}\t"
                f"{rec['asu_volume']:.2f}\t{rec['spacegroup_number']}\t"
                f"{rec['point_group_order']}\t{rec['resolution']:.2f}\n"
            )
            out_f.flush()

            for idx, seq in enumerate(rec["sequences"]):
                if len(seq) >= 10:
                    fasta_f.write(f">{code}_{idx + 1}\n{seq}\n")
            fasta_f.flush()
            existing_codes.add(code)


if __name__ == "__main__":
    main()
