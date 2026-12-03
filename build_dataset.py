#!/usr/bin/env python3
"""
Build a non-redundant, PDB-wide X-ray protein dataset for solvent-content training.

Redundancy is defined at the level that matters for solvent content: a crystal
form.  The same protein in two different lattices gives two distinct labels and
two distinct Patterson maps, so both are kept; the same protein in the same
lattice (ligand soaks, fragment screens, point mutants) is collapsed to its best
representative.

Stages (each caches its output in --work-dir and is safe to re-run / resume):

  fetch     RCSB Search API -> candidate entry IDs,
            RCSB GraphQL Data API -> per-entry metadata (metadata.jsonl),
            RCSB MMseqs2 sequence clusters (clusters-by-entity-<N>.txt).
  select    Offline.  Metadata quality filters -> protein "composition" families
            (sorted tuple of 30% sequence-cluster IDs) -> crystal-form clustering
            on the Niggli-reduced primitive cell -> best representative per form
            -> diversity-preserving cap per family.  Writes manifest.tsv,
            selected_ids.txt, selected_sequences.fasta, summary.txt.
  download  HTTPS download of coordinates (<id>.cif.gz) and structure factors
            (saved as sf/<mid>/<id>.cif.gz) for selected IDs; writes sf_files.txt / coord_files.txt
            for generate_slices.py / getsolv.py.

Examples:
  python build_dataset.py fetch --work-dir dataset_build
  python build_dataset.py select --work-dir dataset_build
  python build_dataset.py download --work-dir dataset_build --out-dir pdb_data --workers 8
  # or, with local copies (divided <mid>/ layout, e.g. mmCIF/al/1al0.cif.gz and
  # structure_factors/al/r1al0sf.ent.gz); anything not found locally is fetched
  # from RCSB into --out-dir (pass --no-download to only report it):
  python build_dataset.py link --work-dir dataset_build --out-dir pdb_data \\
      --coord-root /mirror/divided/mmCIF --sf-root /mirror/divided/structure_factors \\
      --workers 8
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import ssl
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

try:  # not needed for `download`, so that stage runs on a bare Python 3.9+
    import gemmi
except ImportError:  # pragma: no cover
    gemmi = None

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
CLUSTER_URL = "https://cdn.rcsb.org/resources/sequence/clusters/clusters-by-entity-{pct}.txt"
COORD_URL = "https://files.rcsb.org/download/{id}.cif.gz"
SF_URL = "https://files.rcsb.org/download/{id}-sf.cif.gz"
USER_AGENT = "predict-solvent-content-dataset-builder/1.0"


def _ssl_context() -> ssl.SSLContext:
    """Default context, falling back to the system CA bundle for Pythons (e.g. ccp4-python) without one."""
    ctx = ssl.create_default_context()
    if ctx.cert_store_stats().get("x509_ca", 0) == 0:
        for cafile in (
            os.environ.get("SSL_CERT_FILE"),
            "/etc/ssl/certs/ca-certificates.crt",
            "/etc/pki/tls/certs/ca-bundle.crt",
            "/etc/ssl/cert.pem",
        ):
            if cafile and os.path.isfile(cafile):
                ctx.load_verify_locations(cafile)
                break
    return ctx


SSL_CONTEXT = _ssl_context()

GRAPHQL_QUERY = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    cell { length_a length_b length_c angle_alpha angle_beta angle_gamma }
    symmetry { space_group_name_H_M Int_Tables_number }
    exptl_crystal { density_percent_sol density_Matthews }
    refine { ls_d_res_high ls_R_factor_R_free }
    reflns { d_resolution_low }
    pdbx_reflns_twin { fraction }
    pdbx_deposit_group { group_id }
    rcsb_accession_info { initial_release_date }
    rcsb_entry_info {
      molecular_weight
      deposited_polymer_monomer_count
      deposited_modeled_polymer_monomer_count
      deposited_polymer_entity_instance_count
      polymer_composition
    }
    polymer_entities {
      rcsb_id
      entity_poly { pdbx_seq_one_letter_code_can rcsb_entity_polymer_type }
      rcsb_polymer_entity_container_identifiers { asym_ids }
    }
  }
}
"""


# --------------------------------------------------------------------------- #
# HTTP helpers
# --------------------------------------------------------------------------- #

def _http(url: str, payload: Optional[dict] = None, timeout: float = 120.0, retries: int = 5) -> bytes:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"User-Agent": USER_AGENT}
    if data is not None:
        headers["Content-Type"] = "application/json"
    delay = 2.0
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout, context=SSL_CONTEXT) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404 or attempt == retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if isinstance(getattr(exc, "reason", None), ssl.SSLCertVerificationError) or attempt == retries - 1:
                raise
        time.sleep(delay)
        delay *= 2
    raise RuntimeError("unreachable")


def _terminal(attribute: str, operator: str, value) -> dict:
    return {
        "type": "terminal",
        "service": "text",
        "parameters": {"attribute": attribute, "operator": operator, "value": value},
    }


def search_candidate_ids(max_resolution: float, released_before: Optional[str]) -> List[str]:
    nodes = [
        _terminal("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
        _terminal("rcsb_entry_info.selected_polymer_entity_types", "exact_match", "Protein (only)"),
        _terminal("rcsb_accession_info.has_released_experimental_data", "exact_match", "Y"),
        _terminal("rcsb_entry_info.resolution_combined", "less_or_equal", max_resolution),
    ]
    if released_before:
        nodes.append(_terminal("rcsb_accession_info.initial_release_date", "less", released_before))
    query = {
        "query": {"type": "group", "logical_operator": "and", "nodes": nodes},
        "return_type": "entry",
        "request_options": {"return_all_hits": True, "results_verbosity": "compact"},
    }
    result = json.loads(_http(SEARCH_URL, query, timeout=600))
    ids = result.get("result_set", [])
    return sorted({(x if isinstance(x, str) else x["identifier"]).upper() for x in ids})


def fetch_metadata(ids: Sequence[str], out_path: Path, batch_size: int, workers: int) -> None:
    done = set()
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["rcsb_id"].upper())
                except (json.JSONDecodeError, KeyError):
                    continue
    todo = [i for i in ids if i not in done]
    print(f"metadata: {len(done)} cached, {len(todo)} to fetch", file=sys.stderr)
    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]

    def run(batch: List[str]) -> List[dict]:
        res = json.loads(_http(GRAPHQL_URL, {"query": GRAPHQL_QUERY, "variables": {"ids": batch}}))
        if res.get("errors") and not res.get("data"):
            raise RuntimeError(res["errors"])
        return [e for e in (res.get("data") or {}).get("entries") or [] if e]

    n_done = 0
    with open(out_path, "a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, b) for b in batches]
        for fut in as_completed(futures):
            for entry in fut.result():
                out.write(json.dumps(entry, separators=(",", ":")) + "\n")
            out.flush()
            n_done += 1
            if n_done % 50 == 0 or n_done == len(batches):
                print(f"  {n_done}/{len(batches)} batches", file=sys.stderr)


def fetch_clusters(work_dir: Path, pct: int) -> Path:
    path = work_dir / f"clusters-by-entity-{pct}.txt"
    if not path.exists():
        url = CLUSTER_URL.format(pct=pct)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=600, context=SSL_CONTEXT) as resp:
            body = resp.read()
            stamp = resp.headers.get("Last-Modified", "unknown")
        path.write_bytes(body)
        (work_dir / f"clusters-by-entity-{pct}.version").write_text(f"{url}\t{stamp}\n")
    return path


def cmd_fetch(args: argparse.Namespace) -> None:
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    ids_path = work / "candidate_ids.txt"
    if ids_path.exists() and not args.refresh_ids:
        ids = [x.strip() for x in ids_path.read_text().split() if x.strip()]
    else:
        ids = search_candidate_ids(args.max_resolution, args.released_before)
        ids_path.write_text("\n".join(ids) + "\n")
    print(f"candidates: {len(ids)}", file=sys.stderr)
    if args.limit:
        ids = ids[: args.limit]
    fetch_metadata(ids, work / "metadata.jsonl", args.batch_size, args.workers)
    path = fetch_clusters(work, args.cluster_identity)
    print(f"clusters: {path}", file=sys.stderr)


# --------------------------------------------------------------------------- #
# Selection (pure functions; unit tested)
# --------------------------------------------------------------------------- #

def load_entity_clusters(path: Path) -> Dict[str, int]:
    """Map entity ID (e.g. '4HHB_1') -> cluster index (line number)."""
    mapping: Dict[str, int] = {}
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            for ent in line.split():
                mapping[ent.upper()] = idx
    return mapping


def _first(values) -> dict:
    if isinstance(values, list):
        return values[0] if values and values[0] else {}
    return values or {}


def _spacegroup(sym: dict) -> Optional[gemmi.SpaceGroup]:
    name = (sym or {}).get("space_group_name_H_M")
    sg = None
    if name:
        try:
            sg = gemmi.find_spacegroup_by_name(name)
        except Exception:
            sg = None
    if sg is None and (sym or {}).get("Int_Tables_number"):
        sg = gemmi.find_spacegroup_by_number(int(sym["Int_Tables_number"]))
    return sg


def reduced_primitive_cell(cell: Sequence[float], centring: str) -> Tuple[float, ...]:
    """Niggli-reduced primitive cell (a, b, c, alpha, beta, gamma)."""
    uc = gemmi.UnitCell(*cell)
    gv = gemmi.GruberVector(uc, centring, False)
    gv.niggli_reduce()
    r = gv.get_cell()
    return (r.a, r.b, r.c, r.alpha, r.beta, r.gamma)


def cells_similar(c1: Sequence[float], c2: Sequence[float], length_tol: float, cos_tol: float) -> bool:
    """
    Compare two Niggli-reduced cells.  Angles are compared via |cos| so that the
    type-I / type-II ambiguity for near-90 degree angles does not split a form.
    """
    for i in range(3):
        if abs(c1[i] - c2[i]) > length_tol * max(c1[i], c2[i]):
            return False
    for i in range(3, 6):
        if abs(abs(math.cos(math.radians(c1[i]))) - abs(math.cos(math.radians(c2[i])))) > cos_tol:
            return False
    return True


def parse_entry(
    e: dict, entity_clusters: Dict[str, int], min_entity_len: int
) -> Tuple[Optional[dict], str]:
    """Flatten a GraphQL entry into a record, or return (None, reason)."""
    eid = e["rcsb_id"].upper()
    cell = e.get("cell") or {}
    keys = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")
    if any(cell.get(k) is None for k in keys):
        return None, "no_cell"
    sg = _spacegroup(e.get("symmetry"))
    if sg is None:
        return None, "no_spacegroup"
    cell_t = tuple(float(cell[k]) for k in keys)
    try:
        red = reduced_primitive_cell(cell_t, sg.centring_type())
    except Exception:
        return None, "niggli_failed"

    info = e.get("rcsb_entry_info") or {}
    xtal = _first(e.get("exptl_crystal"))
    refine = _first(e.get("refine"))
    reflns = _first(e.get("reflns"))
    n_dep = info.get("deposited_polymer_monomer_count") or 0
    n_mod = info.get("deposited_modeled_polymer_monomer_count") or 0

    clusters = set()
    sequences = []
    max_len = 0
    for ent in e.get("polymer_entities") or []:
        poly = ent.get("entity_poly") or {}
        if poly.get("rcsb_entity_polymer_type") != "Protein":
            continue
        seq = (poly.get("pdbx_seq_one_letter_code_can") or "").replace("\n", "")
        n_copies = len((ent.get("rcsb_polymer_entity_container_identifiers") or {}).get("asym_ids") or [])
        max_len = max(max_len, len(seq))
        if len(seq) < min_entity_len:
            continue
        sequences.append((ent["rcsb_id"].upper(), seq, n_copies))
        cid = entity_clusters.get(ent["rcsb_id"].upper())
        # Entities missing from the cluster file get a unique pseudo-cluster.
        clusters.add(cid if cid is not None else f"u:{ent['rcsb_id'].upper()}")
    if not clusters:
        return None, "peptide_only" if max_len > 0 else "no_protein_entity"

    vol = gemmi.UnitCell(*red).volume
    return {
        "id": eid,
        "cell": cell_t,
        "reduced_cell": red,
        "primitive_volume": vol,
        "sg_number": sg.number,
        "sg_hm": sg.hm,
        "lattice_key": f"{sg.point_group_hm()}|{sg.centring_type()}",
        "point_group_order": len(sg.operations().sym_ops),
        "solvent": xtal.get("density_percent_sol"),
        "matthews": xtal.get("density_Matthews"),
        "resolution": refine.get("ls_d_res_high"),
        "rfree": refine.get("ls_R_factor_R_free"),
        "d_low": reflns.get("d_resolution_low"),
        "twinned": bool(e.get("pdbx_reflns_twin")),
        "deposit_group": (_first(e.get("pdbx_deposit_group")) or {}).get("group_id"),
        "release_date": ((e.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10],
        "mw_kda": info.get("molecular_weight"),
        "n_chains": info.get("deposited_polymer_entity_instance_count") or 0,
        "modelled_frac": (n_mod / n_dep) if n_dep else None,
        "max_entity_len": max_len,
        "composition": tuple(sorted(str(c) for c in clusters)),
        "sequences": sequences,
    }, "ok"


def quality_filter(r: dict, a: argparse.Namespace) -> Optional[str]:
    """Return a rejection reason, or None if the entry passes."""
    if r["solvent"] is None:
        return "no_header_solvent"
    if not (a.min_solvent <= r["solvent"] <= a.max_solvent):
        return "solvent_out_of_range"
    if r["resolution"] is None or r["resolution"] > a.max_resolution:
        return "resolution"
    if r["rfree"] is None:
        if not a.allow_missing_rfree:
            return "no_rfree"
    elif r["rfree"] > a.max_rfree:
        return "rfree"
    if r["d_low"] is not None and r["d_low"] < a.min_low_res:
        return "low_res_limit"
    if r["twinned"] and not a.allow_twinned:
        return "twinned"
    if r["modelled_frac"] is not None and r["modelled_frac"] < a.min_modelled_frac:
        return "modelled_fraction"
    if r["n_chains"] > a.max_chains:
        return "too_many_chains"
    if r["max_entity_len"] < a.min_max_entity_len:
        return "peptide_only"
    return None


def quality_key(r: dict) -> Tuple[float, float, float, str]:
    """Lower is better: resolution (0.1 A bins), R-free, unmodelled fraction, ID."""
    return (
        round(r["resolution"], 1),
        r["rfree"] if r["rfree"] is not None else 1.0,
        -(r["modelled_frac"] if r["modelled_frac"] is not None else 0.0),
        r["id"],
    )


def cluster_crystal_forms(records: List[dict], length_tol: float, cos_tol: float) -> List[List[dict]]:
    """
    Leader clustering of one family's entries into crystal forms.  Entries are
    visited best-quality first; each joins the first leader with the same lattice
    key and a similar reduced cell, else founds a new form.  Leaders are therefore
    the representatives, and clusters cannot chain beyond the tolerance.
    """
    forms: List[List[dict]] = []
    leaders_by_lattice: Dict[str, List[int]] = defaultdict(list)
    for r in sorted(records, key=quality_key):
        placed = False
        for fi in leaders_by_lattice[r["lattice_key"]]:
            if cells_similar(forms[fi][0]["reduced_cell"], r["reduced_cell"], length_tol, cos_tol):
                forms[fi].append(r)
                placed = True
                break
        if not placed:
            leaders_by_lattice[r["lattice_key"]].append(len(forms))
            forms.append([r])
    return forms


def _diversity_features(r: dict) -> Tuple[float, float, float]:
    return (
        r["solvent"] / 5.0,
        math.log(r["primitive_volume"]) / 0.25,
        float(r["point_group_order"]),
    )


def select_diverse(reps: List[dict], k: int) -> List[dict]:
    """
    Keep the best-quality representative, then greedily add the form farthest
    (in solvent %, log cell volume, point-group order) from those already kept.
    """
    if len(reps) <= k:
        return list(reps)
    reps = sorted(reps, key=quality_key)
    feats = [_diversity_features(r) for r in reps]
    chosen = [0]
    min_d = [math.dist(feats[0], f) for f in feats]
    while len(chosen) < k:
        nxt = max((i for i in range(len(reps)) if i not in chosen), key=lambda i: min_d[i])
        chosen.append(nxt)
        min_d = [min(min_d[i], math.dist(feats[nxt], feats[i])) for i in range(len(reps))]
    return [reps[i] for i in sorted(chosen)]


def find_hub_clusters(compositions: Iterable[Tuple[str, ...]], min_partners: int) -> Dict[str, int]:
    """
    Sequence clusters that co-occur with >= `min_partners` distinct other clusters
    (antibody/nanobody chains, ubiquitin, calmodulin, beta2m/MHC, ...).  Returns
    {cluster: n_partners}.  `min_partners <= 0` disables hub detection.
    """
    if min_partners <= 0:
        return {}
    partners: Dict[str, set] = defaultdict(set)
    for comp in compositions:
        members = set(comp)
        for c in members:
            partners[c] |= members - {c}
    return {c: len(p) for c, p in partners.items() if len(p) >= min_partners}


def connected_components(
    compositions: Iterable[Tuple[str, ...]], hubs: Iterable[str] = ()
) -> Dict[Tuple[str, ...], str]:
    """
    Union-find over sequence clusters that co-occur in an entry, returning
    {composition: component_id}.  Hub clusters are ignored when linking, so e.g.
    Fab-antigen X and Fab-antigen Y are only joined if X and Y are homologous.
    Entries made only of hubs (e.g. a Fab alone) link through their hubs.
    """
    hub_set = set(hubs)
    comps = list(dict.fromkeys(compositions))
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    linkers: Dict[Tuple[str, ...], List[str]] = {}
    for comp in comps:
        link = [c for c in comp if c not in hub_set] or list(comp)
        linkers[comp] = link
        root = find(link[0])
        for c in link[1:]:
            rc = find(c)
            if rc != root:
                parent[rc] = root
    return {comp: find(linkers[comp][0]) for comp in comps}


def _histogram(values: Sequence[float], edges: Sequence[float]) -> List[str]:
    counts = [0] * (len(edges) - 1)
    for v in values:
        for i in range(len(edges) - 1):
            if edges[i] <= v < edges[i + 1]:
                counts[i] += 1
                break
    peak = max(counts) if counts else 1
    return [
        f"  [{edges[i]:>6g}, {edges[i + 1]:>6g})  {counts[i]:>7d}  {'#' * int(50 * counts[i] / max(1, peak))}"
        for i in range(len(counts))
    ]


def cmd_select(args: argparse.Namespace) -> None:
    work = args.work_dir
    entity_clusters = load_entity_clusters(work / f"clusters-by-entity-{args.cluster_identity}.txt")
    rejected = Counter()
    passed: List[dict] = []
    out_dir = args.out_dir or work
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(work / "metadata.jsonl", "r", encoding="utf-8") as f, \
            open(out_dir / "rejected_metadata.tsv", "w", encoding="utf-8") as rej:
        seen = set()
        for line in f:
            e = json.loads(line)
            if e["rcsb_id"].upper() in seen:
                continue
            seen.add(e["rcsb_id"].upper())
            rec, reason = parse_entry(e, entity_clusters, args.min_entity_len)
            if rec is not None:
                if args.released_before and rec["release_date"] >= args.released_before:
                    reason = "released_after_cutoff"
                else:
                    reason = quality_filter(rec, args) or "ok"
            if reason != "ok":
                rejected[reason] += 1
                rej.write(f"{e['rcsb_id'].lower()}\t{reason}\n")
                continue
            passed.append(rec)

    families: Dict[Tuple[str, ...], List[dict]] = defaultdict(list)
    for r in passed:
        families[r["composition"]].append(r)

    hubs = find_hub_clusters(families.keys(), args.hub_min_partners)
    comp_of = connected_components(families.keys(), hubs)
    with open(out_dir / "hub_clusters.tsv", "w", encoding="utf-8") as hf:
        hf.write("cluster\tn_partner_clusters\n")
        hf.writelines(f"{c}\t{n}\n" for c, n in sorted(hubs.items(), key=lambda kv: -kv[1]))
    component_sizes = Counter()

    selected: List[Tuple[dict, str, int, int]] = []
    n_forms_total = 0
    forms_per_family = []
    for fam_idx, (comp, recs) in enumerate(sorted(families.items(), key=lambda kv: kv[0])):
        forms = cluster_crystal_forms(recs, args.cell_tol, args.cos_tol)
        n_forms_total += len(forms)
        forms_per_family.append(len(forms))
        reps = [form[0] for form in forms]
        size_of = {form[0]["id"]: len(form) for form in forms}
        keep = select_diverse(reps, args.max_forms_per_family) if args.max_forms_per_family > 0 else reps
        fam_id = "+".join(comp)
        for r in keep:
            selected.append((r, fam_id, len(forms), size_of[r["id"]]))
            component_sizes[comp_of[comp]] += 1

    selected.sort(key=lambda t: t[0]["id"])
    with open(out_dir / "manifest.tsv", "w", encoding="utf-8") as m, \
            open(out_dir / "selected_ids.txt", "w", encoding="utf-8") as ids_f, \
            open(out_dir / "selected_sequences.fasta", "w", encoding="utf-8") as fa:
        m.write(
            "pdb_code\tfamily\tcomponent\tn_forms_in_family\tn_entries_in_form\tspace_group\t"
            "a\tb\tc\talpha\tbeta\tgamma\tprimitive_volume\tresolution\trfree\td_low\t"
            "header_solv\tmatthews\tn_chains\tmw_kda\trelease_date\tdeposit_group\n"
        )
        for r, fam_id, n_forms, n_in_form in selected:
            c = r["cell"]
            m.write(
                f"{r['id'].lower()}\t{fam_id}\t{comp_of[r['composition']]}\t{n_forms}\t{n_in_form}\t"
                f"{r['sg_hm']}\t" + "\t".join(f"{x:.3f}" for x in c) + f"\t{r['primitive_volume']:.0f}\t"
                f"{r['resolution']}\t{r['rfree']}\t{r['d_low']}\t{r['solvent']}\t{r['matthews']}\t"
                f"{r['n_chains']}\t{r['mw_kda']}\t{r['release_date']}\t{r['deposit_group'] or ''}\n"
            )
            ids_f.write(r["id"].lower() + "\n")
            for ent_id, seq, _ in r["sequences"]:
                fa.write(f">{ent_id.lower()}\n{seq}\n")

    sel_recs = [t[0] for t in selected]
    lines = [
        f"metadata entries:            {len(seen)}",
        f"passed quality filters:      {len(passed)}",
        f"composition families:        {len(families)}",
        f"crystal forms (all):         {n_forms_total}",
        f"selected (cap={args.max_forms_per_family}):            {len(selected)}",
        f"hub clusters ignored for linking (>= {args.hub_min_partners} partners): {len(hubs)}",
        f"connected components (split units): {len(component_sizes)}; "
        f"largest = {max(component_sizes.values()) if component_sizes else 0} entries",
        "",
        "rejections:",
        *[f"  {k:<24s} {v}" for k, v in rejected.most_common()],
        "",
        "forms per family:",
        *_histogram(forms_per_family, [1, 2, 3, 5, 10, 20, 50, 100, 1e9]),
        "",
        "selected: header solvent %:",
        *_histogram([r["solvent"] for r in sel_recs], [0, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 101]),
        "",
        "selected: resolution (A):",
        *_histogram([r["resolution"] for r in sel_recs], [0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 99]),
        "",
        "selected: top space groups:",
        *[f"  {sg:<14s} {n}" for sg, n in Counter(r["sg_hm"] for r in sel_recs).most_common(15)],
    ]
    summary = "\n".join(lines)
    (out_dir / "summary.txt").write_text(summary + "\n")
    print(summary)


def load_manifest_families(manifest_path: Path) -> Dict[str, str]:
    """pdb_code -> family (sorted 30% sequence-cluster composition) from manifest.tsv."""
    import csv

    with open(manifest_path, "r", encoding="utf-8") as f:
        return {row["pdb_code"].strip().lower(): row["family"] for row in csv.DictReader(f, delimiter="\t")}


def family_weights(names: Sequence[str], manifest_path: Path, power: float = 0.5) -> List[float]:
    """
    Per-entry weights 1 / n_family**power, where n_family counts the entries of the
    same family among `names` (i.e. within the training set).  power=0.5 gives a
    family of n crystal forms total weight sqrt(n); power=1 gives every family equal
    total weight.  Entries absent from the manifest count as singleton families.
    Returned weights have mean 1.
    """
    fam_of = load_manifest_families(manifest_path)
    keys = [fam_of.get(n.split(".")[0].lower(), f"single:{n}") for n in names]
    counts = Counter(keys)
    w = [counts[k] ** (-power) for k in keys]
    mean = sum(w) / len(w) if w else 1.0
    return [x / mean for x in w]


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #

def _remote_targets(pdb_id: str, out_dir: Path) -> Dict[str, Tuple[str, Path]]:
    """kind -> (RCSB URL, local destination) for coordinates and structure factors."""
    mid = pdb_id[1:3]
    return {
        "coord": (COORD_URL.format(id=pdb_id.upper()), out_dir / "mmCIF" / mid / f"{pdb_id}.cif.gz"),
        # Saved without the "-sf" suffix (sf/ keeps it apart from coordinates) so that
        # generate_slices / generate_maps / generate_descriptors derive the bare PDB code.
        "sf": (SF_URL.format(id=pdb_id.upper()), out_dir / "sf" / mid / f"{pdb_id}.cif.gz"),
    }


def _fetch_file(url: str, dest: Path) -> Path:
    """Download `url` to `dest` atomically; reuse a non-empty existing file."""
    if dest.is_file() and not dest.is_symlink() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    body = _http(url, timeout=60)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(body)
    tmp.replace(dest)  # also replaces a stale symlink left by an earlier `link`
    return dest


def _download_one(
    pdb_id: str, out_dir: Path, kinds: Sequence[str] = ("coord", "sf")
) -> Tuple[str, Dict[str, Path], str]:
    """Fetch the requested kinds for one entry.  Returns (id, {kind: path}, status)."""
    got: Dict[str, Path] = {}
    for kind, (url, dest) in _remote_targets(pdb_id, out_dir).items():
        if kind not in kinds:
            continue
        try:
            got[kind] = _fetch_file(url, dest)
        except Exception as exc:
            return pdb_id, got, f"{kind}:{exc}"
    return pdb_id, got, "ok"


def cmd_download(args: argparse.Namespace) -> None:
    ids_file = args.ids_file or (args.selection_dir or args.work_dir) / "selected_ids.txt"
    ids = [x.strip().lower() for x in ids_file.read_text().split() if x.strip()]
    if args.limit:
        ids = ids[: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ok_coord, ok_sf, failed = {}, {}, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_download_one, i, args.out_dir) for i in ids]
        for n, fut in enumerate(as_completed(futures), 1):
            pid, got, status = fut.result()
            if status == "ok":
                ok_coord[pid], ok_sf[pid] = got["coord"], got["sf"]
            else:
                failed.append((pid, status))
            if n % 500 == 0 or n == len(ids):
                print(f"  {n}/{len(ids)} ({len(failed)} failed)", file=sys.stderr)
    with open(args.out_dir / "coord_files.txt", "w", encoding="utf-8") as f:
        f.writelines(f"{ok_coord[i]}\n" for i in sorted(ok_coord))
    with open(args.out_dir / "sf_files.txt", "w", encoding="utf-8") as f:
        f.writelines(f"{ok_sf[i]}\n" for i in sorted(ok_sf))
    with open(args.out_dir / "download_failures.tsv", "w", encoding="utf-8") as f:
        f.writelines(f"{p}\t{s}\n" for p, s in sorted(failed))
    print(f"downloaded {len(ok_sf)} entries, {len(failed)} failures", file=sys.stderr)


# --------------------------------------------------------------------------- #
# Link (use an existing local wwPDB mirror instead of downloading)
# --------------------------------------------------------------------------- #

def _first_existing(paths: Iterable[Path]) -> Optional[Path]:
    for path in paths:
        if path.is_file():
            return path
    return None


def find_local_files(
    pdb_id: str, coord_roots: Sequence[Path], sf_roots: Sequence[Path]
) -> Tuple[Optional[Path], Optional[Path]]:
    """
    Locate coordinates and structure factors for `pdb_id` in "divided" mirror
    layouts (<root>/<mid>/...).  Coordinates: pdb<id>.ent.gz, then <id>.cif.gz
    (mmCIF-only entries have no PDB-format file).  Structure factors (mmCIF
    content in both cases): r<id>sf.ent.gz (wwPDB archive), then <id>-sf.cif.gz.
    """
    mid = pdb_id[1:3]
    coord = _first_existing(
        root / mid / name
        for root in coord_roots
        for name in (f"pdb{pdb_id}.ent.gz", f"pdb{pdb_id}.ent", f"{pdb_id}.cif.gz", f"{pdb_id}.cif")
    )
    sf = _first_existing(
        root / mid / name
        for root in sf_roots
        for name in (f"r{pdb_id}sf.ent.gz", f"r{pdb_id}sf.ent", f"{pdb_id}-sf.cif.gz", f"{pdb_id}-sf.cif")
    )
    return coord, sf


def _link_sf(sf: Path, out: Path, pdb_id: str) -> Path:
    """
    Symlink a local structure-factor file as <out>/sf/<mid>/<id>.cif[.gz] so that
    generate_slices / generate_maps / generate_descriptors derive the bare PDB code
    as the entry name (r<id>sf.ent.gz would otherwise become 'r<id>sf').
    """
    link = out / "sf" / pdb_id[1:3] / f"{pdb_id}.cif.gz"
    if not sf.name.endswith(".gz"):  # uncompressed source: keep a matching extension
        link = link.with_suffix("")
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(sf.resolve())
    return link


def cmd_link(args: argparse.Namespace) -> None:
    """
    Build sf_files.txt / coord_files.txt from local copies, falling back to RCSB
    for whatever is not found locally.  Local structure factors are symlinked
    (see _link_sf); local coordinates are listed in place (getsolv.py strips the
    'pdb' prefix).  Missing files are downloaded per kind, so an entry with local
    coordinates but no local structure factors only fetches the latter.  Entries
    still incomplete afterwards are written to link_missing.tsv / missing_ids.txt.
    """
    sel_dir = args.selection_dir or args.work_dir
    ids_file = args.ids_file or sel_dir / "selected_ids.txt"
    ids = [x.strip().lower() for x in ids_file.read_text().split() if x.strip()]
    if args.limit:
        ids = ids[: args.limit]
    coord_roots = [Path(p) for p in args.coord_root]
    sf_roots = [Path(p) for p in args.sf_root]
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    coords: Dict[str, Path] = {}
    sfs: Dict[str, Path] = {}
    need: Dict[str, List[str]] = {}
    n_local = {"coord": 0, "sf": 0}
    for pdb_id in ids:
        coord, sf = find_local_files(pdb_id, coord_roots, sf_roots)
        if coord is not None:
            coords[pdb_id] = coord.resolve()
            n_local["coord"] += 1
        if sf is not None:
            sfs[pdb_id] = _link_sf(sf, out, pdb_id)
            n_local["sf"] += 1
        kinds = [k for k, v in (("coord", coord), ("sf", sf)) if v is None]
        if kinds:
            need[pdb_id] = kinds
    print(
        f"local: {n_local['coord']} coordinate / {n_local['sf']} structure-factor files for {len(ids)} entries; "
        f"{len(need)} entries need RCSB",
        file=sys.stderr,
    )

    errors: Dict[str, str] = {}
    if need and not args.no_download:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_download_one, pid, out, kinds) for pid, kinds in need.items()]
            for n, fut in enumerate(as_completed(futures), 1):
                pid, got, status = fut.result()
                if "coord" in got:
                    coords[pid] = got["coord"]
                if "sf" in got:
                    sfs[pid] = got["sf"]
                if status != "ok":
                    errors[pid] = status
                if n % 500 == 0 or n == len(futures):
                    print(f"  downloaded {n}/{len(futures)} ({len(errors)} failed)", file=sys.stderr)

    complete = [p for p in ids if p in coords and p in sfs]
    missing = []
    for pdb_id in ids:
        if pdb_id in coords and pdb_id in sfs:
            continue
        what = ",".join(k for k, d in (("coords", coords), ("sf", sfs)) if pdb_id not in d)
        if pdb_id in errors:
            what += f"\t{errors[pdb_id]}"
        missing.append((pdb_id, what))

    (out / "coord_files.txt").write_text("".join(f"{coords[p]}\n" for p in complete))
    (out / "sf_files.txt").write_text("".join(f"{sfs[p]}\n" for p in complete))
    with open(out / "link_missing.tsv", "w", encoding="utf-8") as f:
        f.writelines(f"{p}\t{what}\n" for p, what in missing)
    with open(out / "missing_ids.txt", "w", encoding="utf-8") as f:
        f.writelines(f"{p}\n" for p, _ in missing)
    n_dl = sum(1 for p in need if p in coords and p in sfs)
    print(
        f"{len(complete)} / {len(ids)} entries ready ({len(complete) - n_dl} fully local, "
        f"{n_dl} completed from RCSB); {len(missing)} incomplete -> {out}/link_missing.tsv",
        file=sys.stderr,
    )
    if missing and args.no_download:
        print("re-run without --no-download to fetch them from RCSB", file=sys.stderr)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--work-dir", type=Path, default=Path("dataset_build"))
        sp.add_argument("--cluster-identity", type=int, default=30, choices=[30, 40, 50, 70, 90, 95, 100])

    f = sub.add_parser("fetch", help="Query RCSB and cache metadata + sequence clusters.")
    common(f)
    f.add_argument("--max-resolution", type=float, default=3.5)
    f.add_argument("--released-before", default=None, help="YYYY-MM-DD; pin the snapshot for reproducibility.")
    f.add_argument("--refresh-ids", action="store_true", help="Re-run the search even if candidate_ids.txt exists.")
    f.add_argument("--batch-size", type=int, default=200)
    f.add_argument("--workers", type=int, default=4)
    f.add_argument("--limit", type=int, default=0, help="Only fetch metadata for the first N IDs (testing).")
    f.set_defaults(func=cmd_fetch)

    s = sub.add_parser("select", help="Filter, cluster into crystal forms, choose representatives (offline).")
    common(s)
    s.add_argument("--out-dir", type=Path, default=None, help="Where to write selection outputs (default: work dir).")
    s.add_argument("--max-resolution", type=float, default=3.5)
    s.add_argument("--max-rfree", type=float, default=0.30)
    s.add_argument("--allow-missing-rfree", action="store_true")
    s.add_argument("--min-low-res", type=float, default=15.0, help="Reject if reflns d_resolution_low < this (A).")
    s.add_argument("--allow-twinned", action="store_true")
    s.add_argument("--min-modelled-frac", type=float, default=0.80)
    s.add_argument("--max-chains", type=int, default=60)
    s.add_argument("--min-solvent", type=float, default=15.0)
    s.add_argument("--max-solvent", type=float, default=90.0)
    s.add_argument("--min-entity-len", type=int, default=20, help="Ignore shorter entities when defining families.")
    s.add_argument("--min-max-entity-len", type=int, default=30, help="Reject entries whose longest chain is shorter.")
    s.add_argument("--cell-tol", type=float, default=0.03, help="Relative tolerance on reduced cell lengths.")
    s.add_argument("--cos-tol", type=float, default=0.05, help="Tolerance on |cos(angle)| (~3 degrees near 90).")
    s.add_argument("--max-forms-per-family", type=int, default=0, help="0 = no cap (default; down-weight large families at training time instead).")
    s.add_argument("--released-before", default=None, help="YYYY-MM-DD; exclude later entries (e.g. time-split).")
    s.add_argument(
        "--hub-min-partners", type=int, default=10,
        help="Clusters co-occurring with >= this many other clusters are not used to link split components (0 = off).",
    )
    s.set_defaults(func=cmd_select)

    d = sub.add_parser("download", help="Download coordinates + structure factors for selected IDs.")
    common(d)
    d.add_argument("--selection-dir", type=Path, default=None, help="Dir with selected_ids.txt (default: work dir).")
    d.add_argument("--ids-file", type=Path, default=None, help="Explicit ID list (e.g. missing_ids.txt from `link`).")
    d.add_argument("--out-dir", type=Path, default=Path("pdb_data"))
    d.add_argument("--workers", type=int, default=8)
    d.add_argument("--limit", type=int, default=0)
    d.set_defaults(func=cmd_download)

    k = sub.add_parser(
        "link",
        help="Use local copies (divided <mid>/ layout) and download only what is missing from RCSB.",
    )
    common(k)
    k.add_argument("--selection-dir", type=Path, default=None, help="Dir with selected_ids.txt (default: work dir).")
    k.add_argument("--ids-file", type=Path, default=None, help="Explicit ID list instead of selected_ids.txt.")
    k.add_argument("--coord-root", action="append", default=[],
                   help="Divided coordinate dir holding <mid>/<id>.cif.gz or <mid>/pdb<id>.ent.gz, "
                        "e.g. .../divided/mmCIF (repeatable; searched in order).")
    k.add_argument("--sf-root", action="append", default=[],
                   help="Divided structure-factor dir holding <mid>/r<id>sf.ent.gz, "
                        "e.g. .../divided/structure_factors (repeatable).")
    k.add_argument("--out-dir", type=Path, default=Path("pdb_data"),
                   help="Where SF symlinks and RCSB downloads (mmCIF/, sf/) go.")
    k.add_argument("--workers", type=int, default=8, help="Parallel RCSB downloads.")
    k.add_argument("--no-download", action="store_true", help="Only use local files; list the rest as missing.")
    k.add_argument("--limit", type=int, default=0)
    k.set_defaults(func=cmd_link)
    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
