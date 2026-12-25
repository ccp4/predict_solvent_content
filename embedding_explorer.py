#!/usr/bin/env python3
"""
Explore where crystals sit in the U-Net's learned feature spaces.

Three vectors per crystal:
  fusion        the 256-d penultimate fusion-head activations the copy-number head uses (map + metadata, trained
                for solvent content);
  encoder       the 2048-d pooled Patterson features before any metadata enters (`fusion_head.vol_norm` output);
  head_context  the copy-number head's crystal-level context vector (128-d per ensemble seed, seeds concatenated),
                which also sees protomer MW, ASU volume, resolution, point group and SRF/tNCS evidence.

Steps (run on the GPU server; only training and validation splits, never the test split):

  python embedding_explorer.py extract --checkpoint training_runs/unet_xlarge/models/best_unet.pt \
      --split ~/training_data.txt ~/validation_data.txt --map-dir ~/maps_out --metadata-tsv ~/map_metadata.tsv \
      --out training_runs/embedding_explorer/embeddings.npz
  python embedding_explorer.py build --embeddings training_runs/embedding_explorer/embeddings.npz \
      --crystals results.tsv --manifest dataset_build/manifest.tsv --srf-tsv srf_features.tsv \
      --head training_runs/copy_number/head_valstop_nearint_srf_mwnoise.pt --out-dir training_runs/embedding_explorer
  python embedding_explorer.py html --build-dir training_runs/embedding_explorer \
      --out training_runs/embedding_explorer/embedding_explorer.html

Placing new crystals on the maps (CPU is fine; --protomer-mw adds copy number and the head_context space):

  python embedding_explorer.py place data.mtz --checkpoint training_runs/unet_xlarge/models/best_unet.pt \
      --build-dir training_runs/embedding_explorer --protomer-mw 71623 --json placed.json --html placed.html

It prints, per vector, the crystal's coordinates on each map, its nearest training/validation crystals in the full
space, and how isolated it is (the percentile of its mean neighbour distance among the reference crystals; above
99 is flagged as unusual). `html --placed placed.json` redraws a page with them marked.

`build` writes, per vector, 2-D maps from PCA, PCA with the U-Net solvent prediction regressed out, UMAP and
openTSNE, plus the 10 nearest neighbours in the full (standardised, cosine) space. It saves the fitted
transforms (models.joblib) so new crystals can be placed later. `html` writes one self-contained page (plotly.js
inlined) with colour-by, projection and vector switches, PDB search, and a neighbour panel for a clicked crystal.
"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

VECTORS = ("fusion", "encoder", "head_context")
PROJECTIONS = ("pca", "pca_nosolv", "umap", "tsne")
N_PCS = 50
N_NEIGHBOURS = 10
CRYSTAL_SYSTEMS = ((2, "triclinic"), (15, "monoclinic"), (74, "orthorhombic"), (142, "tetragonal"),
                   (167, "trigonal"), (194, "hexagonal"), (230, "cubic"))


def _refuse_test_split(paths: Sequence[str]) -> None:
    for p in paths:
        if "test" in Path(p).name.lower():
            raise SystemExit(f"Refusing to embed '{p}': the test split stays untouched until the models are final.")


# --------------------------------------------------------------------------------------------------------------
# extract
# --------------------------------------------------------------------------------------------------------------

def cmd_extract(args: argparse.Namespace) -> None:
    from copy_number import _ExtractDataset, _load_unet, _read_split, attach_feature_hook
    from dl_common import NUM_DL_METADATA, load_dl_metadata_tsv

    _refuse_test_split(args.split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_unet(args.checkpoint, device)
    hidden = attach_feature_hook(model)
    model.fusion_head.vol_norm.register_forward_hook(lambda _m, _i, out: hidden.__setitem__("enc", out))

    names, paths, splits = [], [], []
    for split in args.split:
        n, p = _read_split(split, args.map_dir)
        names += n
        paths += p
        splits += [Path(split).stem.replace("_data", "")] * len(n)
    meta_map = load_dl_metadata_tsv(Path(args.metadata_tsv)) if args.metadata_tsv else {}
    nan_vec = np.full(NUM_DL_METADATA, np.nan, dtype=np.float32)
    meta = np.stack([meta_map.get(n.lower(), nan_vec) for n in names]).astype(np.float32)

    ds = _ExtractDataset(names, paths, meta, 0, 0)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
    fusion, encoder, preds = [], [], []
    with torch.no_grad():
        for k, (vol, m) in enumerate(dl):
            vol = vol[:, 0].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(vol, m.to(device))
            preds.append(out.float().view(-1).cpu().numpy() * 100.0)
            fusion.append(hidden["h"].float().cpu().numpy().astype(np.float16))
            encoder.append(hidden["enc"].float().cpu().numpy().astype(np.float16))
            if k % 100 == 0:
                print(f"{min((k + 1) * args.batch_size, len(names))}/{len(names)}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, names=np.array(names), split=np.array(splits), fusion=np.concatenate(fusion),
             encoder=np.concatenate(encoder), pred=np.concatenate(preds), checkpoint=np.array(str(args.checkpoint)))
    print(f"Saved fusion {fusion[0].shape[1]}-d and encoder {encoder[0].shape[1]}-d vectors for {len(names)} "
          f"crystals to {args.out}")


# --------------------------------------------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def head_outputs(head_path: str, names: List[str], fusion: np.ndarray, pred: np.ndarray, crystals, srf_path,
                 device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenated per-seed context vectors, ensemble P(N) and implied solvent s(N), for every crystal."""
    from copy_number import CrystalBatch, _heads_from_checkpoint, _read_srf, _tensors, predict_probs

    ckpt = torch.load(head_path, map_location="cpu", weights_only=True)
    heads = _heads_from_checkpoint(ckpt, device)
    srf, cols = _read_srf(srf_path) if ckpt["n_srf"] else ({}, [])
    if ckpt["n_srf"] and list(cols) != list(ckpt["srf_columns"]):
        raise SystemExit("SRF columns in --srf-tsv do not match the head checkpoint.")
    batch = CrystalBatch(names, fusion[:, None, :], pred[:, None], crystals, srf, ckpt["n_srf"])
    ctx = []
    for start in range(0, len(batch), 4096):
        idx = np.arange(start, min(start + 4096, len(batch)))
        feats, p, _fpc, scalars, s = _tensors(batch, idx, None, device)
        ctx.append(torch.cat([h.encode_context(feats, p, scalars, s) for h in heads], dim=1).cpu().numpy())
    probs, solv = predict_probs(heads, batch, device)
    return np.concatenate(ctx), probs, solv


def _standardise(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = x.astype(np.float32)
    mean, std = x.mean(0), x.std(0)
    std[std < 1e-6] = 1.0
    return (x - mean) / std, mean, std


def _solvent_basis(pred: np.ndarray) -> np.ndarray:
    t = (pred - 50.0) / 15.0
    return np.stack([np.ones_like(t), t, t ** 2, t ** 3], axis=1)


@torch.no_grad()
def nearest_neighbours(x: np.ndarray, k: int, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """k nearest neighbours of every row by cosine distance (self excluded)."""
    t = torch.nn.functional.normalize(torch.from_numpy(x).float().to(device), dim=1)
    idx, dist = [], []
    for start in range(0, len(t), 2048):
        sim = t[start: start + 2048] @ t.T
        sim[torch.arange(sim.shape[0]), torch.arange(start, start + sim.shape[0])] = -2.0
        s, i = sim.topk(k, dim=1)
        idx.append(i.cpu().numpy())
        dist.append((1.0 - s).cpu().numpy())
    return np.concatenate(idx).astype(np.int32), np.concatenate(dist).astype(np.float32)


def project(name: str, x: np.ndarray, pred: np.ndarray, workers: int, seed: int, trust_n: int
            ) -> Tuple[Dict[str, np.ndarray], Dict[str, object], Dict[str, object]]:
    """All 2-D maps for one vector set; returns (coords, fitted models, summary)."""
    import openTSNE
    import umap
    from sklearn.decomposition import PCA
    from sklearn.manifold import trustworthiness

    z, mean, std = _standardise(x)
    pca = PCA(n_components=min(N_PCS, z.shape[1]), random_state=seed).fit(z)
    pcs = pca.transform(z).astype(np.float32)

    basis = _solvent_basis(pred)
    coef, *_ = np.linalg.lstsq(basis, z, rcond=None)
    z_ns = z - basis @ coef
    pca_ns = PCA(n_components=2, random_state=seed).fit(z_ns)

    print(f"[{name}] UMAP on {pcs.shape[1]} PCs ...", flush=True)
    um = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=seed, compatibility_layout=True).fit(pcs)
    print(f"[{name}] openTSNE ...", flush=True)
    ts = openTSNE.TSNE(perplexity=30, n_jobs=workers, random_state=seed, verbose=False).fit(pcs)

    coords = {"pca": pcs[:, :2], "pca_nosolv": pca_ns.transform(z_ns).astype(np.float32),
              "umap": um.embedding_.astype(np.float32), "tsne": np.asarray(ts, dtype=np.float32)}
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(z), size=min(trust_n, len(z)), replace=False)
    trust = {p: float(trustworthiness(z[sub], coords[p][sub], n_neighbors=10)) for p in PROJECTIONS}
    summary = {"dim": int(x.shape[1]), "pca_explained_2": float(pca.explained_variance_ratio_[:2].sum()),
               "pca_explained_50": float(pca.explained_variance_ratio_.sum()),
               "pca_nosolv_explained_2": float(pca_ns.explained_variance_ratio_.sum()),
               "solvent_r2": float(1.0 - (z_ns ** 2).sum() / (z ** 2).sum()),
               "trustworthiness_k10": trust}
    models = {"mean": mean, "std": std, "pca": pca, "solvent_coef": coef, "pca_nosolv": pca_ns, "umap": um,
              "tsne": ts}
    print(f"[{name}] {json.dumps(summary)}", flush=True)
    return coords, models, summary


def _crystal_system(sg: float) -> str:
    if not math.isfinite(sg):
        return ""
    for hi, label in CRYSTAL_SYSTEMS:
        if sg <= hi:
            return label
    return ""


def _num(row: Dict[str, str], key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, ValueError, TypeError):
        return float("nan")


def cmd_build(args: argparse.Namespace) -> None:
    import gemmi
    import joblib

    from copy_number import NEAR_INTEGER_TOL, SOLVENT_SCALE, _read_crystals, _read_srf

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    e = np.load(args.embeddings)
    names = [str(n) for n in e["names"]]
    split = [str(s) for s in e["split"]]
    if any("test" in s for s in split):
        raise SystemExit("Embeddings contain test-split crystals; the test split stays untouched.")
    pred = e["pred"].astype(np.float32)
    crystals = _read_crystals(args.crystals)
    keep = np.array([n.lower() in crystals and math.isfinite(_num(crystals[n.lower()], "protomer_mw"))
                     for n in names])
    if not keep.all():
        print(f"Dropping {int((~keep).sum())} crystals missing from {args.crystals}")
    names = [n for n, k in zip(names, keep) if k]
    split = [s for s, k in zip(split, keep) if k]
    pred = pred[keep]
    vectors = {"fusion": e["fusion"][keep].astype(np.float32), "encoder": e["encoder"][keep].astype(np.float32)}

    print("Copy-number head context and P(N) ...", flush=True)
    vectors["head_context"], probs, solv = head_outputs(args.head, names, vectors["fusion"], pred, crystals,
                                                        args.srf_tsv, device)

    # Per-crystal table.
    rows = [crystals[n.lower()] for n in names]
    manifest = {}
    if args.manifest:
        manifest = {r["pdb_code"].lower(): r for r in csv.DictReader(open(args.manifest, encoding="utf-8"),
                                                                     delimiter="\t")}
    srf, srf_cols = _read_srf(args.srf_tsv) if args.srf_tsv else ({}, [])
    srf_raw = {}
    if args.srf_tsv:
        for r in csv.DictReader(open(args.srf_tsv, encoding="utf-8"), delimiter="\t"):
            srf_raw[r["name"].lower()] = r
    true_n = np.array([int(_num(r, "real_nmol")) if math.isfinite(_num(r, "real_nmol")) else 0 for r in rows])
    ratio = np.array([_num(r, "asu_mw") / _num(r, "protomer_mw") for r in rows])
    true_solv = np.array([_num(r, "real_solv") for r in rows])
    top_n = probs.argmax(1) + 1
    p_true = np.array([probs[i, n - 1] if 1 <= n <= probs.shape[1] else np.nan for i, n in enumerate(true_n)])
    valid = np.isfinite(solv) & (solv >= 0)
    valid[:, 0] = True
    cz = np.array([np.min(np.abs(solv[i, valid[i]] - pred[i])) / SOLVENT_SCALE for i in range(len(names))])
    sg_num = np.array([_num(r, "spacegroup_number") for r in rows])
    sg_hm = []
    for s in sg_num:
        g = gemmi.find_spacegroup_by_number(int(s)) if math.isfinite(s) else None
        sg_hm.append(g.hm if g else "")

    table: Dict[str, list] = {
        "pdb": names, "split": split,
        "true_solvent": true_solv.round(2).tolist(),
        "unet_pred": pred.astype(np.float64).round(2).tolist(),
        "unet_residual": (pred - true_solv).round(2).tolist(),
        "true_n": true_n.tolist(),
        "uneven_heteromer": (np.abs(ratio - np.round(ratio)) > NEAR_INTEGER_TOL).astype(int).tolist(),
        "head_top_n": top_n.tolist(),
        "head_p_top": probs.max(1).astype(np.float64).round(3).tolist(),
        "head_p_true": np.round(p_true.astype(np.float64), 3).tolist(),
        "head_correct": (top_n == true_n).astype(int).tolist(),
        "consistency_z": cz.round(2).tolist(),
        "resolution": [_num(r, "resolution") for r in rows],
        "spacegroup": sg_hm,
        "spacegroup_number": sg_num.tolist(),
        "crystal_system": [_crystal_system(s) for s in sg_num],
        "point_group_order": [_num(r, "point_group_order") for r in rows],
        "protomer_mw_kda": [round(_num(r, "protomer_mw") / 1000.0, 2) for r in rows],
        "asu_volume_nm3": [round(_num(r, "asu_volume") / 1000.0, 1) for r in rows],
        "mw_discrepancy": [round(_num(r, "mw_discrepancy"), 3) for r in rows],
        "component": [manifest.get(n.lower(), {}).get("component", "") for n in names],
        "family": [manifest.get(n.lower(), {}).get("family", "") for n in names],
        "release_year": [(manifest.get(n.lower(), {}).get("release_date") or "")[:4] for n in names],
        "rfree": [_num(manifest.get(n.lower(), {}), "rfree") for n in names],
        "srf_top_order": [_num(srf_raw.get(n.lower(), {}), "srf_b18_top_n") for n in names],
        "srf_top_z": [round(_num(srf_raw.get(n.lower(), {}), "srf_b18_top_z"), 2) for n in names],
        "tncs_peak_frac": [round(_num(srf_raw.get(n.lower(), {}), "tncs_peak_frac"), 3) for n in names],
    }

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, object] = {"n_crystals": len(names),
                                  "splits": {s: split.count(s) for s in sorted(set(split))},
                                  "head": str(args.head), "embeddings": str(args.embeddings), "vectors": {}}
    models_all: Dict[str, object] = {}
    neighbours: Dict[str, np.ndarray] = {}
    for name in VECTORS:
        x = vectors[name]
        coords, models, s = project(name, x, pred, args.workers, args.seed, args.trust_n)
        z = (x - models["mean"]) / models["std"]
        idx, dist = nearest_neighbours(z, N_NEIGHBOURS, device)
        neighbours[f"{name}_idx"], neighbours[f"{name}_dist"] = idx, dist
        comp = np.array(table["component"])
        s["knn_same_n"] = float((true_n[idx] == true_n[:, None]).mean())
        s["knn_same_component"] = float(((comp[idx] == comp[:, None]) & (comp[:, None] != "")).mean())
        s["knn_same_spacegroup"] = float((sg_num[idx] == sg_num[:, None]).mean())
        table[f"{name}_knn_same_n"] = (true_n[idx] == true_n[:, None]).mean(1).round(2).tolist()
        table[f"{name}_knn_dist"] = dist.mean(1).astype(np.float64).round(4).tolist()
        for p in PROJECTIONS:
            table[f"{name}_{p}_x"] = coords[p][:, 0].astype(np.float64).round(3).tolist()
            table[f"{name}_{p}_y"] = coords[p][:, 1].astype(np.float64).round(3).tolist()
        summary["vectors"][name] = s
        models_all[name] = models
    np.savez(out / "neighbours.npz", names=np.array(names), **neighbours)
    np.savez(out / "head_context.npz", names=np.array(names), head_context=vectors["head_context"].astype(np.float16))
    joblib.dump(models_all, out / "models.joblib")
    with open(out / "explorer_table.tsv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        cols = list(table)
        w.writerow(cols)
        for i in range(len(names)):
            w.writerow(["" if isinstance(table[c][i], float) and not math.isfinite(table[c][i]) else table[c][i]
                        for c in cols])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote explorer_table.tsv, neighbours.npz, models.joblib, summary.json to {out}")


# --------------------------------------------------------------------------------------------------------------
# html
# --------------------------------------------------------------------------------------------------------------

COLOUR_FIELDS = [
    # (column, label, kind): kind is "num", "cat" or "log"
    ("true_solvent", "True solvent content (%)", "num"),
    ("unet_pred", "U-Net predicted solvent (%)", "num"),
    ("unet_residual", "U-Net error: predicted - true (%)", "div"),
    ("true_n", "True copy number N", "log"),
    ("head_top_n", "Head's predicted N", "log"),
    ("head_correct", "Head correct", "cat"),
    ("head_p_true", "Head P(true N)", "num"),
    ("consistency_z", "consistency_z", "num"),
    ("uneven_heteromer", "Uneven heteromer", "cat"),
    ("resolution", "Resolution (A)", "num"),
    ("crystal_system", "Crystal system", "cat"),
    ("point_group_order", "Point-group order", "log"),
    ("protomer_mw_kda", "Protomer MW (kDa)", "log"),
    ("asu_volume_nm3", "ASU volume (nm^3)", "log"),
    ("mw_discrepancy", "SEQRES vs modelled mass (disorder proxy)", "num"),
    ("srf_top_order", "Strongest self-rotation order", "cat"),
    ("srf_top_z", "Strongest self-rotation peak z", "num"),
    ("tncs_peak_frac", "tNCS peak height", "num"),
    ("rfree", "R-free", "num"),
    ("release_year", "Release year", "num"),
    ("split", "Split", "cat"),
    ("{v}_knn_same_n", "Neighbours with same N (fraction)", "num"),
    ("{v}_knn_dist", "Mean neighbour distance (isolation)", "num"),
]

HOVER_FIELDS = ["pdb", "split", "true_solvent", "unet_pred", "true_n", "head_top_n", "head_p_true", "resolution",
                "spacegroup", "protomer_mw_kda"]

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>U-Net embedding explorer</title>
<style>
 body{margin:0;font:13px system-ui,sans-serif;color:#222;display:flex;height:100vh;overflow:hidden}
 #side{width:340px;padding:10px 12px;overflow-y:auto;border-right:1px solid #ddd;box-sizing:border-box}
 #main{flex:1;position:relative}#plot{position:absolute;inset:0}
 label{display:block;margin:8px 0 2px;font-weight:600}select,input{width:100%;box-sizing:border-box;padding:3px}
 .note{color:#666;font-size:12px;margin:4px 0}table{border-collapse:collapse;width:100%;font-size:12px}
 td,th{padding:2px 4px;border-bottom:1px solid #eee;text-align:left}th{background:#f6f6f6}
 .same{background:#eef6ff}a{color:#1a5fb4}
</style></head><body>
<div id="side">
 <h3 style="margin:4px 0">U-Net embedding explorer</h3>
 <div class="note">__COUNTS__. Test split not included.</div>
 <label>Vector</label><select id="vec"></select>
 <div class="note" id="vecnote"></div>
 <label>Projection</label><select id="proj"></select>
 <div class="note" id="projnote"></div>
 <label>Colour by</label><select id="col"></select>
 <label>Show</label><select id="split"><option value="all">training + validation</option>
  <option value="training">training only</option><option value="validation">validation only</option></select>
 <label>Find PDB ID</label><input id="find" placeholder="e.g. 1cx8, then Enter">
 <div class="note">Click a point to list its nearest neighbours in the full space (not the 2-D map). Links: add
  e.g. <code>#pdb=1cx8&amp;vec=encoder&amp;proj=tsne&amp;col=true_n</code> to the page URL.</div>
 <div id="placed" class="note"></div>
 <div id="info"></div>
</div>
<div id="main"><div id="plot"><p style="padding:20px">Loading data ...</p></div></div>
<script type="application/octet-stream" id="payload">__PAYLOAD__</script>
<script>__PLOTLY__</script>
<script>
async function loadPayload(){
 const b64 = document.getElementById("payload").textContent;
 const bin = atob(b64), bytes = new Uint8Array(bin.length);
 for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
 const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
 return JSON.parse(await new Response(stream).text());
}
(async () => {
const {D, NB, META, P = []} = await loadPayload();
const N = D.pdb.length;
const $ = id => document.getElementById(id);
const VNOTE = {
 fusion: "256-d fusion-head activations (map + metadata), the input to the copy-number head.",
 encoder: "2048-d pooled Patterson features, before metadata enters.",
 head_context: "Copy-number head context (5 seeds x 128), also sees MW, volume, resolution, symmetry, SRF."};
const PNOTE = {pca: "PCA, first two components", pca_nosolv: "PCA after regressing out the U-Net solvent prediction",
 umap: "UMAP on 50 PCs", tsne: "openTSNE on 50 PCs"};
for (const v of META.vectors) $("vec").add(new Option(v, v));
for (const p of META.projections) $("proj").add(new Option(PNOTE[p], p));
for (const [c, lab] of META.colour) $("col").add(new Option(lab, c));
$("proj").value = "umap";
const lower = D.pdb.map(s => s.toLowerCase());
let selected = -1, placedSel = -1;  // a reference crystal or a placed (new) crystal, never both
if (P.length) $("placed").innerHTML = "<b>Placed crystals:</b> " +
  P.map((p, k) => `<a href="#" data-k="${k}">${p.name}</a>`).join(", ");
$("placed").addEventListener("click", e => { if (e.target.dataset.k) { e.preventDefault(); showPlaced(+e.target.dataset.k); } });
function placedHover(k){
 const p = P[k], cn = p.copy_number;
 return `${p.name} (placed)<br>U-Net solvent: ${p.unet_pred.toFixed(2)}` + (cn ? `<br>N=${cn.n} (P=${cn.p.toFixed(3)})` : "");
}
function selection(vec){
 if (selected >= 0) return {kind:"ref", nb: NB[`${vec}_idx`][selected]};
 if (placedSel >= 0 && P[placedSel].vectors[vec]) return {kind:"placed", nb: P[placedSel].vectors[vec].idx};
 return null;
}

function fmt(v){ return (v === null || v === "" || v === undefined) ? "–" : v; }
function colourSpec(field){
 const kind = META.colour.find(c => c[0] === field)[2];
 const v = D[field.replace("{v}", $("vec").value)];
 if (kind === "cat") {
  const cats = [...new Set(v.map(fmt))].sort((a,b)=> (+a - +b) || String(a).localeCompare(String(b)));
  return {cats, v: v.map(fmt)};
 }
 let vals = v.map(x => (x === null || x === "") ? NaN : +x);
 if (kind === "log") vals = vals.map(x => x > 0 ? Math.log10(x) : NaN);
 const fin = vals.filter(Number.isFinite).sort((a,b)=>a-b);
 const lo = fin[Math.floor(fin.length*0.01)], hi = fin[Math.floor(fin.length*0.99)];
 const m = Math.max(Math.abs(lo), Math.abs(hi));
 return {vals, kind, cmin: kind==="div" ? -m : lo, cmax: kind==="div" ? m : hi};
}
const PALETTE = ["#4e79a7","#f28e2b","#e15759","#76b7b2","#59a14f","#edc948","#b07aa1","#ff9da7","#9c755f",
 "#bab0ac","#1f77b4","#8c564b"];

function draw(){
 const vec = $("vec").value, proj = $("proj").value, field = $("col").value.replace("{v}", vec);
 $("vecnote").textContent = VNOTE[vec] + " Trustworthiness (k=10) of this map: " +
   META.summary.vectors[vec].trustworthiness_k10[proj].toFixed(3) + ".";
 const X = D[`${vec}_${proj}_x`], Y = D[`${vec}_${proj}_y`];
 const shown = []; for (let i=0;i<N;i++) if ($("split").value==="all" || D.split[i]===$("split").value) shown.push(i);
 const hover = i => META.hover.map(h => `${h}: ${fmt(D[h][i])}`).join("<br>");
 const spec = colourSpec($("col").value);
 const traces = [];
 if (spec.cats) {
  spec.cats.forEach((c, k) => {
   const idx = shown.filter(i => spec.v[i] === c);
   traces.push({type:"scattergl", mode:"markers", name:String(c), x:idx.map(i=>X[i]), y:idx.map(i=>Y[i]),
     customdata:idx, text:idx.map(hover), hoverinfo:"text",
     marker:{size:3, opacity:0.7, color:PALETTE[k % PALETTE.length]}});
  });
 } else {
  const idx = shown.filter(i => Number.isFinite(spec.vals[i])).sort((a,b)=>Math.abs(spec.vals[a])-Math.abs(spec.vals[b]));
  traces.push({type:"scattergl", mode:"markers", name:"", x:idx.map(i=>X[i]), y:idx.map(i=>Y[i]), customdata:idx,
   text:idx.map(hover), hoverinfo:"text", showlegend:false,
   marker:{size:3, opacity:0.75, color:idx.map(i=>spec.vals[i]), cmin:spec.cmin, cmax:spec.cmax,
     colorscale: spec.kind==="div" ? "RdBu" : "Viridis", reversescale: spec.kind==="div",
     colorbar:{title:{text:(spec.kind==="log"?"log10 ":"") + $("col").selectedOptions[0].text, side:"right"}, thickness:12}}});
 }
 const sel = selection(vec);
 if (sel) {
  const nb = sel.nb;
  traces.push({type:"scattergl", mode:"markers", name:"neighbours", x:nb.map(i=>X[i]), y:nb.map(i=>Y[i]),
   customdata:nb, text:nb.map(hover), hoverinfo:"text", marker:{size:9, color:"rgba(0,0,0,0)", line:{width:2, color:"#000"}}});
 }
 const ks = P.map((_, k) => k).filter(k => P[k].vectors[vec]);
 if (ks.length) traces.push({type:"scattergl", mode:"markers", name:"placed crystals",
   x:ks.map(k => P[k].vectors[vec].xy[proj][0]), y:ks.map(k => P[k].vectors[vec].xy[proj][1]),
   customdata:ks.map(k => -(k + 1)), text:ks.map(placedHover), hoverinfo:"text",
   marker:{size:16, symbol:"star", color:"#e000e0", line:{width:1, color:"#000"}}});
 if (sel && sel.kind === "ref") {
  traces.push({type:"scattergl", mode:"markers", name:D.pdb[selected], x:[X[selected]], y:[Y[selected]],
   customdata:[selected], text:[hover(selected)], hoverinfo:"text", marker:{size:14, symbol:"x", color:"#d00"}});
 }
 Plotly.react("plot", traces, {margin:{l:40,r:10,t:30,b:60}, legend:{itemsizing:"constant", orientation:"h", x:0, y:-0.06, yanchor:"top"}, hovermode:"closest",
   xaxis:{zeroline:false}, yaxis:{zeroline:false}, uirevision: vec + proj}, {responsive:true});
}

const rcsb = p => `<a href="https://www.rcsb.org/structure/${p}" target="_blank">${p}</a>`;
function neighbourRows(nb, dist, comp){
 let h = `<table><tr><th>PDB</th><th>dist</th><th>N</th><th>solv</th><th>res</th><th>SG</th></tr>`;
 nb.forEach((j, k) => {
  const same = comp && D.component[j] === comp;
  h += `<tr class="${same ? "same" : ""}"><td>${rcsb(D.pdb[j])}</td><td>${dist[k].toFixed(3)}</td><td>${D.true_n[j]}</td>
    <td>${fmt(D.true_solvent[j])}</td><td>${fmt(D.resolution[j])}</td><td>${D.spacegroup[j]}</td></tr>`;
 });
 return h + "</table>";
}
function showPlaced(k){
 placedSel = k; selected = -1;
 const vec = $("vec").value, p = P[k], pv = p.vectors[vec], cn = p.copy_number;
 let h = `<h4 style="margin:12px 0 4px">${p.name} (placed)</h4><table>
   <tr><td>U-Net solvent</td><td>${p.unet_pred.toFixed(2)}</td></tr>`;
 if (cn) h += `<tr><td>copy number</td><td>N=${cn.n} (P=${cn.p.toFixed(3)}; solvent ${cn.solvent.toFixed(1)}%)</td></tr>
   <tr><td>runners-up</td><td>${cn.top.slice(1, 4).map(t => `N=${t[0]}: ${t[1].toFixed(3)}`).join(", ")}</td></tr>
   <tr><td>consistency_z</td><td>${cn.consistency_z.toFixed(2)}</td></tr>`;
 h += `</table>` + (p.note ? `<div class="note">${p.note}</div>` : "");
 if (!pv) h += `<p class="note">Not placed in the ${vec} space: it needs --protomer-mw.</p>`;
 else {
  const agree = cn ? pv.idx.filter(j => D.true_n[j] === cn.n).length : null;
  h += `<h4 style="margin:12px 0 4px">${pv.idx.length} nearest neighbours (${vec}, cosine)</h4>
   <div class="note">Mean neighbour distance ${pv.mean_dist.toFixed(3)}; ${pv.isolation_pct.toFixed(0)}% of reference
   crystals are closer to their own neighbours.${agree === null ? "" : ` ${agree}/${pv.idx.length} have the head's N.`}</div>` +
   neighbourRows(pv.idx, pv.dist, null);
 }
 $("info").innerHTML = h;
 draw();
}
function showInfo(i){
 selected = i; placedSel = -1;
 const vec = $("vec").value, nb = NB[`${vec}_idx`][i], dist = NB[`${vec}_dist`][i];
 const agree = nb.filter(j => D.true_n[j] === D.true_n[i]).length;
 let h = `<h4 style="margin:12px 0 4px">${rcsb(D.pdb[i])} (${D.split[i]})</h4><table>`;
 for (const k of ["true_solvent","unet_pred","true_n","head_top_n","head_p_true","consistency_z","resolution",
   "spacegroup","protomer_mw_kda","asu_volume_nm3","srf_top_order","srf_top_z","tncs_peak_frac","component","release_year"])
   h += `<tr><td>${k}</td><td>${fmt(D[k][i])}</td></tr>`;
 h += `</table><h4 style="margin:12px 0 4px">${nb.length} nearest neighbours (${vec}, cosine)</h4>
   <div class="note">${agree}/${nb.length} share its true N. Shaded rows share its sequence component.</div>
`;
 $("info").innerHTML = h + neighbourRows(nb, dist, D.component[i]);
 draw();
}

["vec","proj","col","split"].forEach(id => $(id).addEventListener("change", () => {
  placedSel >= 0 ? showPlaced(placedSel) : selected >= 0 ? showInfo(selected) : draw(); }));
$("find").addEventListener("keydown", e => {
 if (e.key !== "Enter") return;
 const i = lower.indexOf($("find").value.trim().toLowerCase());
 if (i < 0) { $("info").innerHTML = `<p>${$("find").value} is not in the training or validation split.</p>`; return; }
 showInfo(i);
});
// URL hash such as #pdb=1cx8&vec=encoder&proj=tsne&col=true_n selects a view.
const H = new URLSearchParams(location.hash.slice(1));
for (const k of ["vec","proj","col","split"]) if (H.get(k) && [...$(k).options].some(o => o.value === H.get(k))) $(k).value = H.get(k);
const hp = H.get("pdb") ? lower.indexOf(H.get("pdb").toLowerCase()) : -1;
hp >= 0 ? showInfo(hp) : (P.length ? showPlaced(0) : draw());
$("plot").on("plotly_click", ev => {
 const i = ev.points[0].customdata;
 if (i !== undefined) i < 0 ? showPlaced(-i - 1) : showInfo(i);
});
})();
</script></body></html>
"""


# --------------------------------------------------------------------------------------------------------------
# place
# --------------------------------------------------------------------------------------------------------------

def load_reference(build: Path, embeddings: Optional[str] = None) -> Tuple[List[str], Dict[str, np.ndarray]]:
    """Reference crystal names (table order) and their full vectors, for neighbour search."""
    names = [str(n) for n in np.load(build / "neighbours.npz")["names"]]
    summary = json.loads((build / "summary.json").read_text())
    e = np.load(embeddings or summary.get("embeddings") or build / "embeddings.npz")
    pos = {str(n): i for i, n in enumerate(e["names"])}
    order = np.array([pos[n] for n in names])
    ref = {"fusion": e["fusion"][order], "encoder": e["encoder"][order]}
    if (build / "head_context.npz").exists():
        h = np.load(build / "head_context.npz")
        if [str(n) for n in h["names"]] != names:
            raise SystemExit("head_context.npz does not match the build's crystal order.")
        ref["head_context"] = h["head_context"]
    return names, ref


def embed_queries(models: Dict[str, object], x: np.ndarray, pred: np.ndarray, ref: np.ndarray, k: int
                  ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Map coordinates of new vectors with the build's fitted transforms, and their k nearest reference crystals."""
    z = ((x - models["mean"]) / models["std"]).astype(np.float32)
    pcs = models["pca"].transform(z).astype(np.float32)
    z_ns = z - _solvent_basis(pred.astype(np.float32)) @ models["solvent_coef"]
    coords = {"pca": pcs[:, :2], "pca_nosolv": models["pca_nosolv"].transform(z_ns),
              "umap": models["umap"].transform(pcs), "tsne": np.asarray(models["tsne"].transform(pcs))}
    zr = (ref.astype(np.float32) - models["mean"]) / models["std"]
    zr /= np.linalg.norm(zr, axis=1, keepdims=True)
    sim = (z / np.linalg.norm(z, axis=1, keepdims=True)) @ zr.T
    idx = np.argsort(-sim, axis=1)[:, :k]
    return coords, idx, 1.0 - np.take_along_axis(sim, idx, axis=1)


def cmd_place(args: argparse.Namespace) -> None:
    import joblib

    from copy_number import CopyNumberPredictor, _load_unet, attach_feature_hook
    from patterson import DEFAULT_D_MIN, DEFAULT_GRID_SIZE, DEFAULT_GRID_SPACING, DEFAULT_ORIGIN_MASK_RADIUS
    from predict_solvent_content import parse_input_with_metadata

    build = Path(args.build_dir)
    summary = json.loads((build / "summary.json").read_text())
    device = torch.device("cuda" if (args.gpu and torch.cuda.is_available()) else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    grid = int(ckpt.get("grid_size", DEFAULT_GRID_SIZE[0]))
    model = _load_unet(args.checkpoint, device)
    hidden = attach_feature_hook(model)
    model.fusion_head.vol_norm.register_forward_hook(lambda _m, _i, out: hidden.__setitem__("enc", out))
    predictor, srf_calc = None, None
    if args.protomer_mw is not None:
        if args.protomer_mw <= 0:
            raise SystemExit("--protomer-mw must be positive (Da).")
        predictor = CopyNumberPredictor(args.head or summary["head"], device)
        if predictor.needs_srf:
            from srf import SelfRotationFunction

            srf_calc = SelfRotationFunction(device, grid_size=grid, grid_spacing=DEFAULT_GRID_SPACING)

    queries: List[dict] = []
    for item in [x for path in args.inputs for x in parse_input_with_metadata(
            path, grid_size=(grid, grid, grid), grid_spacing=DEFAULT_GRID_SPACING, d_min=DEFAULT_D_MIN,
            origin_mask_radius=DEFAULT_ORIGIN_MASK_RADIUS, d_min_hint=args.d_min_hint, with_result=True)]:
        name, vol, meta, res = item
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                             enabled=device.type == "cuda"):
            out = model(torch.from_numpy(vol).to(device), torch.from_numpy(meta).to(device))
        q = {"name": name, "unet_pred": float(out.float().cpu().numpy().ravel()[0]) * 100.0,
             "fusion": hidden["h"][0].float().cpu().numpy(), "encoder": hidden["enc"][0].float().cpu().numpy(),
             "head_context": None, "copy_number": None, "note": ""}
        if predictor is not None:
            d_res = res.native_d_min if math.isfinite(res.native_d_min) else (args.d_min_hint or float("nan"))
            missing = [label for label, ok in (
                ("ASU volume", math.isfinite(res.asu_volume) and res.asu_volume > 0),
                ("resolution (pass --d-min-hint)", math.isfinite(d_res)),
                ("space group", res.point_group_order > 0),
                ("unit cell", res.unit_cell is not None or srf_calc is None)) if not ok]
            if missing:
                q["note"] = f"Copy number and head_context not computed: the input lacks {', '.join(missing)}."
            else:
                srf_feats = (srf_calc.features(res.array, res.unit_cell, res.spacegroup_hm, res.origin_to_sigma)
                             if srf_calc is not None else None)
                cn_args = (q["fusion"], q["unet_pred"], args.protomer_mw, res.asu_volume, d_res,
                           res.point_group_order, srf_feats)
                r = predictor.predict(*cn_args)
                n, pn, sn = r["candidates"][0]
                q["copy_number"] = {"n": n, "p": pn, "solvent": sn, "consistency_z": r["consistency_z"],
                                    "top": [list(c) for c in r["candidates"][:5]]}
                q["head_context"] = predictor.context(*cn_args)
        queries.append(q)
    if not queries:
        raise SystemExit("No input crystals.")

    print(f"Loading the fitted maps from {build / 'models.joblib'} ...", flush=True)
    models = joblib.load(build / "models.joblib")
    names, ref = load_reference(build, args.embeddings)
    table = {}
    with open(build / "explorer_table.tsv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="	"):
            for c in ("pdb", "true_n", "true_solvent", "resolution", "spacegroup", *(f"{v}_knn_dist" for v in VECTORS)):
                table.setdefault(c, []).append(r[c])
    for q in queries:
        q["vectors"] = {}
    for v in VECTORS:
        have = [q for q in queries if q[v] is not None]
        if not have or v not in ref:
            continue
        x = np.stack([q[v] for q in have])
        pred = np.array([q["unet_pred"] for q in have])
        # Isolation always uses N_NEIGHBOURS, to match the reference crystals' own mean neighbour distances.
        coords, idx, dist = embed_queries(models[v], x, pred, ref[v], max(args.neighbours, N_NEIGHBOURS))
        ref_dist = np.array([float(d) for d in table[f"{v}_knn_dist"]])
        for k, q in enumerate(have):
            mean_d = float(dist[k, :N_NEIGHBOURS].mean())
            q["vectors"][v] = {"xy": {p: [round(float(c), 3) for c in coords[p][k]] for p in PROJECTIONS},
                               "idx": idx[k, :args.neighbours].tolist(),
                               "dist": [round(float(d), 4) for d in dist[k, :args.neighbours]],
                               "mean_dist": round(mean_d, 4),
                               "isolation_pct": round(float((ref_dist < mean_d).mean() * 100.0), 1)}

    placed = []
    for q in queries:
        stem = q["name"].split(".")[0].lower()
        print(f"\n{q['name']}: U-Net solvent {q['unet_pred']:.2f}%")
        cn = q["copy_number"]
        if cn:
            alt = ", ".join(f"N={n}: {p:.3f}" for n, p, _ in cn["top"][1:4] if p >= 0.01)
            print(f"  copy number: N={cn['n']} (P={cn['p']:.3f}; solvent at N={cn['n']}: {cn['solvent']:.1f}%)"
                  + (f"  [{alt}]" if alt else "") + f"  consistency_z {cn['consistency_z']:.2f}")
        if q["note"]:
            print(f"  {q['note']}")
        for v, pv in q["vectors"].items():
            flag = "  -- unusual: further from the reference crystals than 99% of them are" \
                if pv["isolation_pct"] > 99 else ""
            xy = "  ".join(f"{p} ({pv['xy'][p][0]:.2f}, {pv['xy'][p][1]:.2f})" for p in PROJECTIONS)
            print(f"  [{v}] mean neighbour distance {pv['mean_dist']:.3f} (isolation percentile "
                  f"{pv['isolation_pct']:.0f}){flag}\n    {xy}")
            print("    PDB    dist    N   solvent  res   space group")
            for j, d in zip(pv["idx"], pv["dist"]):
                same = "  (this entry)" if table["pdb"][j].lower() == stem else ""
                print(f"    {table['pdb'][j]:<6} {d:.4f} {table['true_n'][j]:>3}  {table['true_solvent'][j]:>7}  "
                      f"{table['resolution'][j]:>4}  {table['spacegroup'][j]}{same}")
        placed.append({k: q[k] for k in ("name", "unet_pred", "copy_number", "note", "vectors")})
    if args.json:
        Path(args.json).write_text(json.dumps(placed, indent=1))
        print(f"\nWrote {args.json}")
    if args.html:
        page = build_page(build, placed)
        Path(args.html).write_text(page, encoding="utf-8")
        print(f"Wrote {args.html} ({len(page) / 1e6:.1f} MB)")


def _json_value(v: str):
    if v == "":
        return None
    try:
        f = float(v)
    except ValueError:
        return v
    if not math.isfinite(f):
        return None
    return int(f) if f.is_integer() and "." not in v else round(f, 4)


def build_page(build: Path, placed: Optional[List[dict]] = None) -> str:
    """The explorer page for a build directory, optionally with placed (new) crystals marked."""
    from plotly.offline import get_plotlyjs

    with open(build / "explorer_table.tsv", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        cols = next(reader)
        rows = list(reader)
    text_cols = {"pdb", "split", "spacegroup", "crystal_system", "component", "family"}
    data = {c: [r[k] if c in text_cols else _json_value(r[k]) for r in rows] for k, c in enumerate(cols)}
    nb = np.load(build / "neighbours.npz")
    neighbours = {k: (nb[k].astype(np.float64).round(4).tolist() if k.endswith("_dist") else nb[k].tolist())
                  for k in nb.files if k != "names"}
    summary = json.loads((build / "summary.json").read_text())
    counts = ", ".join(f"{n:,} {s}" for s, n in summary["splits"].items())
    meta = {"vectors": list(VECTORS), "projections": list(PROJECTIONS), "colour": COLOUR_FIELDS,
            "hover": HOVER_FIELDS, "summary": summary}
    blob = json.dumps({"D": data, "NB": neighbours, "META": meta, "P": placed or []}, separators=(",", ":")).encode()
    payload = base64.b64encode(gzip.compress(blob, compresslevel=9)).decode("ascii")
    page = (HTML_TEMPLATE.replace("__PLOTLY__", get_plotlyjs())
            .replace("__COUNTS__", f"{summary['n_crystals']:,} crystals ({counts})")
            .replace("__PAYLOAD__", payload))
    return page


def cmd_html(args: argparse.Namespace) -> None:
    placed = json.loads(Path(args.placed).read_text()) if args.placed else None
    page = build_page(Path(args.build_dir), placed)
    Path(args.out).write_text(page, encoding="utf-8")
    print(f"Wrote {args.out} ({len(page) / 1e6:.1f} MB)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="Save fusion and encoder vectors (clean view) for training/validation splits.")
    e.add_argument("--checkpoint", required=True, help="U-Net checkpoint (best_unet.pt).")
    e.add_argument("--split", required=True, nargs="+", help="Training and/or validation split files.")
    e.add_argument("--map-dir", help="Read <map-dir>/<name>.npy instead of the path in the split file.")
    e.add_argument("--metadata-tsv", help="map_metadata.tsv with the pre-phasing features.")
    e.add_argument("--batch-size", type=int, default=16)
    e.add_argument("--workers", type=int, default=16)
    e.add_argument("--out", required=True)
    e.set_defaults(func=cmd_extract)

    b = sub.add_parser("build", help="Head context vectors, 2-D projections, neighbours and the crystal table.")
    b.add_argument("--embeddings", required=True, help="Output of 'extract'.")
    b.add_argument("--crystals", required=True, help="results.tsv")
    b.add_argument("--head", required=True, help="Copy-number head checkpoint, for the head_context vector.")
    b.add_argument("--srf-tsv", help="SRF/tNCS table (needed if the head uses SRF features).")
    b.add_argument("--manifest", help="dataset_build/manifest.tsv, for sequence component, family, release date.")
    b.add_argument("--out-dir", required=True)
    b.add_argument("--workers", type=int, default=32)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--trust-n", type=int, default=5000, help="Crystals sampled to score map trustworthiness.")
    b.set_defaults(func=cmd_build)

    h = sub.add_parser("html", help="Write the self-contained interactive explorer page.")
    h.add_argument("--build-dir", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--placed", help="JSON written by 'place --json': mark those crystals on the page.")
    h.set_defaults(func=cmd_html)

    q = sub.add_parser("place", help="Place new crystals (.mtz, .cif, .map, or a .txt list) on the maps and list "
                                     "their nearest training/validation crystals.")
    q.add_argument("inputs", nargs="+", help="Structure-factor or map files, or .txt files listing them.")
    q.add_argument("--checkpoint", required=True, help="The U-Net checkpoint the build was made with.")
    q.add_argument("--build-dir", required=True, help="Output directory of 'build'.")
    q.add_argument("--protomer-mw", type=float,
                   help="Protomer (or one-complex) MW in Da: enables copy number and the head_context space.")
    q.add_argument("--head", help="Copy-number head (default: the one the build used).")
    q.add_argument("--embeddings", help="Reference embeddings (default: the ones the build used).")
    q.add_argument("--d-min-hint", type=float, help="Resolution (A) if the input does not carry it.")
    q.add_argument("--neighbours", type=int, default=N_NEIGHBOURS)
    q.add_argument("--gpu", action="store_true")
    q.add_argument("--json", help="Write the placements here (reusable with 'html --placed').")
    q.add_argument("--html", help="Write an explorer page with these crystals marked.")
    q.set_defaults(func=cmd_place)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
