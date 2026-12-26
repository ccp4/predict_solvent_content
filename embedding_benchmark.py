#!/usr/bin/env python3
"""
What do the learned Patterson embeddings already encode, and how useful are their nearest neighbours?

  probe      For each structural target (structure_labels.py) and each feature set, train a linear probe and a
             small MLP on the training split (early stopping on a 10% holdout of training components) and score
             them on validation: R^2 for continuous targets, ROC AUC for binary ones, accuracy for CATH class.
             Feature sets: the 17 pre-phasing metadata the U-Net is given (baseline), the encoder, fusion and
             head_context vectors (embedding_explorer.py), and encoder + metadata.
  retrieval  Validation crystals query the training crystals (validation and training share no sequence family,
             so every hit is a different protein). Per space: agreement of the 10 nearest neighbours in copy
             number, solvent content, CATH class/topology/superfamily, Pfam, secondary structure and shape, and
             the TM-score between each query's largest chain and those of its neighbours. Baselines: random
             training crystals and the metadata space; plus an equal-weight combination of the three vectors, and
             an upper-bound "oracle" space built from the true secondary-structure and shape labels (what a perfect
             secondary-structure + shape model could retrieve). --combine adds equal-weight combinations of
             spaces; --predicted-labels adds the practical version of the oracle: the labels are predicted for
             each query from map-derived features and the training crystals are searched by their true labels.

Never reads the test split.

  python embedding_benchmark.py probe --explorer-dir training_runs/embedding_explorer \
      --labels dataset_build/structure_labels.tsv --crystals results.tsv --manifest dataset_build/manifest.tsv \
      --metadata-tsv ~/map_metadata.tsv --out-dir training_runs/embedding_benchmark
  python embedding_benchmark.py retrieval ...same arguments... --workers 40
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

# (target, kind, transform). kind: reg | bin | cls. Targets marked "mw" are given to head_context via the MW.
TARGETS: List[Tuple[str, str, str]] = [
    ("frac_helix", "reg", ""), ("frac_strand", "reg", ""), ("frac_coil", "reg", ""),
    ("mean_helix_len", "reg", ""), ("mean_strand_len", "reg", ""),
    ("protomer_residues", "reg", "log"), ("n_copies", "reg", "log"), ("n_chains", "reg", "log"),
    ("chain_rg", "reg", "log"), ("chain_asphericity", "reg", ""), ("chain_elongation", "reg", "log"),
    ("chain_dmax", "reg", "log"), ("disorder_frac", "reg", ""), ("ligand_mass_frac", "reg", ""),
    ("contact_partners", "reg", ""), ("crystal_contact_frac", "reg", ""), ("true_solvent", "reg", ""),
    ("heteromer", "bin", ""), ("has_tncs", "bin", ""), ("has_ncs2", "bin", ""), ("has_ncs3", "bin", ""),
    ("has_metal", "bin", ""), ("has_glycan", "bin", ""), ("cath_class_main", "cls", ""),
]
MW_TARGETS = {"protomer_residues", "n_copies", "n_chains"}
CATH_CLASSES = ("1", "2", "3", "4")
ORACLE_LABELS = (("frac_helix", ""), ("frac_strand", ""), ("mean_helix_len", ""), ("mean_strand_len", ""),
                 ("chain_rg", "log"), ("chain_asphericity", ""), ("chain_elongation", "log"), ("chain_dmax", "log"),
                 ("protomer_residues", "log"))
SPACES = ("metadata", "encoder", "fusion", "head_context")
K = 10


# --------------------------------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------------------------------

def _f(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


class Data:
    """Vectors, metadata and labels for the explorer's crystals, aligned by name."""

    def __init__(self, args: argparse.Namespace) -> None:
        from copy_number import _read_crystals
        from dl_common import load_dl_metadata_tsv

        ex = Path(args.explorer_dir)
        nb = np.load(ex / "neighbours.npz")
        self.names = [str(n) for n in nb["names"]]
        summary = json.loads((ex / "summary.json").read_text())
        e = np.load(summary.get("embeddings") or ex / "embeddings.npz")
        pos = {str(n): i for i, n in enumerate(e["names"])}
        order = np.array([pos[n] for n in self.names])
        self.split = np.array([str(s) for s in e["split"]])[order]
        if any("test" in s for s in self.split):
            raise SystemExit("Embeddings contain test-split crystals; the test split stays untouched.")
        hc = np.load(ex / "head_context.npz")
        assert [str(n) for n in hc["names"]] == self.names
        meta_map = load_dl_metadata_tsv(Path(args.metadata_tsv))
        meta = np.stack([meta_map.get(n.lower(), np.full(17, np.nan, np.float32)) for n in self.names])
        self.vectors: Dict[str, np.ndarray] = {
            "metadata": meta.astype(np.float32), "encoder": e["encoder"][order].astype(np.float32),
            "fusion": e["fusion"][order].astype(np.float32), "head_context": hc["head_context"].astype(np.float32)}
        self.extra: List[str] = []
        for spec in getattr(args, "extra_space", None) or []:
            name, rest = spec.split("=", 1)
            path, key = rest.rsplit(":", 1)
            z = np.load(path)
            zpos = {str(n).lower(): i for i, n in enumerate(z["names"])}
            missing = [n for n in self.names if n.lower() not in zpos]
            if missing:
                raise SystemExit(f"--extra-space {name}: {len(missing)} crystals missing from {path}")
            self.vectors[name] = z[key][[zpos[n.lower()] for n in self.names]].astype(np.float32)
            self.extra.append(name)
        self.train = self.split == "training"
        self.val = self.split == "validation"

        crystals = _read_crystals(args.crystals)
        labels = {r["pdb"]: r for r in csv.DictReader(open(args.labels, encoding="utf-8"), delimiter="\t")
                  if not r.get("error")}
        self.label_rows = [labels.get(n.lower(), {}) for n in self.names]
        cr = [crystals.get(n.lower(), {}) for n in self.names]
        self.raw: Dict[str, np.ndarray] = {}
        for t, kind, _ in TARGETS:
            if t == "n_copies":
                self.raw[t] = np.array([_f(r.get("real_nmol")) for r in cr])
            elif t == "true_solvent":
                self.raw[t] = np.array([_f(r.get("real_solv")) for r in cr])
            elif kind == "cls":
                self.raw[t] = np.array([r.get(t, "") for r in self.label_rows], dtype=object)
            else:
                self.raw[t] = np.array([_f(r.get(t)) for r in self.label_rows])
        self.n_labelled = sum(1 for r in self.label_rows if r)
        manifest = {r["pdb_code"].lower(): r for r in csv.DictReader(open(args.manifest, encoding="utf-8"),
                                                                     delimiter="\t")}
        self.component = np.array([manifest.get(n.lower(), {}).get("component", "") for n in self.names])

    def target(self, name: str, kind: str, transform: str) -> Tuple[np.ndarray, np.ndarray]:
        """(y, valid mask). Regression targets are returned raw (transformed); classes as integer codes."""
        v = self.raw[name]
        if kind == "cls":
            y = np.array([CATH_CLASSES.index(c) if c in CATH_CLASSES else -1 for c in v])
            return y, y >= 0
        y = v.astype(np.float64)
        if transform == "log":
            y = np.where(y > 0, np.log10(np.where(y > 0, y, 1.0)), np.nan)
        return y, np.isfinite(y)


def _prep(x: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Standardise on training rows; NaN -> 0 with missing indicators for columns that have any."""
    x = x.astype(np.float32).copy()
    miss = ~np.isfinite(x)
    mean = np.nanmean(np.where(miss, np.nan, x)[train], axis=0)
    std = np.nanstd(np.where(miss, np.nan, x)[train], axis=0)
    std[~np.isfinite(std) | (std < 1e-6)] = 1.0
    mean[~np.isfinite(mean)] = 0.0
    z = np.where(miss, 0.0, (x - mean) / std).astype(np.float32)
    cols = miss.any(0)
    return np.concatenate([z, miss[:, cols].astype(np.float32)], axis=1) if cols.any() else z


# --------------------------------------------------------------------------------------------------------------
# probes
# --------------------------------------------------------------------------------------------------------------

def _auc(score: np.ndarray, y: np.ndarray) -> float:
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    # average ranks over ties
    allv = np.concatenate([pos, neg])
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = sums[inv] / counts[inv]
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def train_probe(x_tr, y_tr, x_ho, y_ho, kind: str, n_out: int, mlp: bool, device, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    d = x_tr.shape[1]
    model = (nn.Sequential(nn.Linear(d, 256), nn.SiLU(), nn.Dropout(0.1), nn.Linear(256, n_out)) if mlp
             else nn.Linear(d, n_out)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2 if mlp else 1e-3)
    xt, yt = torch.from_numpy(x_tr).to(device), torch.from_numpy(y_tr).to(device)
    xh, yh = torch.from_numpy(x_ho).to(device), torch.from_numpy(y_ho).to(device)

    def loss_fn(out, y):
        if kind == "reg":
            return nn.functional.mse_loss(out[:, 0], y)
        if kind == "bin":
            return nn.functional.binary_cross_entropy_with_logits(out[:, 0], y)
        return nn.functional.cross_entropy(out, y)

    best, best_state, bad = float("inf"), None, 0
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for _epoch in range(80):
        model.train()
        perm = torch.randperm(len(xt), generator=gen)
        for s in range(0, len(perm), 1024):
            i = perm[s: s + 1024].to(device)
            loss = loss_fn(model(xt[i]), yt[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            h = float(loss_fn(model(xh), yh))
        if h < best - 1e-5:
            best, best_state, bad = h, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 6:
                break
    model.load_state_dict(best_state)
    return model.eval()


def _holdout(data: "Data") -> np.ndarray:
    """10% of training sequence components, held out of probe fitting for early stopping."""
    rng = np.random.default_rng(12345)
    comps = np.unique(data.component[data.train])
    ho_comps = set(rng.choice(comps, size=int(0.1 * len(comps)), replace=False).tolist())
    return data.train & np.array([c in ho_comps for c in data.component])


def _features(data: "Data", spec: str) -> np.ndarray:
    """Concatenation of the standardised feature sets named in 'a+b+...'."""
    return np.concatenate([_prep(data.vectors[q], data.train) for q in spec.split("+")], axis=1)


def cmd_probe(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Data(args)
    holdout = _holdout(data)
    fit = data.train & ~holdout
    print(f"{data.n_labelled} crystals with structure labels; probes fit on {fit.sum()} training crystals, "
          f"stop on {holdout.sum()} (training-component holdout), scored on {data.val.sum()} validation", flush=True)

    feature_sets = {s: _prep(data.vectors[s], data.train) for s in (*SPACES, *data.extra)}
    feature_sets["encoder+metadata"] = np.concatenate([feature_sets["encoder"], feature_sets["metadata"]], axis=1)
    for spec in args.combine or []:
        name, parts = spec.split("=", 1)
        feature_sets[name] = _features(data, parts)
    rows = []
    for t, kind, tr in TARGETS:
        if args.targets and t not in args.targets:
            continue
        y, ok = data.target(t, kind, tr)
        if kind == "reg":
            mu, sd = y[fit & ok].mean(), y[fit & ok].std()
            yz = ((y - mu) / sd).astype(np.float32)
        elif kind == "bin":
            yz = y.astype(np.float32)
        else:
            yz = y.astype(np.int64)
        n_out = len(CATH_CLASSES) if kind == "cls" else 1
        for fs, x in feature_sets.items():
            for mlp in (False, True):
                m = train_probe(x[fit & ok], yz[fit & ok], x[holdout & ok], yz[holdout & ok], kind, n_out, mlp,
                                device)
                with torch.no_grad():
                    out = m(torch.from_numpy(x[data.val & ok]).to(device)).cpu().numpy()
                yv = y[data.val & ok]
                rec = {"target": t, "kind": kind, "features": fs, "model": "mlp" if mlp else "linear",
                       "n_val": int(len(yv)), "sees_mw": int(fs == "head_context" and t in MW_TARGETS)}
                if kind == "reg":
                    pred = out[:, 0] * sd + mu
                    rec["r2"] = float(1 - ((pred - yv) ** 2).sum() / ((yv - yv.mean()) ** 2).sum())
                    rec["mae"] = float(np.abs(pred - yv).mean())
                elif kind == "bin":
                    rec["auc"] = _auc(out[:, 0], yv.astype(int))
                    rec["pos_rate"] = float(yv.mean())
                else:
                    pc = out.argmax(1)
                    rec["acc"] = float((pc == yv).mean())
                    rec["balanced_acc"] = float(np.mean([(pc[yv == c] == c).mean() for c in np.unique(yv)]))
                    rec["majority_acc"] = float(np.bincount(yv).max() / len(yv))
                rows.append(rec)
                score = rec.get("r2", rec.get("auc", rec.get("acc")))
                print(f"{t:22s} {fs:17s} {rec['model']:6s} {score:.3f}", flush=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["target", "kind", "features", "model", "n_val", "sees_mw", "r2", "mae", "auc", "pos_rate", "acc",
            "balanced_acc", "majority_acc"]
    with open(out / "probe_results.tsv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"Wrote {out / 'probe_results.tsv'}")


# --------------------------------------------------------------------------------------------------------------
# retrieval
# --------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def _unit(x: np.ndarray, train: np.ndarray, device) -> torch.Tensor:
    z = torch.from_numpy(_prep(x, train)).to(device)
    return nn.functional.normalize(z, dim=1)


@torch.no_grad()
def search(spaces: Dict[str, torch.Tensor], q_idx: np.ndarray, db_idx: np.ndarray, k: int) -> np.ndarray:
    """Top-k database rows (indices into the full arrays) for each query, by mean cosine over the given spaces."""
    dev = next(iter(spaces.values())).device
    qi, di = torch.from_numpy(q_idx).to(dev), torch.from_numpy(db_idx).to(dev)
    out = []
    for s in range(0, len(qi), 1024):
        sim = sum(u[qi[s: s + 1024]] @ u[di].T for u in spaces.values()) / len(spaces)
        out.append(di[sim.topk(k, dim=1).indices].cpu().numpy())
    return np.concatenate(out)


_CHAINS: Dict[str, object] = {}


def _tm_init(path: str) -> None:
    z = np.load(path)
    _CHAINS["pos"] = {str(n): i for i, n in enumerate(z["names"])}
    _CHAINS["ca"], _CHAINS["off"], _CHAINS["len"], _CHAINS["seq"] = z["ca"], z["offsets"], z["lengths"], z["seq"]


def _chain(name: str):
    i = _CHAINS["pos"].get(name.lower())
    if i is None:
        return None
    o, n = int(_CHAINS["off"][i]), int(_CHAINS["len"][i])
    return _CHAINS["ca"][o: o + n].astype(np.float64), str(_CHAINS["seq"][i])


def _tm_pair(pair: Tuple[str, str]) -> float:
    import tmtools

    a, b = _chain(pair[0]), _chain(pair[1])
    if a is None or b is None or len(a[0]) < 20 or len(b[0]) < 20 or max(len(a[0]), len(b[0])) > 2500:
        return float("nan")
    return float(tmtools.tm_align(a[0], b[0], a[1], b[1]).tm_norm_chain1)


def _set(s: str) -> set:
    return set(x for x in s.split(";") if x) if s else set()


def cmd_retrieval(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Data(args)
    q_idx, db_idx = np.where(data.val)[0], np.where(data.train)[0]
    units = {s: _unit(data.vectors[s], data.train, device) for s in (*SPACES, *data.extra)}
    rng = np.random.default_rng(0)
    neighbours = {"random": db_idx[rng.integers(0, len(db_idx), size=(len(q_idx), K))]}
    for s in SPACES:
        neighbours[s] = search({s: units[s]}, q_idx, db_idx, K)
    neighbours["encoder+fusion"] = search({s: units[s] for s in ("encoder", "fusion")}, q_idx, db_idx, K)
    neighbours["all three vectors"] = search({s: units[s] for s in ("encoder", "fusion", "head_context")},
                                             q_idx, db_idx, K)
    for s in data.extra:
        neighbours[s] = search({s: units[s]}, q_idx, db_idx, K)
        neighbours[f"{s} + head_context"] = search({s: units[s], "head_context": units["head_context"]},
                                                   q_idx, db_idx, K)
    # Upper bound for a secondary-structure + shape model: neighbours by the TRUE labels (not available for a new
    # crystal). Crystals lacking any of these labels are excluded from that space's database.
    oracle = np.stack([data.target(t, "reg", tr)[0] for t, tr in ORACLE_LABELS], axis=1)
    have = np.isfinite(oracle).all(1)
    oracle = np.where(have[:, None], oracle, 0.0).astype(np.float32)
    o_unit = nn.functional.normalize(torch.from_numpy(_prep(oracle, data.train & have)).to(device), dim=1)
    neighbours["oracle: true SS + shape labels"] = search({"o": o_unit}, q_idx, db_idx[have[db_idx]], K)
    for spec in args.combine or []:
        name, parts = spec.split("=", 1)
        neighbours[name] = search({q: units[q] for q in parts.split("+")}, q_idx, db_idx, K)
    # The practical version of the oracle: MLP probes predict the same labels from map-derived features for the
    # query, and the database (structures already in the PDB) is searched by its true labels.
    if args.predicted_labels:
        holdout = _holdout(data)
        fit = data.train & ~holdout
        mu, sd = oracle[data.train & have].mean(0), oracle[data.train & have].std(0)
        true_z = torch.from_numpy(((oracle - mu) / sd).astype(np.float32)).to(device)
        qt = torch.from_numpy(q_idx).to(device)
        for spec in args.predicted_labels:
            name, parts = spec.split("=", 1)
            x = _features(data, parts)
            pred = np.zeros_like(oracle)
            for c, (t, tr) in enumerate(ORACLE_LABELS):
                y, ok = data.target(t, "reg", tr)
                yz = ((y - mu[c]) / sd[c]).astype(np.float32)
                m = train_probe(x[fit & ok], yz[fit & ok], x[holdout & ok], yz[holdout & ok], "reg", 1, True, device)
                with torch.no_grad():
                    pred[:, c] = m(torch.from_numpy(x).to(device))[:, 0].cpu().numpy()
                v = data.val & ok
                r2 = 1 - ((pred[v, c] - yz[v]) ** 2).sum() / ((yz[v] - yz[v].mean()) ** 2).sum()
                print(f"  {name}: {t} validation R2 {r2:.3f}", flush=True)
            # Queries carry predicted labels, database rows their true ones; search() indexes one tensor.
            mixed = true_z.clone()
            mixed[qt] = torch.from_numpy(pred.astype(np.float32)).to(device)[qt]
            neighbours[name] = search({"p": nn.functional.normalize(mixed, dim=1)}, q_idx, db_idx[have[db_idx]], K)
    print(f"{len(q_idx)} validation queries against {len(db_idx)} training crystals", flush=True)

    lab = data.label_rows
    n_copies = data.raw["n_copies"]
    solv = data.raw["true_solvent"]
    helix, strand = data.raw["frac_helix"], data.raw["frac_strand"]
    rg = data.raw["chain_rg"]
    cath = [_set(r.get("cath_domains", "")) for r in lab]
    cath_t = [set(".".join(c.split(".")[:3]) for c in s) for s in cath]
    cath_c = np.array([r.get("cath_class_main", "") for r in lab], dtype=object)
    pfam = [_set(r.get("pfam", "")) for r in lab]

    # TM-scores: every query against its top-5 neighbours in each space (cached by pair).
    pairs = sorted({(data.names[q], data.names[j]) for nbr in neighbours.values()
                    for q, row in zip(q_idx, nbr) for j in row[:5]})
    print(f"TM-align on {len(pairs)} query-neighbour pairs ...", flush=True)
    with mp.Pool(args.workers, initializer=_tm_init, initargs=(str(Path(args.labels).with_suffix(".chains.npz")),)) as pool:
        tms = dict(zip(pairs, pool.map(_tm_pair, pairs, chunksize=64)))

    rows = []
    for space, nbr in neighbours.items():
        r: Dict[str, object] = {"space": space}
        qn, nn_ = n_copies[q_idx], n_copies[nbr]
        r["same_n@1"] = float(np.nanmean(nn_[:, 0] == qn))
        r["same_n@10"] = float(np.nanmean(nn_ == qn[:, None]))
        r["knn_solvent_rmse"] = float(np.sqrt(np.nanmean((np.nanmean(solv[nbr], axis=1) - solv[q_idx]) ** 2)))
        r["helix_strand_diff@10"] = float(np.nanmean(np.abs(helix[nbr] - helix[q_idx, None])
                                                     + np.abs(strand[nbr] - strand[q_idx, None])))
        r["log_rg_diff@10"] = float(np.nanmean(np.abs(np.log10(rg[nbr]) - np.log10(rg[q_idx, None]))))
        for label, sets in (("cath_topology", cath_t), ("cath_superfamily", cath), ("pfam", pfam)):
            frac, hit = [], []
            for q, row in zip(q_idx, nbr):
                if not sets[q]:
                    continue
                m = [bool(sets[q] & sets[j]) for j in row if sets[j]]
                if m:
                    frac.append(np.mean(m))
                    hit.append(any(m))
            r[f"{label}_shared@10"] = float(np.mean(frac)) if frac else float("nan")
            r[f"{label}_hit@10"] = float(np.mean(hit)) if hit else float("nan")
        cc = [(cath_c[j] == cath_c[q]) for q, row in zip(q_idx, nbr) if cath_c[q] for j in row if cath_c[j]]
        r["cath_class_same@10"] = float(np.mean(cc)) if cc else float("nan")
        tm1 = np.array([tms.get((data.names[q], data.names[row[0]]), np.nan) for q, row in zip(q_idx, nbr)])
        tm5 = np.array([np.nanmax([tms.get((data.names[q], data.names[j]), np.nan) for j in row[:5]] + [-1])
                        for q, row in zip(q_idx, nbr)])
        tm5 = np.where(tm5 < 0, np.nan, tm5)
        r["tm@1"] = float(np.nanmean(tm1))
        r["tm>0.5@1"] = float(np.nanmean(tm1 > 0.5))
        r["best_tm@5"] = float(np.nanmean(tm5))
        r["best_tm>0.5@5"] = float(np.nanmean(tm5 > 0.5))
        rows.append(r)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "retrieval_results.tsv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    np.savez(out / "retrieval_neighbours.npz", queries=np.array([data.names[q] for q in q_idx]),
             **{s.replace(" ", "_").replace("+", "_"): np.array(data.names)[n] for s, n in neighbours.items()})
    print(f"Wrote {out / 'retrieval_results.tsv'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, func in (("probe", cmd_probe), ("retrieval", cmd_retrieval)):
        s = sub.add_parser(name)
        if name == "probe":
            s.add_argument("--targets", nargs="+", help="Only these targets (default: all).")
            s.add_argument("--combine", action="append",
                           help="NAME=a+b: also probe the concatenation of feature sets a and b. Repeatable.")
        else:
            s.add_argument("--combine", action="append",
                           help="NAME=a+b: also search by the mean cosine over spaces a and b. Repeatable.")
            s.add_argument("--predicted-labels", action="append",
                           help="NAME=a+b: predict the oracle's secondary-structure and shape labels from feature "
                                "sets a+b (MLP probes fit on training) for each query, and search the training "
                                "crystals by their true labels. Repeatable.")
        s.add_argument("--explorer-dir", required=True, help="Output of embedding_explorer.py build.")
        s.add_argument("--labels", required=True, help="structure_labels.py output (with its .chains.npz).")
        s.add_argument("--crystals", required=True, help="results.tsv")
        s.add_argument("--manifest", required=True, help="dataset_build/manifest.tsv (sequence components).")
        s.add_argument("--metadata-tsv", required=True, help="map_metadata.tsv (the 17 pre-phasing features).")
        s.add_argument("--out-dir", required=True)
        s.add_argument("--workers", type=int, default=32)
        s.add_argument("--extra-space", action="append",
                       help="NAME=path.npz:key: another vector per crystal (npz with 'names' and the key), e.g. "
                            "structure=training_runs/structure_unet/embeddings.npz:embedding. Repeatable.")
        s.set_defaults(func=func)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
