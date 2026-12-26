#!/usr/bin/env python3
"""
Learn an embedding in which crystals of similar fold are close, supervised directly by TM-scores between their
largest chains, rather than by summary labels.

  pairs   Mine candidate partners for every training crystal and TM-align each pair (both normalisations):
          nearest neighbours in an existing embedding from other sequence components (hard candidates), crystals
          from other components sharing a CATH topology or Pfam family (likely positives), one crystal of the
          same component (same protein, another crystal form) and random crystals. A sample of validation
          crystals gets candidates from the training crystals the same way; those pairs are used only to choose
          the best epoch.
  cache   Run a train_structure.py checkpoint (normally the one with the intensity-profile branch) over the
          maps and save the features its head sees (pooled map features + profile encoding): one clean view
          for every crystal and --views - 1 augmented views of each training crystal.
  train   A metric head (MLP -> unit vector) on the cached features. For each training anchor, the cosine
          similarities to its candidates are fitted to the TM-scores with a listwise loss: KL divergence between
          softmax(TM / t_target) and softmax(cos / t). The other anchors in the batch are added as negatives
          with the mean TM-score of random pairs. Best epoch by the mean TM-score of the top-ranked candidate
          of each validation query. Writes embeddings.npz for embedding_benchmark.py --extra-space.

Training crystals only for fitting; validation for stopping; the test split is refused.

  python fold_metric.py pairs --embeddings training_runs/structure_profile_unet/embeddings.npz \
      --labels dataset_build/structure_labels.tsv --manifest dataset_build/manifest.tsv \
      --out training_runs/fold_metric/pairs.npz --workers 44
  python fold_metric.py cache --checkpoint training_runs/structure_profile_unet/best_structure.pt \
      --split ~/training_data.txt ~/validation_data.txt --map-dir ~/maps_out \
      --profiles training_runs/structure_unet/shell_profiles.npz --out training_runs/fold_metric/features.npz
  python fold_metric.py train --features training_runs/fold_metric/features.npz \
      --pairs training_runs/fold_metric/pairs.npz --manifest dataset_build/manifest.tsv \
      --out-dir training_runs/fold_metric
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn

SOURCES = ("knn", "shared_cath_pfam", "same_component", "random")
RANDOM_PAIR_TM = 0.27  # mean TM-score (query-normalised) of random training pairs; imputed for in-batch negatives


def _refuse_test_splits(split: np.ndarray) -> None:
    if any("test" in str(s) for s in split):
        raise SystemExit("Input contains test-split crystals; the test split stays untouched.")


def _components(manifest: str, names: Sequence[str]) -> np.ndarray:
    m = {r["pdb_code"].lower(): r["component"] for r in csv.DictReader(open(manifest, encoding="utf-8"),
                                                                      delimiter="\t")}
    return np.array([m.get(n.lower(), f"?{n}") for n in names])


# --------------------------------------------------------------------------------------------------------------
# pairs
# --------------------------------------------------------------------------------------------------------------

_CH: Dict[str, object] = {}


def _tm_init(path: str) -> None:
    z = np.load(path)
    _CH["pos"] = {str(n): i for i, n in enumerate(z["names"])}
    _CH["ca"], _CH["off"], _CH["len"], _CH["seq"] = z["ca"], z["offsets"], z["lengths"], z["seq"]


def _chain(name: str):
    i = _CH["pos"].get(name.lower())
    if i is None:
        return None
    o, n = int(_CH["off"][i]), int(_CH["len"][i])
    return _CH["ca"][o: o + n].astype(np.float64), str(_CH["seq"][i])


def _tm_both(pair):
    import tmtools

    a, b = _chain(pair[0]), _chain(pair[1])
    if a is None or b is None or len(a[0]) < 20 or len(b[0]) < 20 or max(len(a[0]), len(b[0])) > 2500:
        return float("nan"), float("nan")
    r = tmtools.tm_align(a[0], b[0], a[1], b[1])
    return float(r.tm_norm_chain1), float(r.tm_norm_chain2)


@torch.no_grad()
def _knn_other_component(x: np.ndarray, comp: np.ndarray, q_idx: np.ndarray, db_idx: np.ndarray, k: int,
                         device) -> np.ndarray:
    """k nearest database rows (cosine on training-standardised vectors) of each query, other components only."""
    mu, sd = x[db_idx].mean(0), x[db_idx].std(0) + 1e-6
    u = nn.functional.normalize(torch.from_numpy(((x - mu) / sd).astype(np.float32)).to(device), dim=1)
    _, comp_id = np.unique(comp, return_inverse=True)
    cid = torch.from_numpy(comp_id).to(device)
    di = torch.from_numpy(db_idx).to(device)
    out = []
    for s in range(0, len(q_idx), 1024):
        qi = torch.from_numpy(q_idx[s: s + 1024]).to(device)
        sim = u[qi] @ u[di].T
        sim[cid[qi][:, None] == cid[di][None, :]] = -2.0
        out.append(di[sim.topk(k, dim=1).indices].cpu().numpy())
    return np.concatenate(out)


def cmd_pairs(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    e = np.load(args.embeddings)
    names = [str(n) for n in e["names"]]
    split = np.array([str(s) for s in e["split"]])
    _refuse_test_splits(split)
    x = e[args.key].astype(np.float32)
    comp = _components(args.manifest, names)
    labels = {r["pdb"]: r for r in csv.DictReader(open(args.labels, encoding="utf-8"), delimiter="\t")
              if not r.get("error")}
    chains = np.load(Path(args.labels).with_suffix(".chains.npz"))
    have_chain = {str(n) for n in chains["names"]}
    ok = np.array([n.lower() in have_chain for n in names])
    tr = np.where((split == "training") & ok)[0]
    va_all = np.where((split == "validation") & ok)[0]
    rng = np.random.default_rng(args.seed)
    va = np.sort(rng.choice(va_all, size=min(args.val_queries, len(va_all)), replace=False))
    if args.max_anchors:  # quick tests only
        tr_anchor = np.sort(rng.choice(tr, size=min(args.max_anchors, len(tr)), replace=False))
    else:
        tr_anchor = tr
    print(f"{len(tr)} training anchors, {len(va)} validation queries (of {len(va_all)})", flush=True)

    # crystals sharing a CATH topology or Pfam family, indexed over training crystals
    def keys(i):
        r = labels.get(names[i].lower(), {})
        topo = {"T" + ".".join(c.split(".")[:3]) for c in r.get("cath_domains", "").split(";") if c}
        pf = {"P" + p for p in r.get("pfam", "").split(";") if p}
        return topo | pf

    index: Dict[str, List[int]] = defaultdict(list)
    for i in tr:
        for kk in keys(i):
            index[kk].append(int(i))
    by_comp: Dict[str, List[int]] = defaultdict(list)
    for i in tr:
        by_comp[comp[i]].append(int(i))

    pairs: Dict[tuple, int] = {}  # (anchor, candidate) -> source

    def add(a, c, src):
        if a != c and (a, c) not in pairs:
            pairs[(a, c)] = src

    for anchors, k, n_shared, n_same, n_rand in ((tr_anchor, args.knn, args.shared, args.same_component, args.random),
                                                 (va, args.val_knn, args.val_shared, 0, args.val_random)):
        nn_idx = _knn_other_component(x, comp, anchors, tr, k, device)
        for a, row in zip(anchors, nn_idx):
            a = int(a)
            for c in row:
                add(a, int(c), 0)
            pool = sorted({j for kk in keys(a) for j in index.get(kk, ()) if comp[j] != comp[a]})
            for c in rng.permutation(pool)[:n_shared]:
                add(a, int(c), 1)
            same = [j for j in by_comp.get(comp[a], ()) if j != a]
            for c in rng.permutation(same)[:n_same]:
                add(a, int(c), 2)
            for c in rng.choice(tr, size=n_rand, replace=False):
                add(a, int(c), 3)
    keys_sorted = sorted(pairs)
    unordered = sorted({(min(a, c), max(a, c)) for a, c in keys_sorted})
    print(f"{len(keys_sorted)} directed pairs, {len(unordered)} to TM-align ...", flush=True)
    t0 = time.time()
    with mp.Pool(args.workers, initializer=_tm_init, initargs=(str(Path(args.labels).with_suffix(".chains.npz")),)) as pool:
        res = pool.map(_tm_both, [(names[a], names[c]) for a, c in unordered], chunksize=64)
    tm = dict(zip(unordered, res))
    print(f"TM-align done in {time.time() - t0:.0f}s", flush=True)
    a_arr = np.array([a for a, _ in keys_sorted], np.int32)
    c_arr = np.array([c for _, c in keys_sorted], np.int32)
    tm_ac = np.array([tm[(min(a, c), max(a, c))][0 if a < c else 1] for a, c in keys_sorted], np.float32)
    tm_ca = np.array([tm[(min(a, c), max(a, c))][1 if a < c else 0] for a, c in keys_sorted], np.float32)
    src = np.array([pairs[k] for k in keys_sorted], np.int8)
    is_val = np.isin(a_arr, va)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, names=np.array(names), split=split, anchor=a_arr, cand=c_arr, tm_anchor=tm_ac,
             tm_cand=tm_ca, source=src, val_anchor=is_val, sources=np.array(SOURCES),
             mined_from=np.array(f"{args.embeddings}:{args.key}"))
    for s, name in enumerate(SOURCES):
        m = (src == s) & ~is_val & np.isfinite(tm_ac)
        if m.any():
            print(f"  training {name:18s} n={m.sum():7d} mean TM {tm_ac[m].mean():.3f}  TM>0.5 {np.mean(tm_ac[m] > 0.5):.3f}")
    m = is_val & np.isfinite(tm_ac)
    print(f"  validation pairs n={m.sum()} mean TM {tm_ac[m].mean():.3f}  TM>0.5 {np.mean(tm_ac[m] > 0.5):.3f}")
    print(f"Wrote {args.out}")


# --------------------------------------------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------------------------------------------

def cmd_cache(args: argparse.Namespace) -> None:
    from torch.utils.data import DataLoader

    import train_structure as ts

    ts._refuse_test(args.split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = ts.load_structure_model(args.checkpoint, device)
    names, paths, splits = [], [], []
    for s in args.split:
        n, p = ts.read_split(s, args.map_dir)
        names += n
        paths += p
        splits += [Path(s).stem.replace("_data", "")] * len(n)
    splits = np.array(splits)
    prof = None
    if ckpt.get("profile_dim"):
        prof = ts.prep_profiles(ts.load_profiles(args.profiles, names, ckpt["profile_key"]),
                                np.array(ckpt["profile_mean"], np.float32), np.array(ckpt["profile_std"], np.float32))
    captured: List[torch.Tensor] = []
    model.head.register_forward_pre_hook(lambda _m, inp: captured.append(inp[0].detach().float().cpu()))

    def run(idx: np.ndarray, augment: bool) -> np.ndarray:
        ds = ts.StructureMaps([paths[i] for i in idx], np.zeros((len(idx), len(ts.TARGETS))), np.ones(len(idx)),
                              augment=augment, profiles=None if prof is None else prof[idx])
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
        captured.clear()
        with torch.no_grad():
            for k, (vol, _z, _w, pr) in enumerate(dl):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    model(vol.to(device, non_blocking=True), pr.to(device))
                if k % 500 == 0:
                    print(f"  {'augmented' if augment else 'clean'} {min((k + 1) * args.batch_size, len(idx))}/{len(idx)}",
                          flush=True)
        return torch.cat(captured).numpy().astype(np.float16)

    all_idx = np.arange(len(names))
    clean = run(all_idx, False)
    tr_idx = np.where(splits == "training")[0]
    aug = np.stack([run(tr_idx, True) for _ in range(args.views - 1)]) if args.views > 1 else \
        np.zeros((0, len(tr_idx), clean.shape[1]), np.float16)
    np.savez(args.out, names=np.array(names), split=splits, clean=clean, aug=aug, aug_rows=tr_idx,
             checkpoint=np.array(args.checkpoint))
    print(f"Saved {clean.shape} clean + {aug.shape} augmented features to {args.out}")


# --------------------------------------------------------------------------------------------------------------
# train
# --------------------------------------------------------------------------------------------------------------

class FoldHead(nn.Module):
    def __init__(self, d_in: int, hidden: int, d_out: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, d_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(self.net(x.float()), dim=-1)


def _candidate_table(anchor, cand, tm, rows):
    """Padded [n_anchor, max_cand] candidate index and TM tables for the given anchor rows."""
    groups: Dict[int, List[int]] = defaultdict(list)
    for p in rows:
        groups[int(anchor[p])].append(p)
    anchors = np.array(sorted(groups), np.int64)
    width = max(len(v) for v in groups.values())
    c_tab = np.zeros((len(anchors), width), np.int64)
    t_tab = np.full((len(anchors), width), np.nan, np.float32)
    for r, a in enumerate(anchors):
        ps = groups[int(a)]
        c_tab[r, : len(ps)] = cand[ps]
        t_tab[r, : len(ps)] = tm[ps]
    return anchors, c_tab, t_tab


def cmd_train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f = np.load(args.features)
    p = np.load(args.pairs)
    names = [str(n) for n in f["names"]]
    split = np.array([str(s) for s in f["split"]])
    _refuse_test_splits(split)
    pos = {n: i for i, n in enumerate(names)}
    remap = np.array([pos.get(str(n), -1) for n in p["names"]])  # pairs index -> features index
    anchor, cand = remap[p["anchor"]], remap[p["cand"]]
    tm = (p["tm_anchor"] + p["tm_cand"]) / 2 if args.target == "mean" else p["tm_anchor"]
    good = (anchor >= 0) & (cand >= 0) & np.isfinite(tm)
    val_rows = np.where(good & p["val_anchor"])[0]
    tr_rows = np.where(good & ~p["val_anchor"])[0]
    tm_q = p["tm_anchor"]  # query-normalised TM for the validation metric, as in embedding_benchmark.py

    clean = torch.from_numpy(f["clean"].astype(np.float32)).to(device)
    aug_rows = f["aug_rows"]
    views = [clean] + [torch.from_numpy(np.zeros_like(f["clean"], dtype=np.float32)).to(device)
                       for _ in range(len(f["aug"]))]
    for v in range(len(f["aug"])):
        views[v + 1][:] = clean
        views[v + 1][torch.from_numpy(aug_rows).to(device)] = torch.from_numpy(f["aug"][v].astype(np.float32)).to(device)
    comp = _components(args.manifest, names)
    _, comp_id = np.unique(comp, return_inverse=True)
    comp_t = torch.from_numpy(comp_id).to(device)

    tr_a, tr_c, tr_t = _candidate_table(anchor, cand, tm, tr_rows)
    va_a, va_c, va_t = _candidate_table(anchor, cand, tm_q, val_rows)
    print(f"{len(tr_a)} training anchors ({len(tr_rows)} pairs, up to {tr_c.shape[1]} each); "
          f"{len(va_a)} validation queries ({len(val_rows)} pairs); {len(views)} feature views of "
          f"{clean.shape[1]} dims", flush=True)
    tr_c_t, tr_t_t = torch.from_numpy(tr_c).to(device), torch.from_numpy(tr_t).to(device)
    va_c_t, va_t_t = torch.from_numpy(va_c).to(device), torch.from_numpy(va_t).to(device)
    tr_a_t, va_a_t = torch.from_numpy(tr_a).to(device), torch.from_numpy(va_a).to(device)

    def val_metric(emb: torch.Tensor):
        s = (emb[va_a_t][:, None, :] * emb[va_c_t]).sum(-1)
        s = torch.where(torch.isnan(va_t_t), torch.full_like(s, -9.0), s)
        top = va_t_t.gather(1, s.argmax(1, keepdim=True))[:, 0]
        return float(top.mean()), float((top > 0.5).float().mean())

    # baseline: ranking candidates by the input features' own cosine
    base = nn.functional.normalize(clean - clean.mean(0), dim=1)
    b_tm, b_hit = val_metric(base)
    oracle = torch.nan_to_num(va_t_t, nan=-1.0).max(1).values
    print(f"validation top-1 candidate TM: input-feature cosine {b_tm:.3f} (TM>0.5 {b_hit:.3f}); "
          f"best possible {float(oracle.mean()):.3f} (TM>0.5 {float((oracle > 0.5).float().mean()):.3f})", flush=True)

    torch.manual_seed(args.seed)
    model = FoldHead(clean.shape[1], args.hidden, args.embed_dim, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    best, bad, history = -1.0, 0, []
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    for epoch in range(args.epochs):
        model.train()
        losses = []
        perm = torch.randperm(len(tr_a), generator=gen).to(device)
        for s in range(0, len(tr_a), args.batch_size):
            b = perm[s: s + args.batch_size]
            a_idx, c_idx, t = tr_a_t[b], tr_c_t[b], tr_t_t[b]
            va_ = views[int(torch.randint(len(views), (1,), generator=gen))]
            vc_ = views[int(torch.randint(len(views), (1,), generator=gen))]
            za = model(va_[a_idx])
            zc = model(vc_[c_idx.reshape(-1)]).reshape(*c_idx.shape, -1)
            s_c = (za[:, None, :] * zc).sum(-1)  # [B, M]
            s_b = za @ model(vc_[a_idx]).T  # in-batch anchors as negatives
            same = comp_t[a_idx][:, None] == comp_t[a_idx][None, :]
            logits = torch.cat([s_c, s_b], dim=1) / args.temperature
            target_tm = torch.cat([t, torch.full_like(s_b, RANDOM_PAIR_TM)], dim=1)
            valid = torch.cat([~torch.isnan(t), ~same], dim=1)
            logits = logits.masked_fill(~valid, -1e4)
            tgt = torch.nan_to_num(target_tm, nan=0.0) / args.target_temperature
            tgt = tgt.masked_fill(~valid, -1e4).softmax(1)
            loss = -(tgt * logits.log_softmax(1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            emb = torch.cat([model(clean[i: i + 8192]) for i in range(0, len(clean), 8192)])
        v_tm, v_hit = val_metric(emb)
        improved = v_tm > best + 1e-4
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_top1_tm": v_tm, "val_top1_tm>0.5": v_hit})
        print(f"Epoch {epoch:03d} loss {np.mean(losses):.4f} | val top-1 candidate TM {v_tm:.4f} (TM>0.5 {v_hit:.3f})"
              f"{' *' if improved else ''}", flush=True)
        if improved:
            best, bad = v_tm, 0
            torch.save({"state_dict": model.state_dict(), "d_in": clean.shape[1], "hidden": args.hidden,
                        "embed_dim": args.embed_dim, "dropout": args.dropout, "epoch": epoch, "val_top1_tm": v_tm,
                        "features": args.features, "pairs": args.pairs, "args": vars(args)}, out / "best_fold.pt")
            best_emb = emb.cpu().numpy().astype(np.float16)
        else:
            bad += 1
            if bad >= args.patience:
                break
    np.savez(out / "embeddings.npz", names=np.array(names), split=split, embedding=best_emb)
    json.dump({"baseline_val_top1_tm": b_tm, "baseline_val_top1_hit": b_hit, "best_val_top1_tm": best,
               "history": history}, open(out / "train_summary.json", "w"), indent=1)
    print(f"Best validation top-1 candidate TM {best:.4f}; wrote {out / 'embeddings.npz'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pairs")
    s.add_argument("--embeddings", required=True, help="npz with names, split and the vectors to mine neighbours in.")
    s.add_argument("--key", default="embedding")
    s.add_argument("--labels", required=True, help="structure_labels.tsv (with its .chains.npz).")
    s.add_argument("--manifest", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--knn", type=int, default=8)
    s.add_argument("--shared", type=int, default=4)
    s.add_argument("--same-component", type=int, default=1)
    s.add_argument("--random", type=int, default=2)
    s.add_argument("--val-queries", type=int, default=2000)
    s.add_argument("--val-knn", type=int, default=16)
    s.add_argument("--val-shared", type=int, default=8)
    s.add_argument("--val-random", type=int, default=4)
    s.add_argument("--workers", type=int, default=40)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--max-anchors", type=int, help="Use only this many training anchors (quick tests).")
    s.set_defaults(func=cmd_pairs)
    c = sub.add_parser("cache")
    c.add_argument("--checkpoint", required=True, help="train_structure.py checkpoint.")
    c.add_argument("--split", nargs="+", required=True)
    c.add_argument("--map-dir")
    c.add_argument("--profiles", help="shell_profiles.npz, for a model with a profile branch.")
    c.add_argument("--views", type=int, default=3, help="1 clean view + (views - 1) augmented training views.")
    c.add_argument("--out", required=True)
    c.add_argument("--batch-size", type=int, default=32)
    c.add_argument("--workers", type=int, default=16)
    c.set_defaults(func=cmd_cache)
    t = sub.add_parser("train")
    t.add_argument("--features", required=True)
    t.add_argument("--pairs", required=True)
    t.add_argument("--manifest", required=True)
    t.add_argument("--out-dir", required=True)
    t.add_argument("--target", choices=("mean", "anchor"), default="mean",
                   help="Train on the mean of the two TM normalisations, or the anchor-normalised one.")
    t.add_argument("--epochs", type=int, default=200)
    t.add_argument("--patience", type=int, default=15)
    t.add_argument("--batch-size", type=int, default=512)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--weight-decay", type=float, default=1e-2)
    t.add_argument("--hidden", type=int, default=1024)
    t.add_argument("--embed-dim", type=int, default=256)
    t.add_argument("--dropout", type=float, default=0.2)
    t.add_argument("--temperature", type=float, default=0.05)
    t.add_argument("--target-temperature", type=float, default=0.05)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(func=cmd_train)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
