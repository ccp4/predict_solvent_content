#!/usr/bin/env python3
"""
Copy-number prediction (molecules per asymmetric unit) from a trained U-Net plus a known protomer MW.

Solvent content alone cannot resolve high copy numbers: above N = 8 neighbouring N differ by under 4 solvent
points, less than the ~5-point error of the best Patterson model. This module scores every candidate N with a small
network that sees:

  - the frozen U-Net's penultimate features and its MW-free solvent prediction, for the crystal;
  - the solvent content s(N) that each candidate implies from the protomer MW and ASU volume;
  - optional self-rotation-function (SRF) and tNCS features, which carry symmetry evidence about N (a 3-fold
    peak allows only multiples of 3) that solvent content does not.

It outputs a probability for every candidate N, not just one answer.

Subcommands:
  extract   Run a U-Net checkpoint over split files and save penultimate features and predictions (.npz).
  train     Train the candidate-scoring head (optionally an ensemble of seeds) on extracted features.
  evaluate  Score a split, write per-crystal probabilities, and compare with Matthews and nearest-N snapping.

Typical use (paths as on the training server). SRF/tNCS features for training and validation come from srf.py:
  python srf.py --split ~/training_data.txt ~/validation_data.txt --map-dir ~/maps_out \
      --cells dataset_build/manifest.tsv --map-metadata ~/map_metadata.tsv --out copy_number/srf_features.tsv
  python copy_number.py extract --checkpoint training_runs/unet_xlarge/models/best_unet.pt \
      --split ~/training_data.txt --map-dir ~/maps_out --metadata-tsv ~/map_metadata.tsv \
      --views 2 --out copy_number/train_features.npz
  python copy_number.py train --train-features copy_number/train_features.npz \
      --manifest dataset_build/manifest.tsv --crystals results.tsv --srf-tsv copy_number/srf_features.tsv \
      --out copy_number/head.pt
  python copy_number.py evaluate --features copy_number/val_features.npz --head copy_number/head.pt \
      --crystals results.tsv --srf-tsv copy_number/srf_features.tsv --out-tsv copy_number/val_predictions.tsv

Early stopping uses either the validation split (`--val-features`, fitting on the whole training split) or a holdout
of whole training components (`--manifest`, keeping validation for evaluation only). The test split is not used by
any step; keep it untouched until the models are final.

At prediction time, `predict_solvent_content.py --protomer-mw ... --copy-number-head head.pt` runs the U-Net,
computes SRF features from the same Patterson grid, and prints P(N) via `CopyNumberPredictor`.

The crystal table (`--crystals`, the `results.tsv` written by the dataset scripts) supplies `protomer_mw`,
`asu_volume`, `resolution`, `point_group_order`, and, for training and evaluation, `real_nmol` and `asu_mw`.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from getsolv import AVOGADRO_SCALE, PROTEIN_DENSITY_G_CM3
from srf import SRF_ORDERS, SRF_RADII

MAX_N = 64                 # largest copy number considered
MIN_CANDIDATE_SOLVENT = 0  # candidates implying less solvent than this (%) are excluded
SOLVENT_SCALE = 5.0        # typical MW-free prediction error (%), used to scale solvent residuals
NEAR_INTEGER_TOL = 0.1     # |asu_mw / protomer_mw - N| above this: uneven heteromer, N ill-defined
N_BINS: Tuple[Tuple[int, int, str], ...] = (
    (1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 4, "4"), (5, 6, "5-6"), (7, 8, "7-8"), (9, 12, "9-12"),
    (13, MAX_N, ">12"),
)


# --------------------------------------------------------------------------------------------------------------
# Feature extraction from a trained U-Net
# --------------------------------------------------------------------------------------------------------------

def _load_unet(checkpoint: str, device: torch.device) -> nn.Module:
    from usolv import build_unet

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ckpt.get("model_type", "unet") != "unet":
        raise SystemExit(f"{checkpoint} is a '{ckpt.get('model_type')}' checkpoint; expected a U-Net.")
    model = build_unet(ckpt.get("model_config"))
    model.load_state_dict({k.removeprefix("module."): v for k, v in ckpt["state_dict"].items()})
    return model.to(device).eval()


def attach_feature_hook(model: nn.Module) -> Dict[str, torch.Tensor]:
    """
    Capture the U-Net's penultimate fusion-head activations (Linear -> LayerNorm -> SiLU, before dropout and the
    output layer) on every forward pass; they appear as `returned_dict["h"]`, shape [batch, head_dim].
    """
    hidden: Dict[str, torch.Tensor] = {}
    model.fusion_head.head[2].register_forward_hook(lambda _m, _i, out: hidden.__setitem__("h", out))
    return hidden


class _ExtractDataset(torch.utils.data.Dataset):
    def __init__(self, names: List[str], paths: List[str], meta: np.ndarray, views: int, seed: int) -> None:
        self.names, self.paths, self.meta, self.views, self.seed = names, paths, meta, views, seed

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int):
        from get_data import augment_patterson_3d

        arr = np.load(self.paths[i]).astype(np.float32, copy=False)
        rng = np.random.default_rng(self.seed + i)
        vols = [arr] + [augment_patterson_3d(arr, rng) for _ in range(self.views)]
        return torch.from_numpy(np.stack(vols)[:, None]), torch.from_numpy(self.meta[i])


def _read_split(split: str, map_dir: Optional[str]) -> Tuple[List[str], List[str]]:
    names, paths = [], []
    for line in open(split, encoding="utf-8"):
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        names.append(parts[0])
        paths.append(str(Path(map_dir) / f"{parts[0]}.npy") if map_dir else parts[2])
    return names, paths


def cmd_extract(args: argparse.Namespace) -> None:
    from dl_common import NUM_DL_METADATA, load_dl_metadata_tsv

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_unet(args.checkpoint, device)
    hidden = attach_feature_hook(model)

    names, paths = [], []
    for split in args.split:
        n, p = _read_split(split, args.map_dir)
        names += n
        paths += p
    meta_map = load_dl_metadata_tsv(Path(args.metadata_tsv)) if args.metadata_tsv else {}
    nan_vec = np.full(NUM_DL_METADATA, np.nan, dtype=np.float32)
    meta = np.stack([meta_map.get(n.lower(), nan_vec) for n in names]).astype(np.float32)

    ds = _ExtractDataset(names, paths, meta, args.views, args.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
    n_views = args.views + 1
    feats, preds = [], []
    with torch.no_grad():
        for k, (vol, m) in enumerate(dl):
            b = vol.shape[0]
            vol = vol.view(b * n_views, 1, *vol.shape[-3:]).to(device, non_blocking=True)
            m = m.to(device).repeat_interleave(n_views, dim=0)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(vol, m)
            preds.append((out.float().view(b, n_views) * 100.0).cpu().numpy())
            feats.append(hidden["h"].float().view(b, n_views, -1).cpu().numpy().astype(np.float16))
            if k % 50 == 0:
                print(f"{min((k + 1) * args.batch_size, len(names))}/{len(names)}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, names=np.array(names), features=np.concatenate(feats), pred=np.concatenate(preds),
             checkpoint=np.array(str(args.checkpoint)))
    print(f"Saved {len(names)} crystals x {n_views} views to {args.out}")


# --------------------------------------------------------------------------------------------------------------
# Crystal table, candidate sets and features
# --------------------------------------------------------------------------------------------------------------

def _read_crystals(path: str) -> Dict[str, Dict[str, str]]:
    return {r["pdb_code"].lower(): r for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t")}


def srf_head_columns() -> List[str]:
    """The SRF/tNCS columns (written by srf.py) that the head uses, in order."""
    cols = [f"srf_b{int(r)}_c{n}_z" for r in SRF_RADII for n in SRF_ORDERS]
    cols += [f"srf_b{int(r)}_{s}" for r in SRF_RADII for s in ("top_z", "npk_z5")]
    return cols + ["tncs_peak_frac", "tncs_peak_dist"]


def _read_srf(path: Optional[str]) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """SRF/tNCS table from the SRF script: per-order peak z-scores at each integration radius, plus tNCS."""
    if not path:
        return {}, []
    cols = srf_head_columns()
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"):
        v = np.array([float(r.get(c) or "nan") for c in cols], dtype=np.float32)
        out[r["name"].lower()] = v
    return out, cols


def _f(row: Dict[str, str], key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, ValueError, TypeError):
        return float("nan")


class CrystalBatch:
    """Everything the head needs for a list of crystals, as numpy arrays aligned with `names`."""

    def __init__(self, names: Sequence[str], features: np.ndarray, pred: np.ndarray,
                 crystals: Dict[str, Dict[str, str]], srf: Dict[str, np.ndarray], n_srf: int) -> None:
        self.names = list(names)
        self.features = features          # [n, views, D] float16
        self.pred = pred.astype(np.float32)  # [n, views] MW-free solvent prediction (%)
        rows = [crystals.get(n.lower(), {}) for n in self.names]
        mw = np.array([_f(r, "protomer_mw") for r in rows], dtype=np.float64)
        vol = np.array([_f(r, "asu_volume") for r in rows], dtype=np.float64)
        # Protein fraction of the ASU contributed by one protomer: s(N) = 100 * (1 - N * frac_per_copy).
        self.frac_per_copy = (mw / (AVOGADRO_SCALE * PROTEIN_DENSITY_G_CM3 * vol)).astype(np.float32)
        self.log_mw = np.log10(mw).astype(np.float32)
        self.log_vol = np.log10(vol).astype(np.float32)
        self.d_min = np.array([_f(r, "resolution") for r in rows], dtype=np.float32)
        self.pg = np.log2(np.array([_f(r, "point_group_order") for r in rows], dtype=np.float32))
        self.true_n = np.array([int(_f(r, "real_nmol")) if math.isfinite(_f(r, "real_nmol")) else 0
                                for r in rows], dtype=np.int64)
        self.label_solv = np.array([_f(r, "real_solv") for r in rows], dtype=np.float32)
        ratio = np.array([_f(r, "asu_mw") for r in rows]) / mw
        self.near_integer = np.abs(ratio - np.round(ratio)) <= NEAR_INTEGER_TOL
        self.matthews_n = np.array([int(_f(r, "matt_nmol")) if math.isfinite(_f(r, "matt_nmol")) else 0
                                    for r in rows], dtype=np.int64)
        nan_srf = np.full(n_srf, np.nan, dtype=np.float32)
        self.srf = np.stack([srf.get(n.lower(), nan_srf) for n in self.names]) if n_srf else np.zeros((len(rows), 0),
                                                                                                    np.float32)
        self.has_srf = np.array([n.lower() in srf for n in self.names]) if n_srf else np.zeros(len(rows), bool)
        self.valid = np.isfinite(self.frac_per_copy) & (self.frac_per_copy > 0) & np.isfinite(self.d_min)

    def subset(self, mask: np.ndarray) -> "CrystalBatch":
        out = object.__new__(CrystalBatch)
        for k, v in self.__dict__.items():
            out.__dict__[k] = [x for x, m in zip(v, mask) if m] if isinstance(v, list) else v[mask]
        return out

    def __len__(self) -> int:
        return len(self.names)


def _divisibility_table() -> torch.Tensor:
    n = torch.arange(1, MAX_N + 1)
    return torch.stack([(n % k == 0).float() for k in SRF_ORDERS], dim=1)  # [MAX_N, len(SRF_ORDERS)]


class CopyNumberHead(nn.Module):
    """
    Scores every candidate N for a crystal; softmax over the valid candidates gives P(N).

    Crystal context: U-Net features, MW-free prediction, log MW, log ASU volume, resolution, point-group order and
    (optionally) SRF/tNCS features, projected to `hidden` dims. Candidate features: implied solvent s(N), its
    residual from the MW-free prediction, log N, divisibility of N by 2..12, and the SRF evidence for and against
    N (the strongest n-fold peak whose order does and does not divide N).
    """

    def __init__(self, feat_dim: int, n_srf: int, hidden: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.feat_dim, self.n_srf, self.hidden = feat_dim, n_srf, hidden
        self.register_buffer("feat_mean", torch.zeros(feat_dim))
        self.register_buffer("feat_std", torch.ones(feat_dim))
        self.register_buffer("srf_mean", torch.zeros(n_srf))
        self.register_buffer("srf_std", torch.ones(n_srf))
        self.register_buffer("div", _divisibility_table())
        ctx_in = feat_dim + 5 + 2 * n_srf
        self.context = nn.Sequential(
            nn.Linear(ctx_in, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        cand_in = 7 + len(SRF_ORDERS) + (2 * len(SRF_RADII) if n_srf else 0)
        self.scorer = nn.Sequential(
            nn.Linear(hidden + cand_in, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def candidate_solvent(self, frac_per_copy: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n = torch.arange(1, MAX_N + 1, device=frac_per_copy.device, dtype=torch.float32)
        s = 100.0 * (1.0 - n[None, :] * frac_per_copy[:, None])  # [B, MAX_N]
        # N = 1 always stays a candidate, so an overstated MW cannot leave a crystal with none.
        return s, (s >= MIN_CANDIDATE_SOLVENT) | (n[None, :] == 1)

    def encode_context(self, feats: torch.Tensor, pred: torch.Tensor, scalars: torch.Tensor,
                       srf: torch.Tensor) -> torch.Tensor:
        """The crystal-level context vector [B, hidden] that every candidate's score is conditioned on."""
        f = (feats.float() - self.feat_mean) / self.feat_std
        sc = torch.cat([pred[:, None] / 100.0, scalars], dim=1)
        if self.n_srf:
            present = torch.isfinite(srf)
            z = torch.where(present, (srf - self.srf_mean) / self.srf_std, torch.zeros_like(srf)).clamp(-8, 8)
            return self.context(torch.cat([f, sc, z, present.float()], dim=1))
        return self.context(torch.cat([f, sc], dim=1))

    def forward(self, feats: torch.Tensor, pred: torch.Tensor, frac_per_copy: torch.Tensor,
                scalars: torch.Tensor, srf: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (logits [B, MAX_N] with invalid candidates at -inf, implied solvent s(N), valid mask)."""
        b = feats.shape[0]
        ctx = self.encode_context(feats, pred, scalars, srf)

        s, valid = self.candidate_solvent(frac_per_copy)
        n = torch.arange(1, MAX_N + 1, device=feats.device, dtype=torch.float32)
        d = (s - pred[:, None]) / SOLVENT_SCALE
        cand = [s / 100.0, d, d.abs(), d.clamp(-6, 6) ** 2 / 6.0, torch.log(n).expand(b, -1) / 4.0,
                (1.0 / n).expand(b, -1), (s - 50.0).clamp(min=0) / 25.0]
        cand = torch.stack(cand, dim=-1)                                     # [B, N, 7]
        cand = torch.cat([cand, self.div[None].expand(b, -1, -1)], dim=-1)  # + divisibility
        if self.n_srf:
            # Per radius: strongest order-n peak z with n | N ("support") and with n not dividing N ("against").
            n_ord = len(SRF_ORDERS)
            zc = torch.nan_to_num(srf[:, : len(SRF_RADII) * n_ord], nan=0.0).view(b, len(SRF_RADII), n_ord)
            zc = zc.clamp(0, 30) / 10.0
            divides = self.div[None, None].bool()                                     # [1, 1, N, n_ord]
            zz = zc[:, :, None, :].expand(-1, -1, MAX_N, -1)                        # [B, R, N, n_ord]
            support = torch.where(divides, zz, torch.zeros_like(zz)).amax(-1)       # [B, R, N]
            against = torch.where(~divides, zz, torch.zeros_like(zz)).amax(-1)
            cand = torch.cat([cand, support.permute(0, 2, 1), against.permute(0, 2, 1)], dim=-1)
        x = torch.cat([ctx[:, None, :].expand(-1, MAX_N, -1), cand], dim=-1)
        logits = self.scorer(x).squeeze(-1)
        return logits.masked_fill(~valid, float("-inf")), s, valid


def _scalar_features(log10_mw, log10_asu_volume, d_min, log2_pg_order) -> np.ndarray:
    """Crystal-level scalars fed to the head (besides the U-Net prediction), roughly centred and scaled."""
    return np.stack([np.asarray(log10_mw) - 4.5, np.asarray(log10_asu_volume) - 4.8, np.asarray(d_min) / 3.0 - 0.7,
                     np.asarray(log2_pg_order) / 2.0 - 1.0], axis=-1)


def _tensors(batch: CrystalBatch, idx: np.ndarray, view: Optional[np.ndarray], device: torch.device,
             mw_scale: Optional[np.ndarray] = None):
    v = view if view is not None else np.zeros(len(idx), dtype=np.int64)
    feats = torch.from_numpy(batch.features[idx, v].astype(np.float32)).to(device)
    pred = torch.from_numpy(batch.pred[idx, v]).to(device)
    fpc = batch.frac_per_copy[idx] * (mw_scale if mw_scale is not None else 1.0)
    log_mw = batch.log_mw[idx] + (np.log10(mw_scale) if mw_scale is not None else 0.0)
    scalars = _scalar_features(log_mw, batch.log_vol[idx], batch.d_min[idx], batch.pg[idx])
    return (feats, pred, torch.from_numpy(fpc.astype(np.float32)).to(device),
            torch.from_numpy(scalars.astype(np.float32)).to(device), torch.from_numpy(batch.srf[idx]).to(device))


def _bin_label(n: int) -> str:
    for lo, hi, lab in N_BINS:
        if lo <= n <= hi:
            return lab
    return ">12"


def _class_weights(true_n: np.ndarray, power: float) -> np.ndarray:
    labels = np.array([_bin_label(int(n)) for n in true_n])
    uniq, counts = np.unique(labels, return_counts=True)
    w_bin = {u: c ** (-power) for u, c in zip(uniq, counts)}
    w = np.array([w_bin[l] for l in labels])
    return (w / w.mean()).astype(np.float32)


# --------------------------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------------------------

def _load_batch(features_path: str, crystals, srf, n_srf) -> CrystalBatch:
    z = np.load(features_path)
    return CrystalBatch(z["names"].tolist(), z["features"], z["pred"], crystals, srf, n_srf)


def _train_one(train: CrystalBatch, holdout: CrystalBatch, n_srf: int, args: argparse.Namespace, seed: int,
               device: torch.device) -> Tuple[Dict[str, torch.Tensor], float, int]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = CopyNumberHead(train.features.shape[2], n_srf, hidden=args.hidden, dropout=args.dropout).to(device)
    f_all = train.features[:, 0].astype(np.float32)
    head.feat_mean.copy_(torch.from_numpy(f_all.mean(0)))
    head.feat_std.copy_(torch.from_numpy(f_all.std(0) + 1e-3))
    if n_srf:
        s = train.srf
        head.srf_mean.copy_(torch.from_numpy(np.nanmean(s, 0).astype(np.float32)))
        head.srf_std.copy_(torch.from_numpy((np.nanstd(s, 0) + 1e-3).astype(np.float32)))
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.1)
    weights = torch.from_numpy(_class_weights(train.true_n, args.class_weight_power)).to(device)
    target = torch.from_numpy(train.true_n - 1).to(device)
    n_views = train.features.shape[1]
    best = (float("inf"), None, -1)
    for epoch in range(args.epochs):
        head.train()
        perm = rng.permutation(len(train))
        for start in range(0, len(perm), args.batch_size):
            idx = perm[start: start + args.batch_size]
            view = rng.integers(0, n_views, size=len(idx))
            mw_scale = None
            if args.mw_noise > 0:
                noisy = rng.random(len(idx)) < args.mw_noise_frac
                mw_scale = np.where(noisy, np.exp(rng.normal(0.0, args.mw_noise, len(idx))), 1.0)
            logits, _, valid = head(*_tensors(train, idx, view, device, mw_scale))
            t = target[idx]
            # Keep the true N scorable even when MW noise pushes it below the candidate cut-off.
            logits = logits.masked_fill(F.one_hot(t, MAX_N).bool() & ~valid, 0.0)
            loss = (F.cross_entropy(logits, t, reduction="none") * weights[idx]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        m = evaluate_head([head], holdout, device)
        print(f"  seed {seed} epoch {epoch:02d} loss {loss.item():.3f} | stop-set acc {m['accuracy']:.4f} "
              f"nll {m['nll']:.4f}", flush=True)
        if m["nll"] < best[0]:
            best = (m["nll"], {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}, epoch)
    return best[1], best[0], best[2]


def cmd_train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    crystals = _read_crystals(args.crystals)
    srf, srf_cols = _read_srf(args.srf_tsv)
    n_srf = len(srf_cols)
    train = _load_batch(args.train_features, crystals, srf, n_srf)
    keep = train.valid & (train.true_n >= 1) & (train.true_n <= MAX_N)
    if not args.include_uneven:
        keep &= train.near_integer
    train = train.subset(keep)
    if args.val_features:
        # Early stopping on the validation split; the whole training split is used for fitting.
        val = _load_batch(args.val_features, crystals, srf, n_srf)
        holdout = val.subset(val.valid & (val.true_n >= 1) & (val.true_n <= MAX_N) & val.near_integer)
        stop_note = f"early stopping on {len(holdout)} validation crystals"
    else:
        # Early-stopping holdout: whole components, so near-duplicate crystal forms never straddle the split.
        comp = {r["pdb_code"].lower(): r["component"]
                for r in csv.DictReader(open(args.manifest, encoding="utf-8"), delimiter="\t")}
        groups = np.array([comp.get(n.lower(), n.lower()) for n in train.names])
        uniq = np.unique(groups)
        n_held = int(round(args.holdout_frac * len(uniq)))
        held = set(np.random.default_rng(args.holdout_seed).permutation(uniq)[:n_held])
        in_holdout = np.array([g in held for g in groups])
        holdout = train.subset(in_holdout & train.near_integer)
        train = train.subset(~in_holdout)
        stop_note = f"early-stopping holdout {len(holdout)} crystals from {len(held)} training components"
    print(f"Training on {len(train)} crystals ({train.features.shape[1]} views); {stop_note}; "
          f"SRF features: {n_srf} ({train.has_srf.mean():.1%} of training crystals)")
    states, summary = [], []
    for k in range(args.seeds):
        state, nll, epoch = _train_one(train, holdout, n_srf, args, args.seed + k, device)
        states.append(state)
        summary.append({"seed": args.seed + k, "best_epoch": epoch, "stop_nll": nll})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"states": states, "feat_dim": train.features.shape[2], "n_srf": n_srf, "srf_columns": srf_cols,
                "hidden": args.hidden, "dropout": args.dropout, "max_n": MAX_N,
                "args": {k: v for k, v in vars(args).items() if k != "func"},
                "summary": summary}, args.out)
    heads = _heads_from_checkpoint(torch.load(args.out, map_location="cpu", weights_only=True), device)
    m = evaluate_head(heads, holdout, device)
    print(f"Saved {len(states)}-seed head to {args.out}; ensemble stop-set acc {m['accuracy']:.4f} "
          f"nll {m['nll']:.4f}")


def _heads_from_checkpoint(ckpt: dict, device: torch.device) -> List[CopyNumberHead]:
    heads = []
    for state in ckpt["states"]:
        h = CopyNumberHead(ckpt["feat_dim"], ckpt["n_srf"], hidden=ckpt["hidden"], dropout=ckpt["dropout"])
        h.load_state_dict(state)
        heads.append(h.to(device).eval())
    return heads


class CopyNumberPredictor:
    """P(N) for a single crystal, from a trained head checkpoint; used by predict_solvent_content.py."""

    def __init__(self, head_path: str, device: torch.device) -> None:
        ckpt = torch.load(head_path, map_location="cpu", weights_only=True)
        self.device = device
        self.heads = _heads_from_checkpoint(ckpt, device)
        self.srf_columns: List[str] = list(ckpt["srf_columns"])
        self.feat_dim = int(ckpt["feat_dim"])

    @property
    def needs_srf(self) -> bool:
        return bool(self.srf_columns)

    def _inputs(self, features, unet_solvent_pct: float, protomer_mw: float, asu_volume: float, d_min: float,
                point_group_order: float, srf_features: Optional[Dict[str, float]]):
        f = torch.as_tensor(np.asarray(features, dtype=np.float32).reshape(1, -1), device=self.device)
        if f.shape[1] != self.feat_dim:
            raise ValueError(f"U-Net features have {f.shape[1]} dims; the head expects {self.feat_dim}. "
                             "Use the U-Net checkpoint the head was trained on.")
        fpc = protomer_mw / (AVOGADRO_SCALE * PROTEIN_DENSITY_G_CM3 * asu_volume)
        scalars = _scalar_features(math.log10(protomer_mw), math.log10(asu_volume), d_min,
                                   math.log2(point_group_order))[None]
        if self.needs_srf:
            if srf_features is None:
                raise ValueError("This copy-number head needs SRF features (unit cell and space group required).")
            srf = np.array([[srf_features.get(c, float("nan")) for c in self.srf_columns]], dtype=np.float32)
        else:
            srf = np.zeros((1, 0), dtype=np.float32)
        args = (f, torch.tensor([unet_solvent_pct], dtype=torch.float32, device=self.device),
                torch.tensor([fpc], dtype=torch.float32, device=self.device),
                torch.from_numpy(scalars.astype(np.float32)).to(self.device), torch.from_numpy(srf).to(self.device))
        return args

    @torch.no_grad()
    def context(self, features, unet_solvent_pct: float, protomer_mw: float, asu_volume: float, d_min: float,
                point_group_order: float, srf_features: Optional[Dict[str, float]] = None) -> np.ndarray:
        """The head's crystal-level context vector, per-seed vectors concatenated (used by embedding_explorer)."""
        f, pred, _fpc, scalars, srf = self._inputs(features, unet_solvent_pct, protomer_mw, asu_volume, d_min,
                                                   point_group_order, srf_features)
        return torch.cat([h.encode_context(f, pred, scalars, srf) for h in self.heads], dim=1)[0].cpu().numpy()

    @torch.no_grad()
    def predict(self, features, unet_solvent_pct: float, protomer_mw: float, asu_volume: float, d_min: float,
                point_group_order: float, srf_features: Optional[Dict[str, float]] = None) -> Dict[str, object]:
        """
        `features`: the U-Net's penultimate activations for this crystal (see `attach_feature_hook`).
        Returns {"candidates": [(N, P(N), implied solvent %), ...] sorted by P(N), "consistency_z": float}.
        """
        args = self._inputs(features, unet_solvent_pct, protomer_mw, asu_volume, d_min, point_group_order,
                            srf_features)
        p = None
        for h in self.heads:
            logits, s, valid = h(*args)
            q = torch.softmax(logits, dim=1)
            p = q if p is None else p + q
        p = (p / len(self.heads))[0].cpu().numpy()
        s = s[0].cpu().numpy()
        valid = valid[0].cpu().numpy()
        order = np.argsort(-p)
        cands = [(int(i + 1), float(p[i]), float(s[i])) for i in order if valid[i]]
        cz = float(np.min(np.abs(s[valid] - unet_solvent_pct)) / SOLVENT_SCALE)
        return {"candidates": cands, "consistency_z": cz}


# --------------------------------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def predict_probs(heads: Sequence[CopyNumberHead], batch: CrystalBatch, device: torch.device,
                  mw_scale: float = 1.0, chunk: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """Ensemble-mean P(N) [n, MAX_N] (clean view only) and implied solvent s(N) [n, MAX_N]."""
    probs, solv = [], []
    for h in heads:
        h.eval()
    for start in range(0, len(batch), chunk):
        idx = np.arange(start, min(start + chunk, len(batch)))
        scale = np.full(len(idx), mw_scale) if mw_scale != 1.0 else None
        p = None
        for h in heads:
            logits, s, _ = h(*_tensors(batch, idx, None, device, scale))
            q = torch.softmax(logits, dim=1)
            p = q if p is None else p + q
        probs.append((p / len(heads)).cpu().numpy())
        solv.append(s.cpu().numpy())
    return np.concatenate(probs), np.concatenate(solv)


def _ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def _metrics(probs: np.ndarray, solv: np.ndarray, batch: CrystalBatch) -> Dict[str, object]:
    t = batch.true_n - 1
    rows = np.arange(len(t))
    order = np.argsort(-probs, axis=1)
    top1 = order[:, 0]
    correct = top1 == t
    conf = probs[rows, top1]
    out: Dict[str, object] = {
        "n": int(len(t)),
        "accuracy": float(correct.mean()),
        "top2_accuracy": float(((order[:, 0] == t) | (order[:, 1] == t)).mean()),
        "nll": float(-np.log(np.clip(probs[rows, t], 1e-6, None)).mean()),
        "ece": _ece(conf, correct),
        "solvent_rmse_argmax": float(np.sqrt(np.nanmean((solv[rows, top1] - batch.label_solv) ** 2))),
        "solvent_rmse_expected": float(np.sqrt(np.nanmean(((probs * np.where(np.isfinite(solv), solv, 0)).sum(1)
                                                            - batch.label_solv) ** 2))),
    }
    for thr in (0.5, 0.8, 0.9):
        m = conf >= thr
        out[f"coverage_p{int(thr * 100)}"] = float(m.mean())
        out[f"accuracy_p{int(thr * 100)}"] = float(correct[m].mean()) if m.any() else float("nan")
    # Smallest set of N reaching 90% cumulative probability: how often it contains the truth, and its size.
    cum = np.cumsum(np.take_along_axis(probs, order, axis=1), axis=1)
    k90 = (cum < 0.9).sum(1) + 1
    in_set = np.array([t[i] in order[i, : k90[i]] for i in rows])
    out["set90_coverage"] = float(in_set.mean())
    out["set90_mean_size"] = float(k90.mean())
    by_bin = {}
    for lo, hi, lab in N_BINS:
        m = (batch.true_n >= lo) & (batch.true_n <= hi)
        if m.any():
            by_bin[lab] = {"n": int(m.sum()), "accuracy": float(correct[m].mean()),
                           "top2_accuracy": float(((order[m, 0] == t[m]) | (order[m, 1] == t[m])).mean())}
    out["by_true_n"] = by_bin
    return out


def evaluate_head(heads: Sequence[CopyNumberHead], batch: CrystalBatch, device: torch.device,
                  mw_scale: float = 1.0) -> Dict[str, object]:
    probs, solv = predict_probs(heads, batch, device, mw_scale)
    return _metrics(probs, solv, batch)


def baseline_probs(batch: CrystalBatch, sigma: float, mw_scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray,
                                                                                        np.ndarray]:
    """Gaussian likelihood of the MW-free prediction under each candidate (flat prior), and nearest-N one-hot."""
    n = np.arange(1, MAX_N + 1)
    s = 100.0 * (1.0 - n[None, :] * (batch.frac_per_copy * mw_scale)[:, None])
    valid = (s >= MIN_CANDIDATE_SOLVENT) | (n[None, :] == 1)
    d = s - batch.pred[:, 0:1]
    ll = np.where(valid, -0.5 * (d / sigma) ** 2, -np.inf)
    ll -= ll.max(1, keepdims=True)
    gauss = np.exp(ll)
    gauss /= gauss.sum(1, keepdims=True)
    nearest = np.zeros_like(gauss)
    nearest[np.arange(len(s)), np.argmax(np.where(valid, -np.abs(d), -np.inf), axis=1)] = 1.0
    return gauss, nearest, s


def cmd_evaluate(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.head, map_location="cpu", weights_only=True)
    heads = _heads_from_checkpoint(ckpt, device)
    crystals = _read_crystals(args.crystals)
    srf, srf_cols = _read_srf(args.srf_tsv if ckpt["n_srf"] else None)
    if ckpt["n_srf"] and srf_cols != ckpt["srf_columns"]:
        raise SystemExit("SRF columns differ from those the head was trained with.")
    batch = _load_batch(args.features, crystals, srf, ckpt["n_srf"])
    batch = batch.subset(batch.valid & (batch.true_n >= 1) & (batch.true_n <= MAX_N))
    if ckpt["n_srf"]:
        print(f"SRF features present for {batch.has_srf.mean():.1%} of crystals")

    report: Dict[str, object] = {"head": str(args.head), "features": str(args.features)}
    subsets = {"near_integer": batch.near_integer, "uneven_heteromer": ~batch.near_integer}
    for scale in args.mw_scale:
        probs, solv = predict_probs(heads, batch, device, scale)
        gauss, nearest, _ = baseline_probs(batch, args.sigma, scale)
        for sub_name, mask in subsets.items():
            if not mask.any():
                continue
            sb = batch.subset(mask)
            key = f"mw_x{scale:g}/{sub_name}"
            report[key] = {
                "copy_number_head": _metrics(probs[mask], solv[mask], sb),
                "unet_gaussian": _metrics(gauss[mask], solv[mask], sb),
                "unet_nearest": _metrics(nearest[mask], solv[mask], sb),
            }
            if scale == 1.0:
                mat = np.zeros_like(gauss[mask])
                mn = np.clip(sb.matthews_n, 1, MAX_N) - 1
                mat[np.arange(len(mn)), mn] = 1.0
                report[key]["matthews"] = _metrics(mat, solv[mask], sb)
        if scale == 1.0 and args.out_tsv:
            _write_predictions(args.out_tsv, batch, probs, solv)
    _print_report(report)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=1))


def _write_predictions(path: str, batch: CrystalBatch, probs: np.ndarray, solv: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    order = np.argsort(-probs, axis=1)
    with open(path, "w", encoding="utf-8") as f:
        f.write("name\ttrue_n\tpred_n\tp_pred\tsecond_n\tp_second\tunet_solvent\tsolvent_at_pred_n\t"
                "consistency_z\ttop_candidates\n")
        for i, name in enumerate(batch.names):
            a, b = order[i, 0], order[i, 1]
            valid = np.isfinite(solv[i]) & ((solv[i] >= MIN_CANDIDATE_SOLVENT) | (np.arange(MAX_N) == 0))
            # How far the MW-free prediction is from the nearest candidate, in units of typical error.
            # Large values suggest the supplied MW or composition is wrong.
            cz = np.min(np.abs(solv[i][valid] - batch.pred[i, 0])) / SOLVENT_SCALE if valid.any() else float("nan")
            tops = ",".join(f"{j + 1}:{probs[i, j]:.3f}" for j in order[i, :5] if probs[i, j] >= 0.01)
            f.write(f"{name}\t{batch.true_n[i]}\t{a + 1}\t{probs[i, a]:.4f}\t{b + 1}\t{probs[i, b]:.4f}\t"
                    f"{batch.pred[i, 0]:.2f}\t{solv[i, a]:.2f}\t{cz:.2f}\t{tops}\n")


def _print_report(report: Dict[str, object]) -> None:
    for key, methods in report.items():
        if not isinstance(methods, dict):
            continue
        print(f"\n== {key}")
        print(f"{'method':18s} {'n':>5s} {'acc':>6s} {'top2':>6s} {'nll':>6s} {'ece':>6s} {'set90':>6s} "
              f"{'size':>5s} {'rmse':>5s}  accuracy by true N")
        for name, m in methods.items():
            bins = " ".join(f"{lab}:{v['accuracy']:.2f}" for lab, v in m["by_true_n"].items())
            print(f"{name:18s} {m['n']:5d} {m['accuracy']:6.3f} {m['top2_accuracy']:6.3f} {m['nll']:6.3f} "
                  f"{m['ece']:6.3f} {m['set90_coverage']:6.3f} {m['set90_mean_size']:5.2f} "
                  f"{m['solvent_rmse_argmax']:5.2f}  {bins}")


# --------------------------------------------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="Save frozen U-Net features and predictions for split files.")
    e.add_argument("--checkpoint", required=True, help="U-Net checkpoint written by train.py (best_unet.pt).")
    e.add_argument("--split", required=True, nargs="+", help="Split file(s): 'name solvent path' per line.")
    e.add_argument("--map-dir", help="Read <map-dir>/<name>.npy instead of the path in the split file.")
    e.add_argument("--metadata-tsv", help="map_metadata.tsv with the 17 pre-phasing features.")
    e.add_argument("--views", type=int, default=0, help="Extra randomly augmented views per map (for training).")
    e.add_argument("--batch-size", type=int, default=8)
    e.add_argument("--workers", type=int, default=16)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", required=True)
    e.set_defaults(func=cmd_extract)

    t = sub.add_parser("train", help="Train the candidate-scoring head.")
    t.add_argument("--train-features", required=True)
    stop = t.add_mutually_exclusive_group(required=True)
    stop.add_argument("--val-features",
                      help="Extracted validation features: early-stop on validation NLL and fit on all training data.")
    stop.add_argument("--manifest",
                      help="dataset_build/manifest.tsv: early-stop on a holdout of whole training components "
                           "(its 'component' column), keeping validation for evaluation only.")
    t.add_argument("--holdout-frac", type=float, default=0.1,
                   help="Fraction of training components held out for early stopping (best holdout NLL).")
    t.add_argument("--holdout-seed", type=int, default=12345)
    t.add_argument("--crystals", required=True, help="results.tsv: protomer_mw, asu_volume, real_nmol, ...")
    t.add_argument("--srf-tsv", help="Optional SRF/tNCS feature table; omit to train without symmetry evidence.")
    t.add_argument("--out", required=True)
    t.add_argument("--seeds", type=int, default=5, help="Ensemble size.")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch-size", type=int, default=512)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--weight-decay", type=float, default=1e-2)
    t.add_argument("--hidden", type=int, default=128)
    t.add_argument("--dropout", type=float, default=0.1)
    t.add_argument("--class-weight-power", type=float, default=0.5,
                   help="Weight samples by (count of their N bin)^-power; 0 disables.")
    t.add_argument("--mw-noise", type=float, default=0.1,
                   help="Std of log-normal protomer-MW perturbation during training; 0 disables. Makes the head "
                        "more robust to a wrong MW at no cost when the MW is right.")
    t.add_argument("--mw-noise-frac", type=float, default=0.3, help="Fraction of samples given MW noise.")
    t.add_argument("--include-uneven", action="store_true",
                   help="Also train on uneven heteromers, where asu_mw / protomer_mw is not near an integer.")
    t.set_defaults(func=cmd_train)

    v = sub.add_parser("evaluate", help="Evaluate a trained head against baselines.")
    v.add_argument("--features", required=True)
    v.add_argument("--head", required=True)
    v.add_argument("--crystals", required=True)
    v.add_argument("--srf-tsv")
    v.add_argument("--mw-scale", type=float, nargs="+", default=[1.0],
                   help="Multiply the supplied protomer MW by these factors to test robustness to MW error.")
    v.add_argument("--sigma", type=float, default=5.2, help="Prediction error (%%) for the Gaussian baseline.")
    v.add_argument("--out-tsv", help="Per-crystal predictions (MW as supplied).")
    v.add_argument("--out-json", help="All metrics as JSON.")
    v.set_defaults(func=cmd_evaluate)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
