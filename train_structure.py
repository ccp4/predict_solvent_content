#!/usr/bin/env python3
"""
Train a metadata-free U-Net to predict secondary-structure and shape labels from the Patterson map, giving a new
embedding space whose neighbours should share fold rather than solvent content.

The trunk is the solvent U-Net's encoder (initialised from its checkpoint by default); the solvent fusion head is
replaced by
    LayerNorm(pooled volume features) -> 512 -> embedding (256-d) -> one output per label
and nothing about the cell, space group or resolution is given to the model. Targets (structure_labels.py),
standardised on the training split: helix and strand fractions, mean helix and strand segment lengths, and the
chain radius of gyration, asphericity, elongation, maximum dimension and protomer size (log where noted in
TARGETS). Loss: Huber on standardised targets, masked where a label is missing.

Training uses the training split only; validation chooses the best epoch (mean R^2 over targets). The test split
is refused.

  python train_structure.py train --train-split ~/training_data.txt --val-split ~/validation_data.txt \
      --map-dir ~/maps_out --labels dataset_build/structure_labels.tsv \
      --init training_runs/unet_xlarge/models/best_unet.pt --family-weights dataset_build/manifest.tsv \
      --out-dir training_runs/structure_unet
  python train_structure.py extract --checkpoint training_runs/structure_unet/best_structure.pt \
      --split ~/training_data.txt ~/validation_data.txt --map-dir ~/maps_out \
      --out training_runs/structure_unet/embeddings.npz

`extract` writes, per crystal, the 256-d embedding and the predicted labels (in label units), for
embedding_benchmark.py (--extra-space) and embedding_explorer.py.

--profiles shell_profiles.npz adds a second input: the shell-averaged intensity profile (shell_profiles.py), which
the E^2-normalised maps lack and which carries most of the secondary-structure signal. It is standardised on the
training split (missing bins -> 0 plus a missing-bin indicator), encoded by a small MLP and concatenated with the
pooled map features before the head. During training the whole profile is dropped for a fraction of samples
(--profile-dropout) so that the map branch keeps learning. A model trained with --profiles needs the same file
for extract.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# (label column in structure_labels.tsv, transform)
TARGETS: Tuple[Tuple[str, str], ...] = (
    ("frac_helix", ""), ("frac_strand", ""), ("mean_helix_len", ""), ("mean_strand_len", ""),
    ("chain_rg", "log"), ("chain_asphericity", ""), ("chain_elongation", "log"), ("chain_dmax", "log"),
    ("protomer_residues", "log"),
)


def _refuse_test(paths: Sequence[str]) -> None:
    for p in paths:
        if "test" in Path(p).name.lower():
            raise SystemExit(f"Refusing '{p}': the test split stays untouched until the models are final.")


def read_split(path: str, map_dir: Optional[str]) -> Tuple[List[str], List[str]]:
    names, paths = [], []
    for line in open(path, encoding="utf-8"):
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        names.append(parts[0])
        paths.append(str(Path(map_dir) / f"{parts[0]}.npy") if map_dir else parts[2])
    return names, paths


def read_targets(labels_tsv: str, names: Sequence[str]) -> np.ndarray:
    """[n, n_targets] raw (transformed) label values, NaN where missing."""
    rows = {r["pdb"]: r for r in csv.DictReader(open(labels_tsv, encoding="utf-8"), delimiter="\t")
            if not r.get("error")}
    out = np.full((len(names), len(TARGETS)), np.nan, dtype=np.float64)
    for i, n in enumerate(names):
        r = rows.get(n.lower())
        if r is None:
            continue
        for j, (col, tr) in enumerate(TARGETS):
            try:
                v = float(r[col])
            except (KeyError, ValueError):
                continue
            out[i, j] = math.log10(v) if tr == "log" and v > 0 else (np.nan if tr == "log" else v)
    return out


# --------------------------------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------------------------------

class StructureNet(nn.Module):
    """Solvent U-Net trunk (no metadata) + an embedding layer + one regression output per label."""

    def __init__(self, model_config: Optional[dict], n_targets: int, embed_dim: int = 256,
                 dropout: float = 0.1, profile_dim: int = 0, profile_embed: int = 256) -> None:
        super().__init__()
        from usolv import build_unet

        trunk = build_unet(model_config)
        vol_dim = trunk.fusion_head.vol_dim
        del trunk.fusion_head
        self.trunk = trunk
        self.model_config = model_config
        self.profile_dim = profile_dim
        if profile_dim:
            self.profile_enc = nn.Sequential(
                nn.Linear(profile_dim, profile_embed), nn.LayerNorm(profile_embed), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(profile_embed, profile_embed), nn.LayerNorm(profile_embed), nn.SiLU())
        self.vol_norm = nn.LayerNorm(vol_dim)
        in_dim = vol_dim + (profile_embed if profile_dim else 0)
        self.head = nn.Sequential(
            nn.Linear(in_dim, 512), nn.LayerNorm(512), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(512, embed_dim), nn.LayerNorm(embed_dim), nn.SiLU(),
        )
        self.out = nn.Linear(embed_dim, n_targets)

    def pooled(self, x: torch.Tensor) -> torch.Tensor:
        """Pooled volume features, exactly as ResidualUNetSE3D computes them before its fusion head."""
        t = self.trunk
        x = t.stem(x)
        radial = None
        for idx, stage in enumerate(t.encoders):
            x = stage(x)
            if idx == 0:
                radial = t.radial_pool(x)
        x = t.resnet_se_downsample2(t.resnet_se_downsample1(x))
        return torch.cat([t.contrast_pool(x), radial], dim=1)

    def forward(self, x: torch.Tensor, profile: Optional[torch.Tensor] = None,
                profile_keep: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.vol_norm(self.pooled(x).float())
        if self.profile_dim:
            ph = self.profile_enc(profile.float())
            if profile_keep is not None:  # profile dropout: the branch's output is zeroed for dropped samples
                ph = ph * profile_keep[:, None]
            h = torch.cat([h, ph], dim=1)
        emb = self.head(h)
        return self.out(emb), emb


def load_trunk_from_solvent(model: StructureNet, checkpoint: str) -> int:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in ckpt["state_dict"].items()}
    trunk_state = {k: v for k, v in state.items() if not k.startswith("fusion_head.")}
    missing, unexpected = model.trunk.load_state_dict(trunk_state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"Trunk weights do not match: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return len(trunk_state)


def load_profiles(path: str, names: Sequence[str], key: str) -> np.ndarray:
    """Raw profiles [n, bins] for the given crystals, NaN where a bin (or the crystal) is missing."""
    z = np.load(path)
    pos = {str(n).lower(): i for i, n in enumerate(z["names"])}
    prof = z[key].astype(np.float32)
    out = np.full((len(names), prof.shape[1]), np.nan, dtype=np.float32)
    have = [i for i, n in enumerate(names) if n.lower() in pos]
    out[have] = prof[[pos[names[i].lower()] for i in have]]
    print(f"Profiles '{key}' from {path}: {len(have)}/{len(names)} crystals", flush=True)
    return out


def prep_profiles(raw: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardised profile with missing bins set to 0, followed by the missing-bin indicators."""
    miss = ~np.isfinite(raw)
    z = np.where(miss, 0.0, (raw - mean) / std)
    return np.concatenate([z, miss], axis=1).astype(np.float32)


class StructureMaps(Dataset):
    def __init__(self, paths: Sequence[str], targets: np.ndarray, weights: np.ndarray, augment: bool,
                 profiles: Optional[np.ndarray] = None) -> None:
        self.paths, self.targets, self.weights, self.augment = list(paths), targets.astype(np.float32), \
            weights.astype(np.float32), augment
        self.profiles = profiles if profiles is not None else np.zeros((len(self.paths), 0), np.float32)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        from get_data import augment_patterson_3d

        arr = np.load(self.paths[i]).astype(np.float32, copy=False)
        if self.augment:
            arr = augment_patterson_3d(arr)
        return torch.from_numpy(np.ascontiguousarray(arr)[None]), torch.from_numpy(self.targets[i]), \
            torch.tensor(self.weights[i]), torch.from_numpy(self.profiles[i])


def masked_huber(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, delta: float) -> torch.Tensor:
    ok = torch.isfinite(target)
    err = nn.functional.huber_loss(pred.float(), torch.where(ok, target, torch.zeros_like(target)), delta=delta,
                                   reduction="none")
    err = err * ok * weight[:, None]
    return err.sum() / (ok * weight[:, None]).sum().clamp(min=1.0)


def r2_per_target(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    out = []
    for j in range(target.shape[1]):
        ok = np.isfinite(target[:, j])
        y, p = target[ok, j], pred[ok, j]
        out.append(1.0 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return np.array(out)


# --------------------------------------------------------------------------------------------------------------
# train
# --------------------------------------------------------------------------------------------------------------

def cmd_train(args: argparse.Namespace) -> None:
    from train import ModelEMA, _build_warmup_cosine_scheduler
    from usolv import UNET_PRESETS

    _refuse_test([args.train_split, args.val_split])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tr_names, tr_paths = read_split(args.train_split, args.map_dir)
    va_names, va_paths = read_split(args.val_split, args.map_dir)
    tr_y, va_y = read_targets(args.labels, tr_names), read_targets(args.labels, va_names)
    mean, std = np.nanmean(tr_y, axis=0), np.nanstd(tr_y, axis=0)
    tr_z, va_z = (tr_y - mean) / std, (va_y - mean) / std
    weights = np.ones(len(tr_names))
    if args.family_weights:
        from build_dataset import family_weights

        weights = np.asarray(family_weights(tr_names, Path(args.family_weights), args.family_weight_power))
        weights = weights / weights.mean()
    tr_prof = va_prof = None
    prof_meta: dict = {}
    if args.profiles:
        tr_raw = load_profiles(args.profiles, tr_names, args.profile_key)
        va_raw = load_profiles(args.profiles, va_names, args.profile_key)
        p_mean, p_std = np.nanmean(tr_raw, axis=0), np.nanstd(tr_raw, axis=0)
        p_mean[~np.isfinite(p_mean)] = 0.0
        p_std[~np.isfinite(p_std) | (p_std < 1e-6)] = 1.0
        tr_prof, va_prof = prep_profiles(tr_raw, p_mean, p_std), prep_profiles(va_raw, p_mean, p_std)
        prof_meta = {"profile_key": args.profile_key, "profile_mean": p_mean.tolist(), "profile_std": p_std.tolist(),
                     "profile_dim": int(tr_prof.shape[1])}
    print(f"Training {len(tr_names)} maps, validation {len(va_names)}; labels present: "
          + ", ".join(f"{c} {np.isfinite(tr_y[:, j]).mean():.1%}" for j, (c, _) in enumerate(TARGETS)), flush=True)

    config = dict(UNET_PRESETS[args.model_size])
    if args.init:
        init_cfg = torch.load(args.init, map_location="cpu", weights_only=True).get("model_config")
        if init_cfg is not None and dict(init_cfg) != config:
            raise SystemExit(f"--init is a U-Net with config {init_cfg}, not '{args.model_size}'.")
    model = StructureNet(config, len(TARGETS), embed_dim=args.embed_dim, dropout=args.dropout,
                         profile_dim=prof_meta.get("profile_dim", 0))
    if args.init:
        n = load_trunk_from_solvent(model, args.init)
        print(f"Trunk initialised from {args.init} ({n} tensors)", flush=True)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"StructureNet '{args.model_size}': {n_params:.1f}M parameters, no metadata input"
          + (f", intensity-profile branch ({prof_meta['profile_dim']} inputs, dropout {args.profile_dropout})"
             if prof_meta else ""), flush=True)

    tr_dl = DataLoader(StructureMaps(tr_paths, tr_z, weights, augment=True, profiles=tr_prof), batch_size=args.batch_size,
                       shuffle=True, num_workers=args.workers, pin_memory=True, persistent_workers=True,
                       drop_last=True)
    va_dl = DataLoader(StructureMaps(va_paths, va_z, np.ones(len(va_names)), augment=False, profiles=va_prof),
                       batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True,
                       persistent_workers=True)
    trunk_params = list(model.trunk.parameters())
    trunk_ids = {id(q) for q in trunk_params}
    head_params = [q for q in model.parameters() if id(q) not in trunk_ids]
    opt = torch.optim.AdamW([{"params": trunk_params, "lr": args.lr * args.trunk_lr_scale},
                             {"params": head_params, "lr": args.lr}], weight_decay=args.weight_decay)
    sched = _build_warmup_cosine_scheduler(opt, total_epochs=args.epochs, warmup_epochs=args.warmup_epochs)
    ema = ModelEMA(model, args.ema_decay) if args.ema_decay > 0 else None
    amp = device.type == "cuda"

    best = -float("inf")
    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        losses = []
        for vol, z, w, prof in tr_dl:
            vol, z, w = vol.to(device, non_blocking=True), z.to(device, non_blocking=True), w.to(device)
            prof = prof.to(device)
            keep = (torch.rand(len(vol), device=device) >= args.profile_dropout).float() if prof_meta else None
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                pred, _ = model(vol, prof, keep)
            loss = masked_huber(pred, z, w, args.huber_delta)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            if ema is not None:
                ema.update(model)
            losses.append(loss.item())
        sched.step()
        eval_model = ema.module if ema is not None else model
        eval_model.eval()
        preds = []
        with torch.no_grad():
            for vol, _z, _w, prof in va_dl:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    p, _ = eval_model(vol.to(device, non_blocking=True), prof.to(device))
                preds.append(p.float().cpu().numpy())
        va_pred = np.concatenate(preds) * std + mean
        r2 = r2_per_target(va_pred, va_y)
        score = float(np.mean(r2))
        improved = score > best
        if improved:
            best = score
            torch.save({"state_dict": eval_model.state_dict(), "model_config": config, "targets": list(TARGETS),
                        "target_mean": mean.tolist(), "target_std": std.tolist(), "embed_dim": args.embed_dim,
                        "dropout": args.dropout, "epoch": epoch, "val_mean_r2": score,
                        "val_r2": dict(zip([c for c, _ in TARGETS], r2.tolist())), "init": args.init,
                        **prof_meta},
                       out / "best_structure.pt")
        torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch,
                    **({"ema": ema.state_dict()} if ema is not None else {})}, out / "last_structure.pt")
        print(f"Epoch {epoch:02d} ({time.time() - t0:.0f}s, lr={opt.param_groups[1]['lr']:.2e}) | train loss "
              f"{np.mean(losses):.4f} | val mean R2 {score:.3f}{' *' if improved else ''} | "
              + " ".join(f"{c}={v:.2f}" for (c, _), v in zip(TARGETS, r2)), flush=True)


# --------------------------------------------------------------------------------------------------------------
# extract
# --------------------------------------------------------------------------------------------------------------

def load_structure_model(checkpoint: str, device: torch.device) -> Tuple[StructureNet, dict]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = StructureNet(ckpt["model_config"], len(ckpt["targets"]), embed_dim=ckpt["embed_dim"],
                         dropout=ckpt["dropout"], profile_dim=ckpt.get("profile_dim", 0))
    state = dict(ckpt["state_dict"])
    if "vol_norm.weight" not in state:  # checkpoints from before the profile branch kept this LayerNorm as head.0
        state = {("vol_norm." + k[len("head.0."):] if k.startswith("head.0.") else
                  f"head.{int(k.split('.')[1]) - 1}." + k.split(".", 2)[2] if k.startswith("head.") else k): v
                 for k, v in state.items()}
    model.load_state_dict(state)
    return model.to(device).eval(), ckpt


def cmd_extract(args: argparse.Namespace) -> None:
    _refuse_test(args.split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_structure_model(args.checkpoint, device)
    mean, std = np.array(ckpt["target_mean"]), np.array(ckpt["target_std"])
    names, paths, splits = [], [], []
    for s in args.split:
        n, p = read_split(s, args.map_dir)
        names += n
        paths += p
        splits += [Path(s).stem.replace("_data", "")] * len(n)
    prof = None
    if ckpt.get("profile_dim"):
        if not args.profiles:
            raise SystemExit("This model has an intensity-profile branch: give --profiles shell_profiles.npz.")
        prof = prep_profiles(load_profiles(args.profiles, names, ckpt["profile_key"]),
                             np.array(ckpt["profile_mean"], np.float32), np.array(ckpt["profile_std"], np.float32))
    dl = DataLoader(StructureMaps(paths, np.zeros((len(paths), len(TARGETS))), np.ones(len(paths)), augment=False,
                                  profiles=prof),
                    batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    embs, preds = [], []
    with torch.no_grad():
        for k, (vol, _z, _w, pr) in enumerate(dl):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                p, e = model(vol.to(device, non_blocking=True), pr.to(device))
            embs.append(e.float().cpu().numpy().astype(np.float16))
            preds.append(p.float().cpu().numpy() * std + mean)
            if k % 200 == 0:
                print(f"{min((k + 1) * args.batch_size, len(names))}/{len(names)}", flush=True)
    np.savez(args.out, names=np.array(names), split=np.array(splits), embedding=np.concatenate(embs),
             predicted_labels=np.concatenate(preds).astype(np.float32),
             label_names=np.array([c for c, _ in ckpt["targets"]]), checkpoint=np.array(args.checkpoint))
    print(f"Saved {len(names)} crystals to {args.out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train-split", required=True)
    t.add_argument("--val-split", required=True)
    t.add_argument("--map-dir")
    t.add_argument("--labels", required=True, help="structure_labels.py output.")
    t.add_argument("--init", help="Solvent U-Net checkpoint whose trunk initialises this model (recommended).")
    t.add_argument("--model-size", default="xlarge")
    t.add_argument("--family-weights", help="manifest.tsv: down-weight crystals by 1/n_family**power.")
    t.add_argument("--family-weight-power", type=float, default=0.5)
    t.add_argument("--out-dir", required=True)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--warmup-epochs", type=int, default=1)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--lr", type=float, default=3e-4, help="Head learning rate.")
    t.add_argument("--trunk-lr-scale", type=float, default=0.3, help="Trunk learning rate = lr * this.")
    t.add_argument("--weight-decay", type=float, default=1e-2)
    t.add_argument("--huber-delta", type=float, default=1.0, help="On standardised targets.")
    t.add_argument("--grad-clip", type=float, default=1.0)
    t.add_argument("--ema-decay", type=float, default=0.999)
    t.add_argument("--embed-dim", type=int, default=256)
    t.add_argument("--dropout", type=float, default=0.1)
    t.add_argument("--workers", type=int, default=16)
    t.add_argument("--profiles", help="shell_profiles.py output: add the intensity-profile input branch.")
    t.add_argument("--profile-key", default="shell_profile", help="Which profile in --profiles.")
    t.add_argument("--profile-dropout", type=float, default=0.2,
                   help="Fraction of training samples whose profile branch is zeroed.")
    t.set_defaults(func=cmd_train)
    e = sub.add_parser("extract")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--split", nargs="+", required=True)
    e.add_argument("--map-dir")
    e.add_argument("--out", required=True)
    e.add_argument("--batch-size", type=int, default=16)
    e.add_argument("--workers", type=int, default=16)
    e.add_argument("--profiles", help="shell_profiles.py output; required for a model with a profile branch.")
    e.set_defaults(func=cmd_extract)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
