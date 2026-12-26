#!/usr/bin/env python3
"""
Shell-averaged intensity profiles (from structure factors) and radial Patterson profiles (from the saved maps),
for testing whether they carry secondary-structure information that the U-Net input lacks.

The U-Net's Patterson maps are E^2-normalised (<|F|^2/eps> = 1 in every resolution shell), which removes the
spherically averaged intensity profile, where helix (~10 A, ~5 A) and sheet (4.7 A) scattering is strongest.
Per crystal this writes:
  shell_profile    log <I/eps> in 49 equal-width bins of 1/d from 1/30 to 1/2.5 A^-1, minus its mean over the
                   bins between 6 and 3.5 A (overall scale); NaN where a bin has fewer than 10 reflections or lies
                   beyond the data's resolution
  shell_profile35  the same, restricted to bins with d >= 3.5 A (the maps' resolution limit)
  patterson_radial spherical average of the saved map from 4 to 40 A in 0.5 A shells

Only training and validation splits are processed; the test split is refused.

  python shell_profiles.py --split ~/training_data.txt ~/validation_data.txt \
      --sf-files ~/dataset_outdir/sf_files.txt --map-dir ~/maps_out \
      --out training_runs/structure_unet/shell_profiles.npz --workers 40
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

S_EDGES = np.linspace(1.0 / 30.0, 1.0 / 2.5, 50)      # 49 bins in 1/d
S_CENTRES = 0.5 * (S_EDGES[1:] + S_EDGES[:-1])
SCALE_BINS = (S_CENTRES >= 1.0 / 6.0) & (S_CENTRES <= 1.0 / 3.5)
BINS_35 = S_CENTRES <= 1.0 / 3.5
R_EDGES = np.arange(4.0, 40.01, 0.5)
MIN_REFL = 10

_RADIUS: Dict[int, np.ndarray] = {}


def shell_profile(sf_path: str) -> np.ndarray:
    import gemmi

    from patterson import _select_obs_column, read_sf_cif_to_mtz

    mtz = read_sf_cif_to_mtz(sf_path)
    obs, sig, is_intensity = _select_obs_column(mtz)
    hkl = mtz.make_miller_array()
    inv_d2 = mtz.make_1_d2_array()
    ops = mtz.spacegroup.operations()
    ok = np.isfinite(obs) & np.isfinite(inv_d2) & (inv_d2 > 0) & ~ops.systematic_absences(hkl)
    if sig is not None:
        ok &= np.isfinite(sig) & (sig > 0)
        ok &= (obs > -3.0 * sig) if is_intensity else (obs >= 0.0)
    else:
        ok &= obs >= (-1e9 if is_intensity else 0.0)
    eps = ops.epsilon_factor_without_centering_array(hkl).astype(np.float64)
    i = (np.maximum(obs, 0.0) if is_intensity else obs.astype(np.float64) ** 2) / eps
    s = np.sqrt(inv_d2)
    idx = np.digitize(s[ok], S_EDGES) - 1
    inside = (idx >= 0) & (idx < len(S_CENTRES))
    idx, vals = idx[inside], i[ok][inside]
    cnt = np.bincount(idx, minlength=len(S_CENTRES))
    tot = np.bincount(idx, weights=vals, minlength=len(S_CENTRES))
    with np.errstate(divide="ignore", invalid="ignore"):
        prof = np.where((cnt >= MIN_REFL) & (tot > 0), np.log(tot / np.maximum(cnt, 1)), np.nan)
    ref = prof[SCALE_BINS]
    if not np.isfinite(ref).any():
        return np.full(len(S_CENTRES), np.nan)
    return prof - np.nanmean(ref)


def patterson_radial(map_path: str) -> np.ndarray:
    arr = np.load(map_path).astype(np.float32, copy=False)
    n = arr.shape[0]
    if n not in _RADIUS:
        c = np.arange(n) - n // 2
        r = np.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2)  # 1 A grid
        _RADIUS[n] = np.digitize(r.ravel(), R_EDGES) - 1
    idx = _RADIUS[n]
    keep = (idx >= 0) & (idx < len(R_EDGES) - 1)
    cnt = np.bincount(idx[keep], minlength=len(R_EDGES) - 1)
    tot = np.bincount(idx[keep], weights=arr.ravel()[keep], minlength=len(R_EDGES) - 1)
    return tot / np.maximum(cnt, 1)


def _worker(task: Tuple[str, Optional[str], Optional[str]]):
    name, sf, mp_path = task
    out = {"name": name, "shell": np.full(len(S_CENTRES), np.nan), "radial": np.full(len(R_EDGES) - 1, np.nan),
           "error": ""}
    try:
        if sf:
            out["shell"] = shell_profile(sf)
        else:
            out["error"] = "no structure-factor file"
    except Exception as exc:
        out["error"] = f"shell: {type(exc).__name__}: {exc}"[:160]
    try:
        if mp_path:
            out["radial"] = patterson_radial(mp_path)
    except Exception as exc:
        out["error"] += f" radial: {type(exc).__name__}: {exc}"[:160]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", nargs="+", required=True)
    p.add_argument("--sf-files", required=True, help="Text file listing structure-factor files (<pdb>.cif.gz).")
    p.add_argument("--map-dir", required=True, help="Directory of saved <name>.npy Patterson maps.")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    for s in args.split:
        if "test" in Path(s).name.lower():
            raise SystemExit(f"Refusing '{s}': the test split stays untouched until the models are final.")
    names = []
    for s in args.split:
        names += [l.split()[0] for l in open(s, encoding="utf-8") if l.strip() and not l.startswith("#")]
    sf = {}
    for line in open(args.sf_files, encoding="utf-8"):
        line = line.strip()
        if line:
            sf.setdefault(Path(line).name.split(".")[0].split("-")[0].removeprefix("r").lower(), line)
    tasks = [(n, sf.get(n.lower()), str(Path(args.map_dir) / f"{n}.npy")) for n in names]
    if args.limit:
        tasks = tasks[: args.limit]
    print(f"{len(tasks)} crystals; {sum(1 for t in tasks if t[1])} with structure factors", flush=True)
    res = []
    with mp.Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap(_worker, tasks, chunksize=8)):
            res.append(r)
            if k % 5000 == 0:
                print(f"{k}/{len(tasks)}", flush=True)
    shell = np.stack([r["shell"] for r in res]).astype(np.float32)
    shell35 = np.where(BINS_35[None, :], shell, np.nan)[:, BINS_35]
    np.savez(args.out, names=np.array([r["name"] for r in res]), shell_profile=shell, shell_profile35=shell35,
             patterson_radial=np.stack([r["radial"] for r in res]).astype(np.float32),
             s_centres=S_CENTRES, r_edges=R_EDGES, errors=np.array([r["error"] for r in res]))
    n_err = sum(1 for r in res if r["error"])
    print(f"Wrote {args.out}: {len(res)} crystals, {n_err} with errors; shell bins filled "
          f"{np.isfinite(shell).mean():.1%}")


if __name__ == "__main__":
    main()
