#!/usr/bin/env python3
"""
Direct-space Patterson self-rotation function (SRF) and tNCS features on the centred Cartesian Patterson grids.

For each map, the correlation between P(x) and P(Rx) is computed over Patterson points with 5 A < |x| < b, for
rotations of 360/n degrees (n = 2..12) about 1650 axes covering a hemisphere, at integration radii b = 12, 18 and
26 A. The spherically averaged radial profile is subtracted first, so only angular structure is correlated.
Rotations within 12 degrees of a crystallographic rotation (the space group's point group, in gemmi's
orthogonalisation frame, which is the frame of the Patterson grid) are excluded, so the remaining peaks are
non-crystallographic symmetry.

Per radius and order n it reports the highest correlation and its robust z-score against all rotations of that
order. It also reports the overall top peak, its order and z-score, and peak counts. The tNCS features are the
highest Patterson value more than 12 A from the origin, as a fraction of the origin peak height, and its distance.

These features carry evidence about the copy number (a 3-fold NCS peak allows only multiples of 3) and feed the
copy-number head in `copy_number.py`. They do not improve the MW-free solvent models (see results.md).

Batch use, writing a feature table for the maps in split files:
  python srf.py --split ~/training_data.txt ~/validation_data.txt --map-dir ~/maps_out \
      --cells dataset_build/manifest.tsv --map-metadata ~/map_metadata.tsv --out srf_features.tsv

Single maps: `SelfRotationFunction(device).features(array, unit_cell, spacegroup_hm, origin_to_sigma)`.
"""

import argparse
import csv
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SRF_ORDERS: Tuple[int, ...] = tuple(range(2, 13))
SRF_RADII: Tuple[float, ...] = (12.0, 18.0, 26.0)
INNER_RADIUS = 5.0       # A; excludes the origin peak region
POINT_STEP = 2.0         # A; spacing of the sampled Patterson points
N_AXES = 1650            # rotation axes on a hemisphere
EXCLUDE_DEG = 12.0       # exclusion around crystallographic rotations
RADIAL_BIN = 0.5         # A; bin width of the subtracted radial profile
TNCS_MIN_DIST = 12.0     # A; tNCS peaks are searched beyond this distance from the origin
PEAK_CC = 0.3            # count rotations with CC above this
PEAK_Z = 5.0             # and with robust z above this
ROT_CHUNK = 2048


def srf_columns() -> List[str]:
    cols = ["cryst_cc_mean", "cryst_cc_min", "n_cryst_rot"]
    for b in SRF_RADII:
        for n in SRF_ORDERS:
            cols += [f"srf_b{int(b)}_c{n}_max", f"srf_b{int(b)}_c{n}_z"]
        cols += [f"srf_b{int(b)}_top", f"srf_b{int(b)}_top_n", f"srf_b{int(b)}_top_z",
                 f"srf_b{int(b)}_npk03", f"srf_b{int(b)}_npk_z5"]
    return cols + ["tncs_peak_frac", "tncs_peak_dist"]


def _fibonacci_hemisphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = 1 - i / n
    phi = i * math.pi * (3 - math.sqrt(5))
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def _axis_angle(u: np.ndarray, chi: float) -> np.ndarray:
    u = u / np.linalg.norm(u)
    k = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(chi) * k + (1 - math.cos(chi)) * k @ k


def crystallographic_rotations(unit_cell: Sequence[float], spacegroup_hm: str) -> List[np.ndarray]:
    """Proper, non-identity rotations of the space group's point group, as Cartesian matrices O R O^-1."""
    import gemmi

    sg = gemmi.find_spacegroup_by_name(spacegroup_hm) if spacegroup_hm else None
    if sg is None or unit_cell is None or not all(math.isfinite(float(v)) for v in unit_cell):
        return []
    cell = gemmi.UnitCell(*[float(v) for v in unit_cell])
    o = np.array(cell.orth.mat.tolist())
    oi = np.linalg.inv(o)
    out = []
    for op in sg.operations().sym_ops:
        r = np.array(op.rot, dtype=float) / gemmi.Op.DEN
        if np.linalg.det(r) < 0:  # Patterson/Laue groups carry inversion; only proper rotations relate copies
            continue
        rc = o @ r @ oi
        if np.allclose(rc, np.eye(3), atol=1e-6):
            continue
        if not any(np.allclose(rc, x, atol=1e-6) for x in out):
            out.append(rc)
    return out


def _corr(a: torch.Tensor, b: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Pearson CC of a [P] with each row of b [R, P] within each shell mask column of m [P, S] -> [R, S]."""
    n = m.sum(0)
    sa, saa = a @ m, (a * a) @ m
    sb, sbb, sab = b @ m, (b * b) @ m, (b * a) @ m
    cov = sab - sa * sb / n
    va = saa - sa * sa / n
    vb = sbb - sb * sb / n
    return cov / torch.sqrt(va.clamp_min(1e-9) * vb.clamp_min(1e-9))


class SelfRotationFunction:
    """Computes SRF/tNCS features for centred Cartesian Patterson grids of a fixed size and spacing."""

    def __init__(self, device: Optional[torch.device] = None, grid_size: int = 128, grid_spacing: float = 1.0):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.n, self.spacing = grid_size, grid_spacing
        dev = self.device
        if (grid_size // 2) * grid_spacing < SRF_RADII[-1] + 1:
            raise ValueError("Patterson box too small for the largest SRF integration radius.")

        axes = _fibonacci_hemisphere(N_AXES)
        rots, rot_n = [], []
        for order in SRF_ORDERS:
            for u in axes:
                rots.append(_axis_angle(u, 2 * math.pi / order))
                rot_n.append(order)
        self.rots = torch.tensor(np.array(rots), dtype=torch.float32, device=dev)
        self.rot_n = torch.tensor(rot_n, device=dev)

        g = np.arange(-SRF_RADII[-1], SRF_RADII[-1] + 1e-6, POINT_STEP)
        pts = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        r = np.linalg.norm(pts, axis=1)
        keep = (r > INNER_RADIUS) & (r < SRF_RADII[-1])
        pts, r = pts[keep], r[keep]
        self.n_points = len(pts)
        self.points = torch.tensor(pts, dtype=torch.float32, device=dev)
        self.shell_mask = torch.tensor(np.stack([r < b for b in SRF_RADII], 1), dtype=torch.float32, device=dev)
        self.base_grid = self._to_grid(self.points)

        c = (np.arange(grid_size) - grid_size // 2) * grid_spacing
        rr = np.linalg.norm(np.stack(np.meshgrid(c, c, c, indexing="ij"), -1), axis=-1)
        rr_t = torch.tensor(rr, dtype=torch.float32, device=dev)
        self.far = rr_t > TNCS_MIN_DIST
        self.n_rbins = int(rr.max() / RADIAL_BIN) + 2
        self.rbin_vox = (rr_t / RADIAL_BIN).long().reshape(-1)
        self.rbin_cnt = torch.bincount(self.rbin_vox, minlength=self.n_rbins).float().clamp_min(1)
        self.rbin_pts = torch.tensor((r / RADIAL_BIN).astype(np.int64), device=dev)

    def _to_grid(self, xyz: torch.Tensor) -> torch.Tensor:
        """Cartesian A -> grid_sample coordinates. Array index i,j,k = x,y,z at (idx - N/2) * spacing."""
        idx = xyz / self.spacing + self.n // 2
        return ((idx / (self.n - 1)) * 2 - 1)[..., [2, 1, 0]]

    def _sample(self, vol: torch.Tensor, rots: torch.Tensor) -> torch.Tensor:
        """Values of vol at R x for every rotation R [R, 3, 3] and sampled point x -> [R, P]."""
        out = []
        for s in range(0, rots.shape[0], ROT_CHUNK):
            grid = self._to_grid(torch.einsum("rij,pj->rpi", rots[s:s + ROT_CHUNK], self.points))
            v = F.grid_sample(vol, grid.view(1, -1, 1, 1, 3), mode="bilinear", align_corners=True)
            out.append(v.view(-1, self.n_points))
        return torch.cat(out, 0)

    @torch.no_grad()
    def features(self, array, unit_cell: Optional[Sequence[float]], spacegroup_hm: Optional[str],
                 origin_to_sigma: float = float("nan")) -> Dict[str, float]:
        """
        SRF/tNCS features for one Patterson grid (shape [N, N, N], origin at N/2, origin region masked to 0).
        Without a unit cell and space group, crystallographic rotations cannot be excluded and the NCS statistics
        are dominated by crystal symmetry; such features should not be used for the copy-number head.
        """
        vol = torch.as_tensor(np.asarray(array, dtype=np.float32), device=self.device)
        vol = vol.reshape(self.n, self.n, self.n)
        v5 = vol.view(1, 1, self.n, self.n, self.n)
        prof = torch.bincount(self.rbin_vox, weights=vol.reshape(-1), minlength=self.n_rbins) / self.rbin_cnt
        radial = prof[self.rbin_pts]
        a = F.grid_sample(v5, self.base_grid.view(1, -1, 1, 1, 3), mode="bilinear",
                          align_corners=True).view(-1) - radial
        cc = _corr(a, self._sample(v5, self.rots) - radial, self.shell_mask)  # [R, S]

        out: Dict[str, float] = {}
        cryst = crystallographic_rotations(unit_cell, spacegroup_hm) if unit_cell is not None else []
        if cryst:
            crt = torch.tensor(np.array(cryst), dtype=torch.float32, device=self.device)
            ccc = _corr(a, self._sample(v5, crt) - radial, self.shell_mask)[:, 1]
            out.update(cryst_cc_mean=ccc.mean().item(), cryst_cc_min=ccc.min().item(), n_cryst_rot=float(len(cryst)))
            # Angle between sampled R and crystallographic C: trace(R C^T) = 1 + 2 cos(theta).
            tr = torch.einsum("rij,cij->rc", self.rots, crt)
            ang = torch.rad2deg(torch.acos(((tr - 1) / 2).clamp(-1, 1))).min(1).values
            ok = ang > EXCLUDE_DEG
        else:
            out.update(cryst_cc_mean=float("nan"), cryst_cc_min=float("nan"), n_cryst_rot=0.0)
            ok = torch.ones(len(self.rots), dtype=torch.bool, device=self.device)

        for si, b in enumerate(SRF_RADII):
            c = cc[:, si]
            tag = f"srf_b{int(b)}"
            tops, zs = [], []
            for order in SRF_ORDERS:
                cn = c[(self.rot_n == order) & ok]
                if cn.numel() == 0:
                    out[f"{tag}_c{order}_max"] = out[f"{tag}_c{order}_z"] = float("nan")
                    tops.append(-1.0)
                    zs.append(0.0)
                    continue
                med = cn.median()
                mad = (cn - med).abs().median() * 1.4826 + 1e-6
                mx = cn.max()
                z = ((mx - med) / mad).item()
                out[f"{tag}_c{order}_max"], out[f"{tag}_c{order}_z"] = mx.item(), z
                tops.append(mx.item())
                zs.append(z)
            j = int(np.argmax(zs))
            cs = c[ok]
            med = cs.median()
            mad = (cs - med).abs().median() * 1.4826 + 1e-6
            out[f"{tag}_top"] = max(tops)
            out[f"{tag}_top_n"] = float(SRF_ORDERS[j])
            out[f"{tag}_top_z"] = max(zs)
            out[f"{tag}_npk03"] = float((cs > PEAK_CC).sum().item())
            out[f"{tag}_npk_z5"] = float(((cs - med) / mad > PEAK_Z).sum().item())

        vm = torch.where(self.far, vol, torch.full_like(vol, -1e9))
        idx = int(torch.argmax(vm).item())
        i, j, k = idx // (self.n * self.n), (idx // self.n) % self.n, idx % self.n
        h = self.n // 2
        good_o2s = origin_to_sigma is not None and math.isfinite(origin_to_sigma) and origin_to_sigma != 0
        out["tncs_peak_frac"] = vm.max().item() / origin_to_sigma if good_o2s else float("nan")
        out["tncs_peak_dist"] = math.sqrt((i - h) ** 2 + (j - h) ** 2 + (k - h) ** 2) * self.spacing
        return out


# --------------------------------------------------------------------------------------------------------------
# Batch feature table
# --------------------------------------------------------------------------------------------------------------

def _read_cells(path: str) -> Dict[str, Tuple[Tuple[float, ...], str]]:
    """{name: ((a, b, c, alpha, beta, gamma), space-group H-M)} from dataset_build/manifest.tsv."""
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"):
        cell = tuple(float(r[k]) for k in ("a", "b", "c", "alpha", "beta", "gamma"))
        out[r["pdb_code"].lower()] = (cell, r["space_group"])
    return out


def _read_origin_to_sigma(path: Optional[str]) -> Dict[str, float]:
    if not path:
        return {}
    return {r["name"].lower(): float(r["origin_to_sigma"] or "nan")
            for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t")}


class _Maps(torch.utils.data.Dataset):
    def __init__(self, names: List[str], paths: List[str]) -> None:
        self.names, self.paths = names, paths

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int):
        try:
            return self.names[i], np.load(self.paths[i]).astype(np.float32)
        except (OSError, ValueError):
            return self.names[i], None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", nargs="+", required=True, help="Split file(s): 'name solvent path' per line.")
    p.add_argument("--map-dir", help="Read <map-dir>/<name>.npy instead of the path in the split file.")
    p.add_argument("--cells", required=True, help="manifest.tsv with a, b, c, alpha, beta, gamma, space_group.")
    p.add_argument("--map-metadata", help="map_metadata.tsv (origin_to_sigma, for the tNCS peak fraction).")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()

    names, paths = [], []
    for split in args.split:
        for line in open(split, encoding="utf-8"):
            parts = line.split()
            if parts and not parts[0].startswith("#"):
                names.append(parts[0])
                paths.append(str(Path(args.map_dir) / f"{parts[0]}.npy") if args.map_dir else parts[2])
    cells = _read_cells(args.cells)
    o2s = _read_origin_to_sigma(args.map_metadata)
    srf = SelfRotationFunction()
    print(f"{len(names)} maps, {srf.n_points} points, {len(srf.rots)} rotations, device {srf.device}", flush=True)
    dl = torch.utils.data.DataLoader(_Maps(names, paths), batch_size=None, num_workers=args.workers,
                                     prefetch_factor=4 if args.workers else None)
    cols = srf_columns()
    t0 = time.time()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fo:
        fo.write("\t".join(["name"] + cols) + "\n")
        for k, (name, arr) in enumerate(dl):
            if arr is None or np.asarray(arr).ndim != 3:
                continue
            cell, sg = cells.get(name.lower(), (None, None))
            feats = srf.features(arr, cell, sg, o2s.get(name.lower(), float("nan")))
            fo.write("\t".join([name] + [f"{feats[c]:.4f}" for c in cols]) + "\n")
            if k % 500 == 0:
                print(f"{k}/{len(names)} {time.time() - t0:.0f}s", flush=True)
                fo.flush()


if __name__ == "__main__":
    main()
