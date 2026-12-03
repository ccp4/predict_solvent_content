"""
Crystallographically optimal 12-slice 2D representation of 3D Patterson maps.

Extracts a `(12, S, S)` stack (default `S = 128`, `1.0 A/px`, `384 KB` in float16)
directly from the origin-masked, Z-score normalized unit-cell `FloatGrid` without
materializing a full 3D Cartesian cube:

  - Channels 0..5 (6 slices): Icosahedral central planes through u = (0, 0, 0)
    with normals along the 6 five-fold axes `(0, 1, +-phi), (1, +-phi, 0), (+-phi, 0, 1)`,
    giving uniform angular coverage while avoiding (100)/(010)/(001) mirror-plane
    multiplicity bias, smoothed over a thin [-1, 0, +1] A Gaussian slab.
  - Channels 6..8 (3 slices): Crystallographic fractional mid-cell / Harker planes
    (`u = f_a, v = f_b, w = f_c`) orthogonal to reciprocal axes `a*, b*, c*`,
    automatically locking onto screw-axis Harker sections (`1/2, 1/3, 1/4, 1/6`)
    when present and otherwise sampling unit-cell midplanes (`1/2`), avoiding
    large-cell 128 A clipping even when `a, b, c > 128 A`.
  - Channels 9..11 (3 slices): Orthogonal RMS intermolecular slab projections
    `sqrt(mean_{16 <= |u_perp| <= 54 A} P^2) - 1.0` along X, Y, Z, capturing
    integrated 3D vector power so no solvent channels hide between flat slices.
"""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import gemmi
import numpy as np
from scipy.ndimage import map_coordinates

from patterson import (
    DEFAULT_D_MIN,
    DEFAULT_GRID_SPACING,
    DEFAULT_ORIGIN_MASK_RADIUS,
    PattersonResult,
    _extract_crystal_metadata,
    compute_normalized_patterson_grid_from_mtz,
    get_patterson_spacegroup,
    load_patterson_ccp4_map,
    read_sf_cif_to_mtz,
)

DEFAULT_SLICE_SIZE: int = 128
NUM_PATTERSON_SLICES: int = 12

_PHI = 0.5 * (1.0 + math.sqrt(5.0))
_ICOSAHEDRAL_NORMALS = np.array(
    [
        [0.0, 1.0, _PHI],
        [0.0, 1.0, -_PHI],
        [1.0, _PHI, 0.0],
        [1.0, -_PHI, 0.0],
        [_PHI, 0.0, 1.0],
        [-_PHI, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_ICOSAHEDRAL_NORMALS /= np.linalg.norm(_ICOSAHEDRAL_NORMALS, axis=1, keepdims=True)

_THIN_SLAB_WEIGHTS = np.array([0.25, 0.50, 0.25], dtype=np.float32)


def _orthonormal_plane_frame(
    normal: np.ndarray,
    preferred_u: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build right-handed orthonormal frame `(e1, e2, n)` for a plane with normal `n`."""
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(1e-12, float(np.linalg.norm(n)))

    if preferred_u is not None:
        u = np.asarray(preferred_u, dtype=np.float64)
        u = u - np.dot(u, n) * n
        if float(np.linalg.norm(u)) > 1e-8:
            e1 = u / float(np.linalg.norm(u))
            e2 = np.cross(n, e1)
            return e1, e2, n

    # Deterministic fallback axis least aligned with n
    ref = np.zeros(3, dtype=np.float64)
    ref[int(np.argmin(np.abs(n)))] = 1.0
    u = ref - np.dot(ref, n) * n
    e1 = u / float(np.linalg.norm(u))
    e2 = np.cross(n, e1)
    return e1, e2, n


def detect_harker_or_midcell_fractions(
    sg: Optional[gemmi.SpaceGroup],
) -> Tuple[float, float, float]:
    """
    Detect primary screw-axis Harker fractional offsets `(f_a, f_b, f_c)` in `(0, 0.5]`
    for crystallographic axes `a, b, c`; defaults to `0.5` (unit-cell midplane) on any
    axis without a pure screw translation.
    """
    if sg is None:
        return (0.5, 0.5, 0.5)

    den = gemmi.Op.DEN  # 24
    ident = [[den, 0, 0], [0, den, 0], [0, 0, den]]
    candidates: List[List[float]] = [[], [], []]

    for op in sg.operations().sym_ops:
        rot = op.rot
        if rot == ident:
            continue
        for axis in range(3):
            # Row `axis` of (I - R) == 0 means (I - R)*x has constant coordinate 0 on `axis`,
            # so u_axis = -t_axis (mod 1) is an exact Harker plane for ALL atoms x!
            row_diff = [ident[axis][j] - rot[axis][j] for j in range(3)]
            if row_diff == [0, 0, 0]:
                t_mod = (op.tran[axis] % den) / float(den)
                folded = min(t_mod, 1.0 - t_mod)
                if 0.05 < folded <= 0.5001:
                    candidates[axis].append(folded)

    out = []
    for axis in range(3):
        if candidates[axis]:
            # Prefer smallest fundamental screw step (e.g. 1/4 for 4_1, 1/3 for 3_1, 1/6 for 6_1, 1/2 for 2_1)
            out.append(float(min(candidates[axis])))
        else:
            out.append(0.5)
    return (out[0], out[1], out[2])


def _sample_thin_slab_plane(
    work_grid: gemmi.FloatGrid,
    center: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    normal: np.ndarray,
    slice_size: int,
    grid_spacing: float,
) -> np.ndarray:
    """
    Interpolate a `(slice_size, slice_size, 3)` thin slab at `[-1, 0, +1] * grid_spacing`
    along `normal` and return the `[0.25, 0.50, 0.25]` Gaussian-smoothed 2D slice.
    """
    buf = np.zeros((slice_size, slice_size, 3), dtype=np.float32)
    dz = grid_spacing
    z0 = -dz
    half = 0.5 * slice_size * grid_spacing

    mat = np.column_stack([grid_spacing * e1, grid_spacing * e2, dz * normal])
    vec = center - half * e1 - half * e2 + z0 * normal

    tr = gemmi.Transform()
    tr.mat.fromlist(mat.tolist())
    tr.vec.fromlist(vec.tolist())
    work_grid.interpolate_values(buf, tr)
    return np.tensordot(buf, _THIN_SLAB_WEIGHTS, axes=([2], [0])).astype(np.float32)


def _sample_rms_intermolecular_slab(
    work_grid: gemmi.FloatGrid,
    e1: np.ndarray,
    e2: np.ndarray,
    normal: np.ndarray,
    slice_size: int,
    grid_spacing: float,
    z_start: float = 16.0,
    z_end: float = 54.0,
    z_step: float = 2.0,
) -> np.ndarray:
    """
    Compute `sqrt(mean_{z in [z_start, z_end]} P(x, y, z)^2) - 1.0` along `normal`,
    symmetrized under `(x, y) <-> (-x, -y)` to reflect full `+-z` centrosymmetry.
    """
    n_steps = max(2, int(round((z_end - z_start) / z_step)) + 1)
    buf = np.zeros((slice_size, slice_size, n_steps), dtype=np.float32)
    half = 0.5 * slice_size * grid_spacing

    mat = np.column_stack([grid_spacing * e1, grid_spacing * e2, z_step * normal])
    vec = -half * e1 - half * e2 + z_start * normal

    tr = gemmi.Transform()
    tr.mat.fromlist(mat.tolist())
    tr.vec.fromlist(vec.tolist())
    work_grid.interpolate_values(buf, tr)

    rms = np.sqrt(np.mean(buf * buf, axis=2) + 1e-8).astype(np.float32) - 1.0
    # Symmetrize with (-x, -y) to include [-z_end, -z_start] centrosymmetric slab
    rms_inv = np.flip(rms, axis=(0, 1))
    if slice_size % 2 == 0:
        rms_inv = np.roll(rms_inv, shift=(1, 1), axis=(0, 1))
    return 0.5 * (rms + rms_inv)


def extract_12_slices_from_grid(
    grid: gemmi.FloatGrid,
    crystal_sg: Optional[gemmi.SpaceGroup] = None,
    slice_size: int = DEFAULT_SLICE_SIZE,
    grid_spacing: float = DEFAULT_GRID_SPACING,
    origin_mask_radius: float = DEFAULT_ORIGIN_MASK_RADIUS,
    metadata: Optional[Dict[str, Union[float, int, str]]] = None,
) -> Tuple[np.ndarray, PattersonResult]:
    """
    Normalize unit-cell `FloatGrid` (masking periodic + centering origins) and
    extract the `(12, slice_size, slice_size)` float32 slice stack + `PattersonResult`.
    """
    work_grid = grid.clone()
    orig_sg = crystal_sg if crystal_sg is not None else work_grid.spacegroup
    patt_sg = get_patterson_spacegroup(orig_sg)
    work_grid.spacegroup = patt_sg

    raw_origin = float(work_grid.get_value(0, 0, 0))
    grid_arr = np.array(work_grid, copy=False)

    finite_mask = np.isfinite(grid_arr)
    if not np.all(finite_mask):
        fill_val = float(np.mean(grid_arr[finite_mask])) if np.any(finite_mask) else 0.0
        grid_arr[~finite_mask] = fill_val

    if origin_mask_radius > 0.0:
        origin_mask_grid = gemmi.Int8Grid(*work_grid.shape)
        origin_mask_grid.set_unit_cell(work_grid.unit_cell)
        origin_mask_grid.spacegroup = patt_sg
        origin_mask_grid.set_points_around(
            gemmi.Position(0.0, 0.0, 0.0),
            radius=float(origin_mask_radius),
            value=1,
        )
        origin_mask_grid.symmetrize_max()
        is_origin = np.array(origin_mask_grid, copy=False) > 0
    else:
        is_origin = np.zeros(work_grid.shape, dtype=bool)

    non_origin = ~is_origin
    mu = float(np.mean(grid_arr[non_origin] if np.any(non_origin) else grid_arr, dtype=np.float64))
    sigma = float(np.std(grid_arr[non_origin] if np.any(non_origin) else grid_arr, dtype=np.float64))
    if sigma < 1e-12:
        sigma = 1.0
    origin_to_sigma = (raw_origin - mu) / sigma

    grid_arr -= mu
    grid_arr /= sigma
    if origin_mask_radius > 0.0:
        grid_arr[is_origin] = 0.0

    slices = np.zeros((NUM_PATTERSON_SLICES, slice_size, slice_size), dtype=np.float32)
    origin_zero = np.zeros(3, dtype=np.float64)

    # Channels 0..5: 6 icosahedral central planes
    for idx in range(6):
        e1, e2, n = _orthonormal_plane_frame(_ICOSAHEDRAL_NORMALS[idx])
        slices[idx] = _sample_thin_slab_plane(
            work_grid, origin_zero, e1, e2, n, slice_size, grid_spacing
        )

    # Channels 6..8: 3 crystallographic fractional Harker / mid-cell planes
    cell = work_grid.unit_cell
    orth_cols = np.array(cell.orth.mat.tolist(), dtype=np.float64)  # columns = a, b, c
    frac_rows = np.array(cell.frac.mat.tolist(), dtype=np.float64)  # rows = a*, b*, c*
    harker_fracs = detect_harker_or_midcell_fractions(orig_sg)

    for axis in range(3):
        recip_normal = frac_rows[axis]
        in_plane_axis = orth_cols[(axis + 1) % 3]
        e1, e2, n = _orthonormal_plane_frame(recip_normal, preferred_u=in_plane_axis)
        center_pos = harker_fracs[axis] * orth_cols[:, axis]
        slices[6 + axis] = _sample_thin_slab_plane(
            work_grid, center_pos, e1, e2, n, slice_size, grid_spacing
        )

    # Channels 9..11: 3 orthogonal Cartesian RMS intermolecular slab projections
    eye = np.eye(3, dtype=np.float64)
    for axis in range(3):
        e1 = eye[(axis + 1) % 3]
        e2 = eye[(axis + 2) % 3]
        n = eye[axis]
        slices[9 + axis] = _sample_rms_intermolecular_slab(
            work_grid, e1, e2, n, slice_size, grid_spacing
        )

    meta = metadata or _extract_crystal_metadata(cell, orig_sg)
    patt_res = PattersonResult(
        array=slices,
        origin_to_sigma=origin_to_sigma,
        non_origin_mean=mu,
        non_origin_std=sigma,
        cell_volume=float(meta.get("cell_volume", float("nan"))),
        asu_volume=float(meta.get("asu_volume", float("nan"))),
        spacegroup_number=int(meta.get("spacegroup_number", 1)),
        spacegroup_hm=str(meta.get("spacegroup_hm", "P 1")),
        point_group_order=int(meta.get("point_group_order", 1)),
        n_symops=int(meta.get("n_symops", 1)),
        cell_min_len=float(meta.get("cell_min_len", float("nan"))),
        cell_mid_len=float(meta.get("cell_mid_len", float("nan"))),
        cell_max_len=float(meta.get("cell_max_len", float("nan"))),
        cell_anisotropy=float(meta.get("cell_anisotropy", float("nan"))),
        asu_equiv_radius=float(meta.get("asu_equiv_radius", float("nan"))),
        native_d_min=float(meta.get("native_d_min", float("nan"))),
        used_d_min=float(meta.get("used_d_min", float("nan"))),
        d_max=float(meta.get("d_max", float("nan"))),
        wilson_b_est=float(meta.get("wilson_b_est", float("nan"))),
        low_res_intensity_ratio=float(meta.get("low_res_intensity_ratio", float("nan"))),
        acentric_e2_minus_1=float(meta.get("acentric_e2_minus_1", float("nan"))),
        mean_e4=float(meta.get("mean_e4", float("nan"))),
    )
    return slices, patt_res


def _extract_12_slices_from_3d_cube(
    cube: np.ndarray,
    slice_size: int = DEFAULT_SLICE_SIZE,
) -> np.ndarray:
    """Fallback extractor when input is an already-materialized 3D Cartesian `.npy` cube."""
    nx, ny, nz = cube.shape
    grid_1d = np.arange(slice_size, dtype=np.float32) - 0.5 * slice_size
    u, v = np.meshgrid(grid_1d, grid_1d, indexing="ij")
    center = np.array([0.5 * nx, 0.5 * ny, 0.5 * nz], dtype=np.float32)

    slices = np.zeros((NUM_PATTERSON_SLICES, slice_size, slice_size), dtype=np.float32)
    for idx in range(6):
        e1, e2, _ = _orthonormal_plane_frame(_ICOSAHEDRAL_NORMALS[idx])
        coords = (
            center[:, None, None]
            + e1[:, None, None].astype(np.float32) * u[None]
            + e2[:, None, None].astype(np.float32) * v[None]
        )
        slices[idx] = map_coordinates(cube, coords, order=1, mode="wrap")

    # Mid-box planes at +N/4 offset along X, Y, Z when unit-cell vectors are unavailable
    q_off = 0.25 * min(nx, ny, nz)
    eye = np.eye(3, dtype=np.float32)
    for axis in range(3):
        e1 = eye[(axis + 1) % 3]
        e2 = eye[(axis + 2) % 3]
        n = eye[axis]
        c_pos = center + q_off * n
        coords = c_pos[:, None, None] + e1[:, None, None] * u[None] + e2[:, None, None] * v[None]
        slices[6 + axis] = map_coordinates(cube, coords, order=1, mode="wrap")

    # Orthogonal RMS slabs over [16, min(54, N/2 - 1)]
    hi = min(54, (min(nx, ny, nz) // 2) - 1)
    lo = min(16, max(4, hi - 4))
    idx_pos = slice(nx // 2 + lo, nx // 2 + hi + 1)
    idx_neg = slice(nx // 2 - hi, nx // 2 - lo + 1)
    for axis in range(3):
        slab_p = np.take(cube, range(idx_pos.start, idx_pos.stop), axis=axis)
        slab_n = np.take(cube, range(idx_neg.start, idx_neg.stop), axis=axis)
        slab = np.concatenate([slab_p, slab_n], axis=axis)
        rms = np.sqrt(np.mean(slab * slab, axis=axis) + 1e-8).astype(np.float32) - 1.0
        if rms.shape != (slice_size, slice_size):
            coords2 = np.meshgrid(
                np.linspace(0, rms.shape[0] - 1, slice_size),
                np.linspace(0, rms.shape[1] - 1, slice_size),
                indexing="ij",
            )
            rms = map_coordinates(rms, coords2, order=1, mode="nearest")
        slices[9 + axis] = rms
    return slices


def compute_patterson_slices_from_file(
    file_path: Union[str, Path],
    slice_size: int = DEFAULT_SLICE_SIZE,
    grid_spacing: float = DEFAULT_GRID_SPACING,
    d_min: Optional[float] = DEFAULT_D_MIN,
    origin_mask_radius: float = DEFAULT_ORIGIN_MASK_RADIUS,
) -> PattersonResult:
    """
    Compute `(12, slice_size, slice_size)` Patterson slice stack + metadata from
    `.mtz`, `.cif`/`.ent`, `.map(.gz)`, or `.npy` (either `(12, S, S)` or `(N, N, N)`).
    """
    path = Path(file_path)
    name_lower = path.name.lower()

    if name_lower.endswith(".npy"):
        arr = np.load(str(path)).astype(np.float32, copy=False)
        if arr.ndim == 3 and arr.shape[0] == NUM_PATTERSON_SLICES:
            slices = arr
        elif arr.ndim == 3:
            slices = _extract_12_slices_from_3d_cube(arr, slice_size=slice_size)
        else:
            raise ValueError(f"Unsupported .npy shape {arr.shape} in {file_path}")
        return PattersonResult(
            array=slices,
            origin_to_sigma=float("nan"),
            non_origin_mean=0.0,
            non_origin_std=1.0,
            cell_volume=float("nan"),
            asu_volume=float("nan"),
            spacegroup_number=0,
            spacegroup_hm="Unknown",
            point_group_order=0,
            n_symops=0,
        )

    if name_lower.endswith((".map", ".map.gz", ".ccp4", ".ccp4.gz", ".mrc", ".mrc.gz")):
        ccp4 = gemmi.read_ccp4_map(str(path), setup=True)
        orig_sg = ccp4.grid.spacegroup
        meta = _extract_crystal_metadata(ccp4.grid.unit_cell, orig_sg)
        _, res = extract_12_slices_from_grid(
            ccp4.grid,
            crystal_sg=orig_sg,
            slice_size=slice_size,
            grid_spacing=grid_spacing,
            origin_mask_radius=origin_mask_radius,
            metadata=meta,
        )
        return res

    if name_lower.endswith(".mtz"):
        mtz = gemmi.read_mtz_file(str(path))
    elif name_lower.endswith((".cif", ".cif.gz", ".ent", ".ent.gz", ".sf")):
        mtz = read_sf_cif_to_mtz(path)
    else:
        raise ValueError(f"Unsupported crystallographic file extension: {file_path}")

    orig_sg = mtz.spacegroup
    grid, meta = compute_normalized_patterson_grid_from_mtz(
        mtz, d_min=d_min, grid_spacing=grid_spacing
    )
    _, res = extract_12_slices_from_grid(
        grid,
        crystal_sg=orig_sg,
        slice_size=slice_size,
        grid_spacing=grid_spacing,
        origin_mask_radius=origin_mask_radius,
        metadata=meta,
    )
    return res
