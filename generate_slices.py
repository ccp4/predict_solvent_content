"""
Generate compact `(12, 128, 128)` 2D Patterson slice stacks (`float16` = 384 KB/crystal)
and pre-phasing diffraction/lattice metadata (`slice_metadata.tsv`) from `.mtz`,
`.cif`/`.ent`, or `.map(.gz)` files without materializing 3D Cartesian cubes.

Usage:
    python generate_slices.py sf_files.txt --output-dir slices_128 --metadata-out slice_metadata.tsv --workers 8
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional, Tuple
import numpy as np

from patterson import (
    DEFAULT_D_MIN,
    DEFAULT_GRID_SPACING,
    DEFAULT_ORIGIN_MASK_RADIUS,
    PattersonResult,
)
from patterson_slices import (
    DEFAULT_SLICE_SIZE,
    compute_patterson_slices_from_file,
)


def _derive_output_npy_path(input_path: Path, output_dir: Optional[Path]) -> Path:
    name = input_path.name
    for suffix in (
        ".map.gz", ".ccp4.gz", ".mrc.gz", ".cif.gz", ".ent.gz",
        ".map", ".ccp4", ".mrc", ".mtz", ".cif", ".ent", ".sf",
    ):
        if name.lower().endswith(suffix):
            stem = name[: -len(suffix)]
            break
    else:
        stem = input_path.stem

    target_dir = output_dir if output_dir is not None else input_path.parent
    return target_dir / f"{stem}_slices.npy" if output_dir is None else target_dir / f"{stem}.npy"


def _worker_slice_task(
    task: Tuple[str, Optional[Path], int, float, Optional[float], float, str]
) -> Tuple[str, Optional[str], Optional[str]]:
    file_str, output_dir, slice_size, spacing, d_min, mask_r, dtype_str = task
    src_path = Path(file_str)
    out_path = _derive_output_npy_path(src_path, output_dir)
    name = out_path.stem.removesuffix("_slices")
    out_dtype = np.float16 if dtype_str == "float16" else np.float32
    try:
        res: PattersonResult = compute_patterson_slices_from_file(
            file_path=src_path,
            slice_size=slice_size,
            grid_spacing=spacing,
            d_min=d_min,
            origin_mask_radius=mask_r,
        )
        np.save(out_path, res.array.astype(out_dtype))
        row = (
            f"{name}\t{out_path}\t{res.origin_to_sigma:.6f}\t"
            f"{res.asu_volume:.3f}\t{res.cell_volume:.3f}\t"
            f"{res.asu_equiv_radius:.3f}\t{res.cell_min_len:.3f}\t"
            f"{res.cell_mid_len:.3f}\t{res.cell_max_len:.3f}\t{res.cell_anisotropy:.4f}\t"
            f"{res.spacegroup_number}\t{res.point_group_order}\t{res.n_symops}\t"
            f"{res.native_d_min:.3f}\t{res.used_d_min:.3f}\t{res.d_max:.3f}\t"
            f"{res.wilson_b_est:.3f}\t{res.low_res_intensity_ratio:.6f}\t"
            f"{res.acentric_e2_minus_1:.6f}\t{res.mean_e4:.6f}\n"
        )
        return name, row, None
    except Exception as exc:
        return name, None, str(exc)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 12-slice 2D Patterson .npy stacks (~384 KB/crystal in float16)."
    )
    parser.add_argument(
        "input_file",
        help="Text file listing paths (last whitespace-delimited token per line) or a single crystallographic file.",
    )
    parser.add_argument("--slice-size", type=int, default=DEFAULT_SLICE_SIZE)
    parser.add_argument("--grid-spacing", type=float, default=DEFAULT_GRID_SPACING)
    parser.add_argument("--d-min", type=float, default=DEFAULT_D_MIN)
    parser.add_argument("--origin-mask-radius", type=float, default=DEFAULT_ORIGIN_MASK_RADIUS)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--metadata-out", type=Path, default=Path("slice_metadata.tsv"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    d_min = args.d_min if (args.d_min is not None and args.d_min > 0) else None
    in_path = Path(args.input_file)
    if in_path.suffix.lower() == ".txt":
        with open(in_path, "r", encoding="utf-8") as f:
            raw_paths = [line.split()[-1] for line in f if line.strip() and not line.startswith("#")]
    else:
        raw_paths = [str(in_path)]

    write_header = not args.metadata_out.exists() or args.metadata_out.stat().st_size == 0
    args.metadata_out.parent.mkdir(parents=True, exist_ok=True)

    tasks = [
        (fp, args.output_dir, args.slice_size, args.grid_spacing, d_min, args.origin_mask_radius, args.dtype)
        for fp in raw_paths
    ]

    with open(args.metadata_out, "a", encoding="utf-8") as meta_f:
        if write_header:
            meta_f.write(
                "name\tnpy_path\torigin_to_sigma\tasu_volume\tcell_volume\t"
                "asu_equiv_radius\tcell_min_len\tcell_mid_len\tcell_max_len\tcell_anisotropy\t"
                "spacegroup_number\tpoint_group_order\tn_symops\tnative_d_min\tused_d_min\td_max\t"
                "wilson_b_est\tlow_res_intensity_ratio\tacentric_e2_minus_1\tmean_e4\n"
            )

        if args.workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for name, row, err in pool.map(_worker_slice_task, tasks):
                    if row is not None:
                        meta_f.write(row)
                        meta_f.flush()
                    else:
                        print(f"Failed on {name}: {err}")
        else:
            for task in tasks:
                name, row, err = _worker_slice_task(task)
                if row is not None:
                    meta_f.write(row)
                    meta_f.flush()
                else:
                    print(f"Failed on {name}: {err}")


if __name__ == "__main__":
    main()
