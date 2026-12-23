"""
Script for training the multi-modal 3D ResidualUNetSE3D (`unet`) and ViTVNet (`vitvnet`)
solvent-content models with pre-phasing diffraction/lattice metadata fusion.

Priority 3 training features:
1. 3D octahedral cube-symmetry augmentations (48 origin-preserving rotations/reflections).
2. Weighted Smooth L1 (Huber) loss with Inverse Label-Density Weighting (LDS) to
   prevent regression-to-the-mean while resisting extreme PDB outlier labels.
3. Automatic Mixed Precision (`torch.amp.autocast`, bfloat16 by default), `AdamW` + linear warmup +
   `CosineAnnealingLR`, gradient clipping, and `DistributedDataParallel` (`torchrun`).

Usage:
    python train.py training_data.txt validation_data.txt unet --map-metadata map_metadata.tsv
    torchrun --nproc_per_node=2 train.py training_data.txt validation_data.txt unet

Validation, and so best_<type>.pt, use an exponential moving average (EMA) of the weights
(--ema-decay, 0 disables); the epoch log also shows the raw weights' RMSE for comparison.
Each epoch overwrites models/last_<type>.pt (raw and EMA weights + optimizer and AMP state)
and, when validation RMSE improves, models/best_<type>.pt; no per-epoch weight files are kept. To
continue a run with a longer schedule (run from the same directory; --lr sets the new
schedule's peak):
    python train.py ... unet --resume models/last_unet.pt --epochs 40
"""

import argparse
import copy
import math
import os
from pathlib import Path
from random import shuffle
import time
from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from build_dataset import family_weights
from dl_common import load_dl_metadata_tsv
from get_data import MapDataset
from patterson import DEFAULT_GRID_SIZE
from patterson_slices import NUM_PATTERSON_SLICES
from slicesolv import MultiSlice2DNet
from usolv import UNET_PRESETS, build_unet
from vitsolv import VIT_PRESETS, build_vitvnet


class WeightedMSE(nn.Module):
    """Legacy tail-weighted MSE loss."""

    def __init__(self, weight: float = 8.0) -> None:
        super().__init__()
        self.weight = weight

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        per_sample = (predictions - targets) ** 2 * (torch.abs(targets - 0.5) * self.weight + 1.0)
        if sample_weights is not None:
            per_sample = per_sample * sample_weights
        return torch.mean(per_sample)


class WeightedHuberLoss(nn.Module):
    """
    Outlier-resilient Smooth L1 (Huber) loss combined with Inverse Label-Density
    Weighting (LDS) so extreme high/low solvent crystals receive balanced gradient
    signal without chasing mis-annotated PDB outliers.
    """

    def __init__(self, delta: float = 0.04, tail_boost: float = 2.0) -> None:
        super().__init__()
        self.delta = delta
        self.tail_boost = tail_boost

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base = F.huber_loss(predictions, targets, reduction="none", delta=self.delta)
        if sample_weights is not None:
            return torch.mean(base * sample_weights)
        tail_factor = 1.0 + self.tail_boost * torch.abs(targets - 0.5)
        return torch.mean(base * tail_factor)


def binned_gaussian_kde(y: np.ndarray, bandwidth: float, n_bins: int = 4096) -> np.ndarray:
    """
    `mean_j exp(-0.5 ((y_i - y_j) / bw)^2)` evaluated in O(N) via a histogram
    convolved with the Gaussian kernel (the exact pairwise form needs N^2 memory,
    ~30 GB at 60k entries).  Bin width is << bandwidth, so the error is negligible.
    """
    lo, hi = float(y.min()) - 5 * bandwidth, float(y.max()) + 5 * bandwidth
    counts, edges = np.histogram(y, bins=n_bins, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    dx = edges[1] - edges[0]
    half = int(math.ceil(5 * bandwidth / dx))
    offsets = np.arange(-half, half + 1) * dx
    kernel = np.exp(-0.5 * (offsets / bandwidth) ** 2)
    grid = np.convolve(counts.astype(np.float64), kernel, mode="same") / y.size
    return np.interp(y, centers, grid)


def compute_lds_weights(targets_01: np.ndarray, bandwidth: float = 0.04) -> np.ndarray:
    """
    Compute Inverse Label-Density Smoothing weights `1 / sqrt(KDE(y))` over
    training targets in [0, 1], normalized to mean 1.0 and clipped to [0.5, 6.0].
    """
    y = targets_01.ravel().astype(np.float64)
    if y.size < 4:
        return np.ones_like(y, dtype=np.float32)
    kde = binned_gaussian_kde(y, max(0.005, bandwidth))
    w = 1.0 / np.sqrt(np.maximum(kde, 1e-6))
    w /= np.mean(w)
    return np.clip(w, 0.5, 6.0).astype(np.float32)


def _read_split_file(file_path: str, do_shuffle: bool = False) -> Tuple[List[str], np.ndarray, List[str]]:
    with open(file_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]

    if do_shuffle:
        shuffle(lines)

    paths: List[str] = []
    targets: List[float] = []
    names: List[str] = []

    for line in lines:
        ls = line.split()
        names.append(ls[0])
        val = float(ls[1])
        targets.append(val / 100.0 if val > 1.0 else val)
        paths.append(ls[2])

    target_arr = np.expand_dims(np.asarray(targets, dtype=np.float32), axis=1)
    return paths, target_arr, names


def get_training_data(
    training_input_file_path: str,
    validation_input_file_path: str,
) -> Tuple[List[str], np.ndarray, List[str], List[str], np.ndarray, List[str]]:
    train_in, train_out, train_names = _read_split_file(training_input_file_path, do_shuffle=True)
    val_in, val_out, val_names = _read_split_file(validation_input_file_path, do_shuffle=False)
    return train_in, train_out, train_names, val_in, val_out, val_names


def check_input_shape(npy_path: str, model_type: str, grid_size: int) -> None:
    """
    Fail fast when a split file points at inputs of the wrong kind for `model_type`:
    `slicesolv` needs (12, H, W) slice stacks from patterson_slices.py, while `unet` and
    `vitvnet` need (G, G, G) Patterson grids from generate_maps.py.
    """
    shape = tuple(np.load(npy_path, mmap_mode="r").shape)
    if model_type == "slicesolv":
        ok = len(shape) == 3 and shape[0] == NUM_PATTERSON_SLICES
        expected = f"({NUM_PATTERSON_SLICES}, H, W) slice stack (patterson_slices.py output)"
    else:
        ok = shape == (grid_size, grid_size, grid_size)
        expected = f"({grid_size}, {grid_size}, {grid_size}) Patterson grid (generate_maps.py output)"
    if not ok:
        raise SystemExit(
            f"Input {npy_path} has shape {shape}, but model '{model_type}' expects a {expected}. "
            "Check the npy paths in the split files (e.g. slices_out/ vs maps_out/) or --grid-size."
        )


def _pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return float("nan")
    return float(np.corrcoef(y_true.ravel(), y_pred.ravel())[0, 1])


def _unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, (nn.DataParallel, DDP)) else model


class ModelEMA:
    """
    Exponential moving average of model weights, updated after every optimizer step.

    The effective decay ramps up as `min(decay, (1 + n) / (10 + n))` over the first updates,
    so the average is not dominated by the random initial weights. Buffers (e.g. the fitted
    metadata scaler) are copied rather than averaged. Validation and best_<type>.pt use these
    averaged weights, which are smoother than the raw weights at any single step.
    """

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        ema_params = list(self.module.parameters())
        torch._foreach_lerp_(ema_params, [p.detach() for p in model.parameters()], 1.0 - d)
        for b_ema, b in zip(self.module.buffers(), model.buffers()):
            b_ema.copy_(b)

    def state_dict(self) -> dict:
        return {"state_dict": self.module.state_dict(), "updates": self.updates}

    def load_state_dict(self, state: dict) -> None:
        self.module.load_state_dict(state["state_dict"])
        self.updates = int(state["updates"])


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
    min_lr_ratio: float = 0.02,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = max(0, min(warmup_epochs, total_epochs - 1))

    def _lr_lambda(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return float(epoch + 1) / float(warmup)
        if total_epochs <= warmup + 1:
            return 1.0
        progress = float(epoch - warmup) / float(max(1, total_epochs - warmup - 1))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def main() -> None:
    default_workers = min(8, os.cpu_count() or 1)
    parser = argparse.ArgumentParser(description="Train 3D Patterson + metadata solvent content models.")
    parser.add_argument("training_file", help="Path to training split file (name solvent_pct npy_path).")
    parser.add_argument("validation_file", help="Path to validation split file.")
    parser.add_argument("model_type", choices=("unet", "vitvnet", "slicesolv"), help="Model architecture.")
    parser.add_argument(
        "--map-metadata",
        type=Path,
        default=None,
        help="Path to map_metadata.tsv for pre-phasing metadata fusion (auto-detected if ./map_metadata.tsv exists).",
    )
    parser.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE[0])
    parser.add_argument(
        "--model-size", "--unet-size", dest="model_size", choices=tuple(UNET_PRESETS), default="base",
        help="Width/depth preset for unet (UNET_PRESETS in usolv.py: base 12.5M, large 39M, "
             "xlarge 69M parameters) or vitvnet (VIT_PRESETS in vitsolv.py: base 7.0M, large 23.4M, "
             "xlarge 53.9M). Ignored for slicesolv.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--loss", choices=("huber", "mse"), default="huber")
    parser.add_argument("--huber-delta", type=float, default=0.04, help="Huber delta on [0, 1] scale (0.04 = 4% solvent).")
    parser.add_argument("--loss-weight", type=float, default=8.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=default_workers)
    parser.add_argument("--no-augment", action="store_true", help="Disable 3D cube-symmetry training augmentations.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA automatic mixed precision.")
    parser.add_argument(
        "--amp-dtype", choices=("bf16", "fp16"), default="bf16",
        help="Mixed-precision dtype. bf16 has float32's range, so large activations cannot overflow "
             "and no gradient scaler is needed; fp16 overflowed on maps with extreme Patterson peaks.",
    )
    parser.add_argument(
        "--family-weights", type=Path, default=None,
        help="manifest.tsv from build_dataset.py: down-weight entries by 1/n_family**power.",
    )
    parser.add_argument("--family-weight-power", type=float, default=0.5)
    parser.add_argument(
        "--ema-decay", type=float, default=0.999,
        help="Per-step decay of the weight EMA used for validation and best_<type>.pt "
             "(0.999 averages over ~1000 steps; 0 disables and uses the raw weights).",
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Checkpoint to resume from. models/last_<model_type>.pt also restores optimizer and AMP "
             "scaler state; best_<model_type>.pt or a bare state dict (e.g. models/model_N from older runs) restores weights only.",
    )
    parser.add_argument(
        "--epoch-start", type=int, default=None,
        help="Starting epoch index when resuming (default: the epoch after the checkpoint's; "
             "required for bare model_N state dicts, which record no epoch).",
    )
    args = parser.parse_args()

    # DistributedDataParallel setup if launched via `torchrun`
    is_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if is_ddp:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        is_main = dist.get_rank() == 0
    else:
        local_rank = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        is_main = True

    abs_path = os.getcwd()
    training_input_file_path = (
        args.training_file if os.path.isabs(args.training_file) else os.path.join(abs_path, args.training_file)
    )
    validation_input_file_path = (
        args.validation_file if os.path.isabs(args.validation_file) else os.path.join(abs_path, args.validation_file)
    )

    meta_tsv = args.map_metadata
    if meta_tsv is None:
        for cand_name in (
            ("slice_metadata.tsv", "map_metadata.tsv")
            if args.model_type == "slicesolv"
            else ("map_metadata.tsv", "slice_metadata.tsv")
        ):
            cand_meta = Path(abs_path) / cand_name
            if cand_meta.is_file():
                meta_tsv = cand_meta
                break
    metadata_map = load_dl_metadata_tsv(meta_tsv)

    if is_main:
        print(f"Using device: {device} (DDP={is_ddp})")
        if device.type == "cuda":
            print(torch.cuda.get_device_name(local_rank))
        if metadata_map:
            print(f"Loaded pre-phasing metadata for {len(metadata_map)} entries from {meta_tsv}")

    (
        training_input,
        training_output,
        training_names,
        validation_input,
        validation_output,
        validation_names,
    ) = get_training_data(training_input_file_path, validation_input_file_path)
    for split_paths in (training_input, validation_input):
        if split_paths:
            check_input_shape(split_paths[0], args.model_type, args.grid_size)

    lds_weights = compute_lds_weights(training_output)
    if args.family_weights is not None:
        fam_w = np.asarray(family_weights(training_names, args.family_weights, args.family_weight_power), dtype=np.float32)
        lds_weights = lds_weights * fam_w
        lds_weights = (lds_weights / np.mean(lds_weights)).astype(np.float32)
        if is_main:
            print(
                f"Family down-weighting (power={args.family_weight_power}): "
                f"weight range [{lds_weights.min():.3f}, {lds_weights.max():.3f}]"
            )
    training_data = MapDataset(
        training_input,
        training_output,
        training_names,
        metadata_map=metadata_map,
        sample_weights=lds_weights,
        augment=not args.no_augment,
        return_extra=True,
    )
    validation_data = MapDataset(
        validation_input,
        validation_output,
        validation_names,
        metadata_map=metadata_map,
        augment=False,
        return_extra=True,
    )

    if is_main:
        print(f"Training data size: {len(training_input)} | Validation data size: {len(validation_input)}")

    img_size = (args.grid_size, args.grid_size, args.grid_size)
    # unet/vitvnet width/depth; stored in checkpoints. slicesolv has a single size.
    size_presets: Optional[dict] = {"unet": UNET_PRESETS, "vitvnet": VIT_PRESETS}.get(args.model_type)
    model_config: Optional[dict] = None
    if args.model_type == "vitvnet":
        model_config = dict(VIT_PRESETS[args.model_size])
        base_model: nn.Module = build_vitvnet(model_config, grid_size=args.grid_size)
    elif args.model_type == "slicesolv":
        base_model = MultiSlice2DNet()
    else:
        model_config = dict(UNET_PRESETS[args.model_size])
        base_model = build_unet(model_config)
    if is_main:
        n_params = sum(p.numel() for p in base_model.parameters()) / 1e6
        size_note = f" '{args.model_size}' {model_config}" if model_config is not None else ""
        print(f"Model: {args.model_type}{size_note}, {n_params:.1f}M parameters")

    # Fit internal metadata standardization buffers directly from finite training metadata
    base_model.fit_metadata_scaler(training_data.metadata.numpy())  # type: ignore[operator]

    # Training state carried over from a resumed checkpoint (optimizer/scaler only exist in last_*.pt).
    resume_meta: dict = {}
    epoch_start = args.epoch_start if args.epoch_start is not None else 0
    if args.resume is not None:
        ckpt_obj = torch.load(args.resume, map_location="cpu", weights_only=True)
        if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj:
            state_dict = ckpt_obj["state_dict"]
            resume_meta = ckpt_obj
        else:
            state_dict = ckpt_obj
        clean_state = {k.removeprefix("module."): v for k, v in state_dict.items()}
        if size_presets is not None:
            # Checkpoints without a stored config predate --model-size and are the base size.
            ckpt_config = resume_meta.get("model_config") or size_presets["base"]
            if dict(ckpt_config) != model_config:
                sizes = [k for k, v in size_presets.items() if v == dict(ckpt_config)]
                raise SystemExit(
                    f"{args.resume} holds a {args.model_type} of size "
                    f"{sizes[0] if sizes else ckpt_config}, not '{args.model_size}': "
                    "pass the matching --model-size."
                )
        base_model.load_state_dict(clean_state)
        if args.epoch_start is None:
            if "epoch" not in resume_meta:
                raise SystemExit(
                    f"{args.resume} records no epoch: pass --epoch-start (e.g. N + 1 for models/model_N)."
                )
            epoch_start = int(resume_meta["epoch"]) + 1
        if is_main:
            kind = "weights + optimizer state" if "optimizer" in resume_meta else "weights only"
            print(f"Loading model {args.resume} ({kind}; starting at epoch {epoch_start})")

    model: nn.Module = base_model.to(device)
    if is_ddp:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)
    elif device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    pin_mem = device.type == "cuda"
    train_sampler: Optional[DistributedSampler] = DistributedSampler(training_data, shuffle=True) if is_ddp else None
    training_loader = DataLoader(
        training_data,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        persistent_workers=(args.num_workers > 0),
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        persistent_workers=(args.num_workers > 0),
    )

    loss_fn: nn.Module = (
        WeightedHuberLoss(delta=args.huber_delta)
        if args.loss == "huber"
        else WeightedMSE(weight=args.loss_weight)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    if "optimizer" in resume_meta:
        optimizer.load_state_dict(resume_meta["optimizer"])
        # Keep Adam moments, but take lr / weight decay from this run's arguments so a resumed
        # run can use a new schedule (the scheduler below re-derives lr from initial_lr).
        for group in optimizer.param_groups:
            group.pop("initial_lr", None)
            group["lr"] = args.lr
            group["weight_decay"] = args.weight_decay
    scheduler = _build_warmup_cosine_scheduler(
        optimizer, total_epochs=args.epochs, warmup_epochs=args.warmup_epochs
    )
    for _ in range(epoch_start):
        scheduler.step()

    use_amp = (device.type == "cuda") and (not args.no_amp)
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    if use_amp and amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise SystemExit("This GPU does not support bfloat16: pass --amp-dtype fp16 (or --no-amp).")
    # Loss scaling is only needed for float16's narrow range.
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    if scaler.is_enabled() and resume_meta.get("scaler"):
        scaler.load_state_dict(resume_meta["scaler"])

    # Only the main rank validates and saves, so only it keeps the weight average.
    ema: Optional[ModelEMA] = None
    if is_main and args.ema_decay > 0.0:
        ema = ModelEMA(_unwrap_model(model), args.ema_decay)
        if "ema" in resume_meta:
            ema.load_state_dict(resume_meta["ema"])

    models_dir = os.path.join(abs_path, "models")
    if is_main:
        os.makedirs(models_dir, exist_ok=True)

    best_path = os.path.join(models_dir, f"best_{args.model_type}.pt")
    best_val_rmse = float("inf")
    if args.resume is not None:
        # Never let a resumed run overwrite a better best_*.pt with a worse epoch.
        if "best_val_rmse" in resume_meta:
            best_val_rmse = float(resume_meta["best_val_rmse"])
        elif "val_rmse" in resume_meta:
            best_val_rmse = float(resume_meta["val_rmse"])
        if os.path.isfile(best_path):
            existing = torch.load(best_path, map_location="cpu", weights_only=True)
            if isinstance(existing, dict) and "val_rmse" in existing:
                best_val_rmse = min(best_val_rmse, float(existing["val_rmse"]))
        if is_main and math.isfinite(best_val_rmse):
            print(f"Best validation RMSE so far: {best_val_rmse:.2f}% (only better epochs replace {best_path})")
        if is_main:
            print(f"Learning rate for epoch {epoch_start}: {optimizer.param_groups[0]['lr']:.2e}")

    try:
        for epoch in range(epoch_start, args.epochs):
            t0 = time.time()
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            model.train()
            train_losses: List[float] = []
            skipped_batches = 0
            train_preds: List[float] = []
            train_targets: List[float] = []

            train_corr_path = os.path.join(abs_path, f"training_correlation_{epoch}.txt")
            training_file = open(train_corr_path, "w", encoding="utf-8") if is_main else None
            try:
                for inputs, metas, labels, weights, names in training_loader:
                    inputs = inputs.to(device, dtype=torch.float32, non_blocking=pin_mem)
                    metas = metas.to(device, dtype=torch.float32, non_blocking=pin_mem)
                    labels = labels.to(device, dtype=torch.float32, non_blocking=pin_mem)
                    weights = weights.to(device, dtype=torch.float32, non_blocking=pin_mem)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        outputs = model(inputs, metas)
                        loss = loss_fn(outputs, labels, weights)

                    loss_val = float(loss.item())
                    step_ok = math.isfinite(loss_val)
                    if is_ddp:
                        # All ranks must skip together, or the gradient all-reduce would hang.
                        flag = torch.tensor([1.0 if step_ok else 0.0], device=device)
                        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                        step_ok = bool(flag.item() > 0.5)
                    if step_ok:
                        scaler.scale(loss).backward()
                        if args.grad_clip > 0.0:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                        scaler.step(optimizer)
                        scaler.update()
                        if ema is not None:
                            ema.update(_unwrap_model(model))
                    else:
                        # Skip the batch here rather than leaving it to GradScaler: every skip
                        # halves the fp16 loss scale, and once it underflows the scaler lets
                        # NaN gradients through and corrupts every weight.
                        skipped_batches += 1

                    train_losses.append(loss_val)
                    lbl_np = labels.detach().cpu().numpy().ravel()
                    out_np = outputs.detach().float().cpu().numpy().ravel()
                    train_targets.extend(lbl_np.tolist())
                    train_preds.extend(out_np.tolist())
                    if training_file is not None:
                        for name, t_val, p_val in zip(names, lbl_np, out_np):
                            training_file.write(f"{name} {t_val:.6f} {p_val:.6f}\n")
            finally:
                if training_file is not None:
                    training_file.close()

            scheduler.step()

            # Never save, or train on from, non-finite weights: stop with the previous files intact.
            if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
                raise SystemExit(
                    f"Non-finite weights after epoch {epoch}; models/last_{args.model_type}.pt and "
                    f"best_{args.model_type}.pt were left as they were before this epoch."
                )

            if is_main:
                raw_state = _unwrap_model(model).state_dict()

                # Validate the EMA weights when enabled; the raw weights are scored in the same
                # pass (one extra forward per batch, no extra data loading) for comparison.
                raw_model = _unwrap_model(model)
                raw_model.eval()
                eval_model = ema.module if ema is not None else raw_model
                eval_state = ema.module.state_dict() if ema is not None else raw_state
                val_losses: List[float] = []
                val_preds: List[float] = []
                val_raw_preds: List[float] = []
                val_targets: List[float] = []
                val_corr_path = os.path.join(abs_path, f"validation_correlation_{epoch}.txt")
                with open(val_corr_path, "w", encoding="utf-8") as validation_file, torch.no_grad():
                    for vinputs, vmetas, vlabels, _, vnames in validation_loader:
                        vinputs = vinputs.to(device, dtype=torch.float32, non_blocking=pin_mem)
                        vmetas = vmetas.to(device, dtype=torch.float32, non_blocking=pin_mem)
                        vlabels = vlabels.to(device, dtype=torch.float32, non_blocking=pin_mem)
                        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                            voutputs = eval_model(vinputs, vmetas)
                            vloss = loss_fn(voutputs, vlabels)
                            if ema is not None:
                                val_raw_preds.extend(raw_model(vinputs, vmetas).float().cpu().numpy().ravel().tolist())

                        val_losses.append(float(vloss.item()))
                        vlbl_np = vlabels.cpu().numpy().ravel()
                        vout_np = voutputs.float().cpu().numpy().ravel()
                        val_targets.extend(vlbl_np.tolist())
                        val_preds.extend(vout_np.tolist())
                        for name, t_val, p_val in zip(vnames, vlbl_np, vout_np):
                            validation_file.write(f"{name} {t_val:.6f} {p_val:.6f}\n")

                tr_t = np.asarray(train_targets) * 100.0
                tr_p = np.asarray(train_preds) * 100.0
                tr_ok = np.isfinite(tr_p)
                tr_t, tr_p = tr_t[tr_ok], tr_p[tr_ok]
                skip_note = (
                    f", skipped {skipped_batches} non-finite batches ({int((~tr_ok).sum())} NaN predictions)"
                    if skipped_batches else ""
                )
                va_t = np.asarray(val_targets) * 100.0
                va_p = np.asarray(val_preds) * 100.0
                val_rmse = float(np.sqrt(np.mean((va_t - va_p) ** 2))) if len(va_t) > 0 else float("nan")
                raw_note = ""
                if ema is not None and len(va_t) > 0:
                    raw_rmse = float(np.sqrt(np.mean((va_t - np.asarray(val_raw_preds) * 100.0) ** 2)))
                    raw_note = f" (raw weights {raw_rmse:.2f}%)"
                cur_lr = optimizer.param_groups[0]["lr"]

                if math.isfinite(val_rmse) and val_rmse <= best_val_rmse:
                    best_val_rmse = val_rmse
                    torch.save(
                        {
                            "state_dict": eval_state,
                            "model_type": args.model_type,
                            "grid_size": args.grid_size,
                            "model_config": model_config,
                            "epoch": epoch,
                            "val_rmse": val_rmse,
                            "ema": ema is not None,
                        },
                        best_path,
                    )

                # Full training state of the latest epoch, for `--resume models/last_<type>.pt`.
                # Written to a temporary file first so an interrupted save cannot corrupt it.
                last_path = os.path.join(models_dir, f"last_{args.model_type}.pt")
                torch.save(
                    {
                        "state_dict": raw_state,
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                        "model_type": args.model_type,
                        "grid_size": args.grid_size,
                        "model_config": model_config,
                        "epoch": epoch,
                        "val_rmse": val_rmse,
                        "best_val_rmse": best_val_rmse,
                        **({"ema": ema.state_dict()} if ema is not None else {}),
                    },
                    last_path + ".tmp",
                )
                os.replace(last_path + ".tmp", last_path)

                elapsed = time.time() - t0
                print(
                    f"Epoch {epoch:02d} ({elapsed:.1f}s, lr={cur_lr:.2e}) | "
                    f"Train Loss={np.nanmean(train_losses):.5f}, MAE={np.mean(np.abs(tr_t - tr_p)):.2f}%, r={_pearson_r(tr_t, tr_p):.4f}{skip_note} | "
                    f"Val Loss={np.mean(val_losses):.5f}, RMSE={val_rmse:.2f}%{raw_note}, MAE={np.mean(np.abs(va_t - va_p)):.2f}%, r={_pearson_r(va_t, va_p):.4f}"
                )
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
