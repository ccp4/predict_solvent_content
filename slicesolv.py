"""
Multi-View 2D Residual-SE + Cross-View Attention Network (`MultiSlice2DNet`)
for predicting protein crystal solvent content from 12-slice Patterson stacks
`(B, 12, S, S)` and pre-phasing diffraction/lattice metadata.

Architecture highlights:
1. Shared-weight 2D Residual-SE encoder processes each of the 12 slices
   independently (`(B*12, 1, S, S)`), avoiding spatially unaligned cross-channel
   convolutions across non-coplanar slices.
2. Combines 2D Concentric Radial Ring Pooling around each slice center with
   2D `[AvgPool, StdPool, MaxPool]` contrast pooling.
3. Adds within-family permutation-invariant slice-type embeddings for the 3 slice
   families (`0..5`: icosahedral central, `6..8`: fractional Harker/mid-cell,
   `9..11`: orthogonal RMS intermolecular slab), runs 2 cross-view self-attention
   layers, aggregates `[Mean, Std]` per family (capturing 3D packing anisotropy),
   and fuses pre-phasing metadata via `MetadataFusionHead`.
"""

from typing import Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

from dl_common import NUM_DL_METADATA, MetadataFusionHead
from patterson_slices import NUM_PATTERSON_SLICES


def _groups_2d(channels: int, max_groups: int = 8) -> int:
    g = min(max_groups, channels)
    while g > 1 and (channels % g != 0):
        g -= 1
    return max(1, g)


class SqueezeExcite2D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(4, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[0], x.shape[1]
        cw = self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1)
        sw = self.spatial(x)
        return 0.5 * (x * cw + x * sw)


class ResBlockSE2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.05) -> None:
        super().__init__()
        if stride > 1 or in_ch != out_ch:
            layers = []
            if stride > 1:
                layers.append(nn.AvgPool2d(kernel_size=stride, stride=stride))
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False))
            layers.append(nn.GroupNorm(_groups_2d(out_ch), out_ch))
            self.shortcut: nn.Module = nn.Sequential(*layers)
        else:
            self.shortcut = nn.Identity()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(_groups_2d(out_ch), out_ch),
            nn.ELU(inplace=True),
        )
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_groups_2d(out_ch), out_ch),
        )
        self.act = nn.ELU(inplace=True)
        self.se = SqueezeExcite2D(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = self.conv2(self.drop(self.conv1(x)))
        return self.se(self.act(out + res))


class RadialRingPool2D(nn.Module):
    """Pool per-channel mean & std across concentric 2D rings around `(H/2, W/2)`."""

    def __init__(self, spatial_size: int = 32, num_rings: int = 4, eps: float = 1e-6) -> None:
        super().__init__()
        self.spatial_size = spatial_size
        self.eps = eps
        c = (torch.arange(spatial_size, dtype=torch.float32) + 0.5) / float(spatial_size) - 0.5
        r = torch.sqrt(c[:, None] ** 2 + c[None, :] ** 2)
        edges = torch.linspace(0.0, 0.5001, steps=num_rings + 1)
        weights = []
        for idx in range(num_rings):
            mask = ((r >= edges[idx]) & (r < edges[idx + 1])).float().reshape(-1)
            weights.append(mask / mask.sum().clamp(min=1.0))
        # Shape: (H*W, num_rings)
        self.register_buffer("ring_weights_flat", torch.stack(weights, dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = self.spatial_size
        if x.shape[-1] != d or x.shape[-2] != d:
            x = F.interpolate(x, size=(d, d), mode="bilinear", align_corners=False)
        xf = x.float().flatten(2)  # (N, C, H*W)
        w = self.ring_weights_flat.float()
        means = torch.matmul(xf, w)
        sq_means = torch.matmul(xf * xf, w)
        stds = torch.sqrt(torch.clamp(sq_means - means * means, min=0.0) + self.eps)
        return torch.cat([means.flatten(1), stds.flatten(1)], dim=1).to(x.dtype)


class ContrastPool2D(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c = x.shape[0], x.shape[1]
        mean = self.avg_pool(x).view(n, c)
        mx = self.max_pool(x).view(n, c)
        xf = x.float().view(n, c, -1)
        var = torch.mean((xf - xf.mean(dim=-1, keepdim=True)) ** 2, dim=-1)
        std = torch.sqrt(var + self.eps).to(x.dtype)
        return torch.cat([mean, std, mx], dim=1)


class CrossViewBlock(nn.Module):
    """Permutation-equivariant cross-slice Transformer block."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class MultiSlice2DNet(nn.Module):
    """
    Shared-weight 2D Multi-View Encoder + Cross-View Self-Attention + FiLM Metadata Fusion.
    Accepts `(B, 12, S, S)` (or `(B, 1, 12, S, S)`) slice stacks and optional `(B, 17)` metadata.
    """

    def __init__(
        self,
        num_slices: int = NUM_PATTERSON_SLICES,
        channels: Sequence[int] = (32, 64, 128, 192, 256),
        view_dim: int = 192,
        dropout_prob: float = 0.1,
        meta_dim: int = NUM_DL_METADATA,
    ) -> None:
        super().__init__()
        assert num_slices == 12, "Expected 12 crystallographic slices (6 central + 3 Harker + 3 RMS)."
        self.num_slices = num_slices

        self.stem = nn.Sequential(
            nn.Conv2d(1, channels[0], kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(_groups_2d(channels[0]), channels[0]),
            nn.ELU(inplace=True),
            ResBlockSE2D(channels[0], channels[0], stride=1, dropout=0.0),
        )
        self.stage1 = ResBlockSE2D(channels[0], channels[1], stride=2, dropout=0.5 * dropout_prob)  # 32x32
        self.stage2 = ResBlockSE2D(channels[1], channels[2], stride=2, dropout=0.5 * dropout_prob)  # 16x16
        self.stage3 = ResBlockSE2D(channels[2], channels[3], stride=2, dropout=0.5 * dropout_prob)  # 8x8
        self.stage4 = ResBlockSE2D(channels[3], channels[4], stride=2, dropout=0.5 * dropout_prob)  # 4x4

        self.ring_pool = RadialRingPool2D(spatial_size=32, num_rings=4)
        self.contrast_pool = ContrastPool2D()

        raw_slice_dim = (3 * channels[4]) + (4 * 2 * channels[1])
        self.view_proj = nn.Sequential(
            nn.LayerNorm(raw_slice_dim),
            nn.Linear(raw_slice_dim, view_dim),
            nn.SiLU(inplace=True),
        )

        # Family IDs: 0 for 6 icosahedral central planes, 1 for 3 Harker/mid-cell planes, 2 for 3 RMS slabs
        family_ids = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=torch.long)
        self.register_buffer("family_ids", family_ids)
        self.family_embed = nn.Embedding(3, view_dim)

        self.cross_view = nn.Sequential(
            CrossViewBlock(view_dim, num_heads=4, dropout=dropout_prob),
            CrossViewBlock(view_dim, num_heads=4, dropout=dropout_prob),
            nn.LayerNorm(view_dim),
        )

        # Family-wise [Mean, Std] over the 3 slice families -> 3 * 2 * view_dim -> 256
        agg_dim = 3 * 2 * view_dim
        self.agg_proj = nn.Sequential(
            nn.Linear(agg_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
        )

        self.fusion_head = MetadataFusionHead(
            vol_dim=256,
            meta_dim=meta_dim,
            hidden_dim=128,
            dropout_prob=dropout_prob,
        )

    def fit_metadata_scaler(self, meta_matrix) -> None:
        self.fusion_head.fit_metadata_scaler(meta_matrix)

    @staticmethod
    def _mean_std_tokens(tokens: torch.Tensor) -> torch.Tensor:
        mean = tokens.mean(dim=1)
        tf = tokens.float()
        var = torch.mean((tf - tf.mean(dim=1, keepdim=True)) ** 2, dim=1)
        std = torch.sqrt(var + 1e-6).to(tokens.dtype)
        return torch.cat([mean, std], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        metadata: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x.ndim == 5 and x.shape[1] == 1:
            x = x.squeeze(1)
        bsz, n_views, h, w = x.shape

        flat_views = x.reshape(bsz * n_views, 1, h, w)
        f0 = self.stem(flat_views)
        f1 = self.stage1(f0)
        rings = self.ring_pool(f1)
        f4 = self.stage4(self.stage3(self.stage2(f1)))
        contrast = self.contrast_pool(f4)

        view_tokens = self.view_proj(torch.cat([contrast, rings], dim=1)).view(bsz, n_views, -1)
        view_tokens = view_tokens + self.family_embed(self.family_ids).unsqueeze(0).to(view_tokens.dtype)
        view_tokens = self.cross_view(view_tokens)

        central_summary = self._mean_std_tokens(view_tokens[:, 0:6, :])
        harker_summary = self._mean_std_tokens(view_tokens[:, 6:9, :])
        rms_summary = self._mean_std_tokens(view_tokens[:, 9:12, :])

        vol_feat = self.agg_proj(torch.cat([central_summary, harker_summary, rms_summary], dim=1))
        return self.fusion_head(vol_feat, metadata)
