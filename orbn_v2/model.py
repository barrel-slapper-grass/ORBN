"""ORBN v2: Bare-Essentials Transformer-Less 4D Octree Refined Basis Network.

Pure field-theoretic Deposit -> Upward Coarsen -> Single Multi-Resolution Query:
  - Zero token-to-token attention or sliding-window token loops.
  - Zero searchsorted, zero discrete topology jumps, zero FFI/custom C++/Rust/CUDA.
  - Multi-chart 3D smooth Bernstein spatial octree (coarse 2^3=8 + fine 4^3=64 basis).
  - Exact causal Barnes-Hut dyadic temporal tree (widths 1, 2, 4, ..., N/2):
      For shifted index q = floor((t + 1) / 2^ell), every query in block q reads:
        0                              if q < 2
        T[ell][q - 2]                  if q >= 2 and q is even
        T[ell][q - 2] + T[ell][q - 3]  if q >= 3 and q is odd
    Guarantees an exact disjoint causal partition of [0, t) with strict well-separatedness
    and exact length invariance (8K -> 16K -> 64K with zero time_scale squashing).
  - Optional native SpectralHingeLoss on the coarse-to-fine octree refinement residual.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .fused_octree import fused_barnes_hut_octree
from .masking import packed_sequence_groups, prediction_mask
from .triton_octree import triton_bspline_octree, triton_runtime_ready


@dataclass
class ORBNv2Config:
    """Configuration for ORBNv2_LM.

    `fine_start_level` and `ultra_start_level` may be either a single uniform value or a
    per-layer sequence of length `n_layers` (e.g., `ultra_start_level=(6, None, None, None)`
    for L0-only 3-tier spatial density matching).
    """
    vocab_size: int = 50257
    n_layers: int = 4
    d_model: int = 384
    n_charts: int = 8
    d_ff: int = 1024
    fine_start_level: int | tuple[int, ...] = 3
    ultra_start_level: int | None | tuple[int | None, ...] = None
    spatial_basis: str = 'bspline'  # 'bspline' (C^1 compact h-refined octree, default) or 'bernstein' (global deg-3)
    max_level_buckets: int = 16
    ood_gate_decay: float = 0.25    # Geometric damping gamma**(ell - L_max + 1) for OOD levels ell >= L_max
    mass_floor: float = 1e-3
    mass_mode: str = 'softplus'     # 'softplus' (default) or 'exp' (smooth log-space exp(10*tanh(z/10)))
    checkpoint_blocks: bool = False
    use_fused: bool = True
    use_triton: bool = True         # Automatic fused Triton B-spline octree when available on CUDA


def _resolve_per_layer(val, n_layers: int, name: str) -> tuple:
    if isinstance(val, (list, tuple)):
        if len(val) != n_layers:
            raise ValueError(f'{name} sequence length ({len(val)}) must equal n_layers ({n_layers})')
        return tuple(val)
    return (val,) * n_layers


def bernstein_1d_deg1(u: torch.Tensor) -> torch.Tensor:
    """Degree-1 Bernstein basis [1-u, u] on (0, 1). Shape: (..., 2)."""
    return torch.stack((1.0 - u, u), dim=-1)


def bernstein_1d_deg3(u: torch.Tensor) -> torch.Tensor:
    """Degree-3 Bernstein basis [(1-u)^3, 3u(1-u)^2, 3u^2(1-u), u^3]. Shape: (..., 4)."""
    om = 1.0 - u
    om2 = om * om
    u2 = u * u
    return torch.stack((om2 * om, 3.0 * u * om2, 3.0 * u2 * om, u2 * u), dim=-1)


def bernstein_3d_coarse(p: torch.Tensor) -> torch.Tensor:
    """3D tensor-product degree-1 Bernstein basis on 2^3=8 octants. p: (..., 3) -> (..., 8)."""
    b = torch.stack((1.0 - p, p), dim=-1)  # (..., 3, 2)
    return (b[..., 0, :, None, None] * b[..., 1, None, :, None] * b[..., 2, None, None, :]).flatten(-3)


class _FusedBernstein3DFine(torch.autograd.Function):
    """Fused 3D degree-3 Bernstein basis (4^3=64) saving only p (..., 3) for analytical backward."""

    @staticmethod
    def forward(ctx, p: torch.Tensor) -> torch.Tensor:
        om = 1.0 - p
        om2 = om * om
        p2 = p * p
        u = torch.stack((om2 * om, 3.0 * p * om2, 3.0 * p2 * om, p2 * p), dim=-1)  # (..., 3, 4)
        out = (u[..., 0, :, None, None] * u[..., 1, None, :, None] * u[..., 2, None, None, :]).flatten(-3)
        ctx.save_for_backward(p)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (p,) = ctx.saved_tensors
        om = 1.0 - p
        om2 = om * om
        p2 = p * p
        u = torch.stack((om2 * om, 3.0 * p * om2, 3.0 * p2 * om, p2 * p), dim=-1)  # (..., 3, 4)
        bx, by, bz = u[..., 0, :], u[..., 1, :], u[..., 2, :]

        g = grad_out.reshape(*p.shape[:-1], 4, 4, 4)
        gz = (g * bz[..., None, None, :]).sum(dim=-1)
        d_bx = (gz * by[..., None, :]).sum(dim=-1)
        d_by = (gz * bx[..., :, None]).sum(dim=-2)
        bxy = bx[..., :, None] * by[..., None, :]
        d_bz = (g * bxy[..., None]).sum(dim=(-3, -2))
        d_b = torch.stack((d_bx, d_by, d_bz), dim=-2)  # (..., 3, 4)

        q0 = om2
        q1 = 2.0 * p * om
        q2 = p2
        d_p = 3.0 * (
            d_b[..., 0] * (-q0)
            + d_b[..., 1] * (q0 - q1)
            + d_b[..., 2] * (q1 - q2)
            + d_b[..., 3] * q2
        )
        return d_p


class _FusedBSpline3DFine(torch.autograd.Function):
    """Branchless fused C^1 compact h-refined octree quadratic B-spline (4^3=64, <=27/64 active).

    With t = 2p - 1 in [-1, 1], a = ReLU(-t), b = ReLU(t) (so a * b == 0 identically):
      N0 = a^2,  N1 = (0.5 - t) - 1.5 a^2 + 0.5 b^2,  N2 = (0.5 + t) + 0.5 a^2 - 1.5 b^2,  N3 = b^2
      N0' = -4a, N1' = -2 + 6a + 2b,                  N2' = 2 - 2a - 6b,                   N3' = 4b
    Zero torch.where branches in both forward and backward, saving only p (..., 3).
    """

    @staticmethod
    def forward(ctx, p: torch.Tensor) -> torch.Tensor:
        t = 2.0 * p - 1.0
        a = F.relu(-t)
        b = F.relu(t)
        a2 = a * a
        b2 = b * b
        n1 = (0.5 - t) - 1.5 * a2 + 0.5 * b2
        n2 = (0.5 + t) + 0.5 * a2 - 1.5 * b2
        u = torch.stack((a2, n1, n2, b2), dim=-1)  # (..., 3, 4)
        out = (u[..., 0, :, None, None] * u[..., 1, None, :, None] * u[..., 2, None, None, :]).flatten(-3)
        ctx.save_for_backward(p)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (p,) = ctx.saved_tensors
        t = 2.0 * p - 1.0
        a = F.relu(-t)
        b = F.relu(t)
        a2 = a * a
        b2 = b * b
        n1 = (0.5 - t) - 1.5 * a2 + 0.5 * b2
        n2 = (0.5 + t) + 0.5 * a2 - 1.5 * b2
        u = torch.stack((a2, n1, n2, b2), dim=-1)  # (..., 3, 4)
        bx, by, bz = u[..., 0, :], u[..., 1, :], u[..., 2, :]

        g = grad_out.reshape(*p.shape[:-1], 4, 4, 4)
        gz = (g * bz[..., None, None, :]).sum(dim=-1)
        d_bx = (gz * by[..., None, :]).sum(dim=-1)
        d_by = (gz * bx[..., :, None]).sum(dim=-2)
        bxy = bx[..., :, None] * by[..., None, :]
        d_bz = (g * bxy[..., None]).sum(dim=(-3, -2))
        d_b = torch.stack((d_bx, d_by, d_bz), dim=-2)  # (..., 3, 4)

        d_p = (
            d_b[..., 0] * (-4.0 * a)
            + d_b[..., 1] * (-2.0 + 6.0 * a + 2.0 * b)
            + d_b[..., 2] * (2.0 - 2.0 * a - 6.0 * b)
            + d_b[..., 3] * (4.0 * b)
        )
        return d_p


def bernstein_3d_fine(p: torch.Tensor) -> torch.Tensor:
    """3D tensor-product degree-3 Bernstein basis on 4^3=64 refined octants. p: (..., 3) -> (..., 64)."""
    return _FusedBernstein3DFine.apply(p)


def bspline_3d_fine(p: torch.Tensor) -> torch.Tensor:
    """Branchless fused C^1 compact h-refined octree quadratic B-spline basis (knots [0,0,0,0.5,1,1,1]).

    Exact piecewise quadratic Bernstein on [0, 0.5] and [0.5, 1]: non-negative, exact
    partition of unity, C^1 smooth, and strictly zero on distant octants (<= 27/64 active).
    p: (..., 3) -> (..., 64).
    """
    return _FusedBSpline3DFine.apply(p)


def bernstein_3d_deg4(p: torch.Tensor) -> torch.Tensor:
    """3D tensor-product degree-4 Bernstein basis on 5^3=125 ultra-fine cells. p: (..., 3) -> (..., 125)."""
    om = 1.0 - p
    om2 = om * om
    p2 = p * p
    b = torch.stack(
        (om2 * om2, 4.0 * p * om2 * om, 6.0 * p2 * om2, 4.0 * p2 * p * om, p2 * p2),
        dim=-1,
    )  # (..., 3, 5)
    return (b[..., 0, :, None, None] * b[..., 1, None, :, None] * b[..., 2, None, None, :]).flatten(-3)


def _barnes_hut_query_tree(tree: torch.Tensor) -> torch.Tensor:
    """Build shifted query-group states T_qry[q] from level tree T[b] of length K >= 1.

    tree: (K, ...) -> returns T_qry of shape (K + 1, ...):
      q = 0, 1           -> 0
      q >= 2 even        -> tree[q - 2]
      q >= 3 odd         -> tree[q - 2] + tree[q - 3]
    """
    k = tree.shape[0]
    out = tree.new_zeros((k + 1, *tree.shape[1:]))
    if k >= 2:
        # q = 2..k maps to tree[0..k-2]
        out[2:] = tree[:k - 1]
    if k >= 3:
        # Odd q = 3, 5, 7, ... <= k additionally adds tree[q - 3] = tree[0, 2, 4, ...]
        out[3::2] = out[3::2] + tree[0:k - 2:2]
    return out


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(orig)


class OctreeRefinedBasisMixer(nn.Module):
    """Pure Deposit -> Upward Coarsen -> Single Multi-Resolution Query 4D Octree layer."""

    def __init__(
        self,
        d_model: int = 384,
        n_charts: int = 8,
        *,
        fine_start_level: int = 3,
        ultra_start_level: int | None = None,
        spatial_basis: str = 'bspline',
        max_level_buckets: int = 16,
        ood_gate_decay: float = 0.25,
        mass_floor: float = 1e-3,
        mass_mode: str = 'softplus',
        use_fused: bool = True,
        use_triton: bool = True,
    ):
        super().__init__()
        if d_model % n_charts != 0:
            raise ValueError('d_model must be divisible by n_charts')
        if fine_start_level < 1:
            raise ValueError('fine_start_level must be >= 1')
        if ultra_start_level is not None and ultra_start_level <= fine_start_level:
            raise ValueError('ultra_start_level must exceed fine_start_level')
        if spatial_basis not in ('bernstein', 'bspline'):
            raise ValueError("spatial_basis must be 'bernstein' or 'bspline'")
        if mass_mode not in ('softplus', 'exp'):
            raise ValueError("mass_mode must be 'softplus' or 'exp'")
        self.d_model = d_model
        self.n_charts = n_charts
        self.d_chart = d_model // n_charts
        self.fine_start_level = fine_start_level
        self.ultra_start_level = ultra_start_level
        self.spatial_basis = spatial_basis
        self.max_level_buckets = max_level_buckets
        self.ood_gate_decay = float(ood_gate_decay)
        self.mass_floor = float(mass_floor)
        self.mass_mode = mass_mode
        self.use_fused = use_fused
        self.use_triton = use_triton
        self.track_mass_reg = False
        self._last_mass_reg: torch.Tensor | None = None

        # Single fused projection for values, 3D deposit coords, 3D query coords,
        # positive deposit mass, and per-level scale gates.
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.coord_proj = nn.Linear(d_model, 2 * n_charts * 3, bias=True)
        self.mass_proj = nn.Linear(d_model, n_charts, bias=True)
        self.level_gate_proj = nn.Linear(d_model, n_charts * max_level_buckets, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Learned per-chart, per-level Bayesian prior mass (prevents empty-octant blowup
        # and keeps single-token level-0 spatial Bernstein weights smoothly differentiable).
        self.raw_prior_coarse = nn.Parameter(torch.full((n_charts, max_level_buckets), -1.0))
        self.raw_prior_fine = nn.Parameter(torch.full((n_charts, max_level_buckets), -2.5))
        # Learned residual scale blending fine (4^3=64) refinement on top of coarse (2^3=8).
        self.fine_residual_scale = nn.Parameter(torch.full((n_charts, max_level_buckets), 0.5))
        if ultra_start_level is not None:
            self.raw_prior_ultra = nn.Parameter(torch.full((n_charts, max_level_buckets), -3.5))
            self.ultra_residual_scale = nn.Parameter(torch.full((n_charts, max_level_buckets), 0.35))
        # Per-chart level base weights so all temporal scales start balanced.
        self.level_bias = nn.Parameter(torch.zeros(n_charts, max_level_buckets))

        self._init_weights()

    def _eval_fine_basis(self, p: torch.Tensor) -> torch.Tensor:
        return bspline_3d_fine(p) if self.spatial_basis == 'bspline' else bernstein_3d_fine(p)

    def _eval_dep_mass(self, raw_mass: torch.Tensor) -> torch.Tensor:
        if self.mass_mode == 'exp':
            log_m = 10.0 * torch.tanh(raw_mass.float() * 0.1)
            if self.track_mass_reg and self.training and torch.is_grad_enabled():
                self._last_mass_reg = (log_m + 10.0).mean()
            return torch.exp(log_m)
        return F.softplus(raw_mass.float()) + self.mass_floor

    def _init_weights(self) -> None:
        # Spread initial 3D coordinates cleanly across (0, 1)^3 without saturation.
        nn.init.normal_(self.coord_proj.weight, std=0.02)
        nn.init.zeros_(self.coord_proj.bias)
        nn.init.zeros_(self.mass_proj.weight)
        nn.init.constant_(self.mass_proj.bias, 0.0 if self.mass_mode == 'exp' else 0.5413)
        nn.init.normal_(self.level_gate_proj.weight, std=0.02)
        nn.init.zeros_(self.level_gate_proj.bias)

    def _query_level_matmul(
        self,
        phi_qry_pad: torch.Tensor,
        tree_level: torch.Tensor,
        block_size: int,
        n_orig: int,
        prior_mass: torch.Tensor,
    ) -> torch.Tensor:
        """Query one dyadic level via contiguous block Tensor-Core matmul (zero gather).

        phi_qry_pad: (N_pad, H, M) float/bf16
        tree_level:  (K, H, M, D+1) where K = N_pad // block_size
        Returns:     (n_orig, H, D) mass-normalized readout.
        """
        n_pad, h, m = phi_qry_pad.shape
        k = tree_level.shape[0]
        # Shift query index by +1 (prepend 1 zero row, append block_size - 1 zero rows).
        # Total length = n_pad + block_size = (K + 1) * block_size.
        qry_shifted = F.pad(phi_qry_pad, (0, 0, 0, 0, 1, block_size - 1))
        # (K+1, B, H, M) -> (K+1, H, B, M)
        qry_blocks = qry_shifted.view(k + 1, block_size, h, m).permute(0, 2, 1, 3)
        t_qry = _barnes_hut_query_tree(tree_level)  # (K+1, H, M, D+1)
        # Single batched Tensor-Core GEMM: (K+1, H, B, M) @ (K+1, H, M, D+1) -> (K+1, H, B, D+1)
        raw = torch.matmul(qry_blocks, t_qry)
        # Back to sequence order (K+1, B, H, D+1) -> slice [1 : 1 + n_orig]
        raw = raw.permute(0, 2, 1, 3).reshape((k + 1) * block_size, h, -1)[1:1 + n_orig]
        val = raw[..., :-1].float()
        mass = raw[..., -1:].float()
        return val / (mass + prior_mass[None, :, None])

    def _forward_batched_docs_fused(self, x: torch.Tensor) -> torch.Tensor:
        """True batched chart-major fused Deposit -> Upward Coarsen -> Query for (B, N, d_model)."""
        b, n, d_model = x.shape
        h, dc = self.n_charts, self.d_chart
        bh = b * h
        if n <= 1:
            return self.out_proj(x.new_zeros((b, n, d_model)))

        v = self.v_proj(x).view(b, n, h, dc)
        work_dtype = v.dtype
        coords = self.coord_proj(x).float().view(b, n, 2, h, 3)
        p_both = (
            (1e-4 + (1.0 - 2e-4) * torch.sigmoid(coords))
            .permute(2, 0, 3, 1, 4)
            .reshape(2, bh, n, 3)
            .contiguous()
        )
        dep_mass = (
            self._eval_dep_mass(self.mass_proj(x))
            .transpose(1, 2)
            .reshape(bh, n)
            .contiguous()
        )
        gates_h = (
            torch.sigmoid(
                self.level_gate_proj(x).float().view(b, n, h, self.max_level_buckets) + self.level_bias[None, None]
            )
            .permute(0, 2, 1, 3)
            .reshape(bh, n, self.max_level_buckets)
            .contiguous()
        )

        num_levels = max(1, (n - 1).bit_length())
        n_pad = 1 << num_levels
        pad_n = n_pad - n
        fine_start = min(self.fine_start_level, num_levels)

        v_bh = v.permute(0, 2, 1, 3).reshape(bh, n, dc).float()
        vm = torch.cat((v_bh * dep_mass[..., None], dep_mass[..., None]), dim=-1)
        vm_pad = (F.pad(vm, (0, 0, 0, pad_n)) if pad_n > 0 else vm).to(work_dtype).contiguous()

        prior_c = F.softplus(self.raw_prior_coarse.float()) + 1e-3
        prior_f = F.softplus(self.raw_prior_fine.float()) + 1e-3
        fine_scale = self.fine_residual_scale.float()
        if b > 1:
            prior_c = prior_c.repeat(b, 1)
            prior_f = prior_f.repeat(b, 1)
            fine_scale = fine_scale.repeat(b, 1)

        ultra_start = 0 if self.ultra_start_level is None else self.ultra_start_level
        can_triton = (
            self.use_triton
            and x.is_cuda
            and self.spatial_basis == 'bspline'
            and ultra_start == 0
            and num_levels > fine_start
            and triton_runtime_ready()
        )
        if can_triton:
            acc_bh = triton_bspline_octree(
                vm_pad,
                p_both[0].contiguous(),
                p_both[1].contiguous(),
                gates_h,
                prior_c.contiguous(),
                prior_f.contiguous(),
                fine_scale.contiguous(),
                n,
                fine_start,
                ood_gate_decay=self.ood_gate_decay,
            )  # (B*H, N, dc) fp32
        else:
            phi_c_both = bernstein_3d_coarse(p_both).to(work_dtype)  # (2, B*H, N, 8)
            phi_dep_c_pad = (F.pad(phi_c_both[0], (0, 0, 0, pad_n)) if pad_n > 0 else phi_c_both[0]).contiguous()
            phi_qry_c_s = F.pad(phi_c_both[1], (0, 0, 1, pad_n)).contiguous()

            if num_levels > fine_start:
                phi_f_both = self._eval_fine_basis(p_both).to(work_dtype)  # (2, B*H, N, 64)
                phi_dep_f_pad = (F.pad(phi_f_both[0], (0, 0, 0, pad_n)) if pad_n > 0 else phi_f_both[0]).contiguous()
                phi_qry_f_s = F.pad(phi_f_both[1], (0, 0, 1, pad_n)).contiguous()
            else:
                phi_dep_f_pad = x.new_empty((0,), dtype=work_dtype)
                phi_qry_f_s = x.new_empty((0,), dtype=work_dtype)

            if ultra_start > 0 and num_levels > ultra_start:
                phi_u_both = bernstein_3d_deg4(p_both).to(work_dtype)
                phi_dep_u_pad = (F.pad(phi_u_both[0], (0, 0, 0, pad_n)) if pad_n > 0 else phi_u_both[0]).contiguous()
                phi_qry_u_s = F.pad(phi_u_both[1], (0, 0, 1, pad_n)).contiguous()
                prior_u = F.softplus(self.raw_prior_ultra.float()) + 1e-3
                ultra_scale = self.ultra_residual_scale.float()
                if b > 1:
                    prior_u = prior_u.repeat(b, 1)
                    ultra_scale = ultra_scale.repeat(b, 1)
            else:
                phi_dep_u_pad = None
                phi_qry_u_s = None
                prior_u = None
                ultra_scale = None

            save_raw = (bh * n * (dc + 1) <= 8 * 16384 * 49) or (not self.training)
            acc_bh = fused_barnes_hut_octree(
                vm_pad, phi_dep_c_pad, phi_qry_c_s, phi_dep_f_pad, phi_qry_f_s,
                gates_h, prior_c, prior_f, fine_scale, n, fine_start, save_raw,
                phi_dep_u_pad=phi_dep_u_pad, phi_qry_u_s=phi_qry_u_s,
                prior_u=prior_u, ultra_scale=ultra_scale, ultra_start=ultra_start,
                ood_gate_decay=self.ood_gate_decay,
            )  # (B*H, N, dc) fp32

        t_idx = torch.arange(1, n + 1, device=x.device, dtype=torch.float32)
        inv_sqrt_active = torch.rsqrt(torch.floor(torch.log2(t_idx)).clamp_min(1.0))
        acc = (
            (acc_bh * inv_sqrt_active[None, :, None])
            .view(b, h, n, dc)
            .transpose(1, 2)
            .contiguous()
            .view(b, n, d_model)
        )
        return self.out_proj(acc.to(x.dtype))

    def _forward_single_doc_fused(self, x: torch.Tensor) -> torch.Tensor:
        """Fast chart-major fused Deposit -> Upward Coarsen -> Multi-Resolution Query."""
        return self._forward_batched_docs_fused(x[None])[0]

    def _forward_single_doc(
        self,
        x: torch.Tensor,
        *,
        return_spectral_residual: bool = False,
        spectral_max_queries: int = 256,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Exact single-document Deposit -> Upward Coarsen -> Multi-Resolution Query.

        x: (N, d_model)
        """
        if self.use_fused and not return_spectral_residual:
            return self._forward_single_doc_fused(x), None
        n, d_model = x.shape
        h, dc = self.n_charts, self.d_chart
        if n <= 1:
            out = self.out_proj(x.new_zeros((n, d_model)))
            return out, None

        # 1. Project values, 3D coordinates, deposit mass, and level gates in parallel.
        v = self.v_proj(x).view(n, h, dc)
        coords = self.coord_proj(x).float().view(n, 2, h, 3)
        p_dep = 1e-4 + (1.0 - 2e-4) * torch.sigmoid(coords[:, 0])  # (N, H, 3)
        p_qry = 1e-4 + (1.0 - 2e-4) * torch.sigmoid(coords[:, 1])  # (N, H, 3)
        dep_mass = self._eval_dep_mass(self.mass_proj(x))    # (N, H)
        gates = torch.sigmoid(self.level_gate_proj(x).float().view(n, h, self.max_level_buckets) + self.level_bias[None])

        # Compute smooth 3D Bernstein spatial octree bases (fp32 for exact partition of unity).
        phi_dep_c = bernstein_3d_coarse(p_dep)  # (N, H, 8)
        phi_qry_c = bernstein_3d_coarse(p_qry)  # (N, H, 8)

        # Pad length to exact power of 2 >= N so every dyadic upward merge is exact.
        num_levels = max(1, (n - 1).bit_length())  # e.g. N=8192 -> 13 levels (0..12), N=16384 -> 14 (0..13)
        n_pad = 1 << num_levels
        pad_n = n_pad - n

        # Deposit payload: [m * v, m] so mass-weighted sum stays strictly linear in Deposit.
        vm = torch.cat((v.float() * dep_mass[..., None], dep_mass[..., None]), dim=-1)  # (N, H, dc + 1)
        work_dtype = v.dtype

        if pad_n > 0:
            vm_pad = F.pad(vm, (0, 0, 0, 0, 0, pad_n)).to(work_dtype)
            phi_dep_c_pad = F.pad(phi_dep_c, (0, 0, 0, 0, 0, pad_n)).to(work_dtype)
            phi_qry_c_pad = F.pad(phi_qry_c, (0, 0, 0, 0, 0, pad_n)).to(work_dtype)
        else:
            vm_pad = vm.to(work_dtype)
            phi_dep_c_pad = phi_dep_c.to(work_dtype)
            phi_qry_c_pad = phi_qry_c.to(work_dtype)

        prior_c = F.softplus(self.raw_prior_coarse.float()) + 1e-3  # (H, L_max)
        prior_f = F.softplus(self.raw_prior_fine.float()) + 1e-3    # (H, L_max)
        fine_scale = self.fine_residual_scale.float()               # (H, L_max)

        acc = torch.zeros((n, h, dc), device=x.device, dtype=torch.float32)

        # --- Level 0 (block width = 1): exact algebraic shortcut for 1-token leaves ---
        # Identical to depositing Phi_dep_c ⊗ vm into T[0] and querying with Phi_qry_c,
        # without materializing (N, H, 8, D+1):
        #   Phi_qry_c[t] · (Phi_dep_c[s] ⊗ vm[s]) = <Phi_qry_c[t], Phi_dep_c[s]> · vm[s].
        if num_levels >= 1:
            # Build exact Barnes-Hut level-0 targets:
            # t = 0: none
            # t >= 1 odd  (t+1 even): s1 = t - 1
            # t >= 2 even (t+1 odd):  s1 = t - 1 and s2 = t - 2
            y0_val = torch.zeros((n, h, dc), device=x.device, dtype=torch.float32)
            y0_mass = torch.zeros((n, h, 1), device=x.device, dtype=torch.float32)
            if n >= 2:
                w1 = (phi_qry_c[1:] * phi_dep_c[:-1]).sum(dim=-1, keepdim=True)  # (N-1, H, 1)
                y0_val[1:] = w1 * vm[:-1, :, :-1]
                y0_mass[1:] = w1 * vm[:-1, :, -1:]
            if n >= 3:
                # Even t = 2, 4, 6, ... also include s2 = t - 2
                w2 = (phi_qry_c[2::2] * phi_dep_c[0:n - 2:2]).sum(dim=-1, keepdim=True)
                y0_val[2::2] = y0_val[2::2] + w2 * vm[0:n - 2:2, :, :-1]
                y0_mass[2::2] = y0_mass[2::2] + w2 * vm[0:n - 2:2, :, -1:]
            y0 = y0_val / (y0_mass + prior_c[None, :, 0:1])
            acc = acc + gates[:, :, 0:1] * y0

        # --- Coarse 3D octree (2^3 = 8) Deposit at level 1 (B=2) + Upward Coarsen ---
        fine_start = min(self.fine_start_level, num_levels)
        tree_c = None
        if num_levels >= 2:
            # Deposit directly into level 1 (B=2): (N_pad/2, H, 8, 2) @ (N_pad/2, H, 2, D+1)
            k1 = n_pad // 2
            dep_c1 = phi_dep_c_pad.view(k1, 2, h, 8).permute(0, 2, 3, 1)
            vm_c1 = vm_pad.view(k1, 2, h, dc + 1).permute(0, 2, 1, 3)
            tree_c = torch.matmul(dep_c1, vm_c1)  # (K1, H, 8, dc+1)

        # Prepare fine 3D basis (4^3 = 64) only when sequence reaches fine_start_level.
        tree_f = None
        phi_qry_f_pad = None
        if num_levels > fine_start:
            phi_dep_f = self._eval_fine_basis(p_dep)
            phi_qry_f = self._eval_fine_basis(p_qry)
            if pad_n > 0:
                phi_dep_f_pad = F.pad(phi_dep_f, (0, 0, 0, 0, 0, pad_n)).to(work_dtype)
                phi_qry_f_pad = F.pad(phi_qry_f, (0, 0, 0, 0, 0, pad_n)).to(work_dtype)
            else:
                phi_dep_f_pad = phi_dep_f.to(work_dtype)
                phi_qry_f_pad = phi_qry_f.to(work_dtype)
            bf = 1 << fine_start
            kf = n_pad // bf
            dep_f = phi_dep_f_pad.view(kf, bf, h, 64).permute(0, 2, 3, 1)
            vm_f = vm_pad.view(kf, bf, h, dc + 1).permute(0, 2, 1, 3)
            tree_f = torch.matmul(dep_f, vm_f)  # (N_pad/bf, H, 64, dc+1)

        # Optional 3rd ultra-fine tier (5^3 = 125) on coarse temporal levels ell >= ultra_start_level.
        ultra_start = 0 if self.ultra_start_level is None else self.ultra_start_level
        tree_u = None
        phi_qry_u_pad = None
        prior_u = None
        ultra_scale = None
        if ultra_start > 0 and num_levels > ultra_start:
            phi_dep_u = bernstein_3d_deg4(p_dep)
            phi_qry_u = bernstein_3d_deg4(p_qry)
            if pad_n > 0:
                phi_dep_u_pad = F.pad(phi_dep_u, (0, 0, 0, 0, 0, pad_n)).to(work_dtype)
                phi_qry_u_pad = F.pad(phi_qry_u, (0, 0, 0, 0, 0, pad_n)).to(work_dtype)
            else:
                phi_dep_u_pad = phi_dep_u.to(work_dtype)
                phi_qry_u_pad = phi_qry_u.to(work_dtype)
            bu = 1 << ultra_start
            ku = n_pad // bu
            dep_u = phi_dep_u_pad.view(ku, bu, h, 125).permute(0, 2, 3, 1)
            vm_u = vm_pad.view(ku, bu, h, dc + 1).permute(0, 2, 1, 3)
            tree_u = torch.matmul(dep_u, vm_u)
            prior_u = F.softplus(self.raw_prior_ultra.float()) + 1e-3
            ultra_scale = self.ultra_residual_scale.float()

        spectral_diffs = []
        sample_idx = None
        if return_spectral_residual and num_levels > fine_start:
            step = max(1, n // spectral_max_queries)
            sample_idx = torch.arange(0, n, step, device=x.device)[:spectral_max_queries]

        # Sweep upward through levels 1 .. num_levels - 1:
        for ell in range(1, num_levels):
            b_size = 1 << ell
            bucket = min(ell, self.max_level_buckets - 1)
            y_c = self._query_level_matmul(phi_qry_c_pad, tree_c, b_size, n, prior_c[:, bucket])
            if ell >= fine_start and tree_f is not None:
                y_f = self._query_level_matmul(phi_qry_f_pad, tree_f, b_size, n, prior_f[:, bucket])
                diff = y_f - y_c
                y_ell = y_c + fine_scale[None, :, bucket:bucket + 1] * diff
                if ultra_start > 0 and ell >= ultra_start and tree_u is not None:
                    y_u = self._query_level_matmul(phi_qry_u_pad, tree_u, b_size, n, prior_u[:, bucket])
                    y_ell = y_ell + ultra_scale[None, :, bucket:bucket + 1] * (y_u - y_f)
                if sample_idx is not None:
                    spectral_diffs.append(diff[sample_idx].reshape(len(sample_idx), d_model))
            else:
                y_ell = y_c

            ood_sc = (
                (self.ood_gate_decay ** (ell - self.max_level_buckets + 1))
                if (ell >= self.max_level_buckets and self.ood_gate_decay != 1.0)
                else 1.0
            )
            if ood_sc != 0.0:
                acc = acc + (gates[:, :, bucket:bucket + 1] * ood_sc) * y_ell

            if ell + 1 < num_levels:
                tree_c = tree_c[0::2] + tree_c[1::2]
                if ell >= fine_start and tree_f is not None:
                    tree_f = tree_f[0::2] + tree_f[1::2]
                if ultra_start > 0 and ell >= ultra_start and tree_u is not None:
                    tree_u = tree_u[0::2] + tree_u[1::2]

        # Normalize strictly by each token's OWN causal active level count floor(log2(t + 1)),
        # NEVER by document length N -> guarantees bit-for-bit prefix causality & length invariance!
        t_idx = torch.arange(1, n + 1, device=x.device, dtype=torch.float32)
        active_levels = torch.floor(torch.log2(t_idx)).clamp_min(1.0)
        out = self.out_proj((acc / active_levels.sqrt()[:, None, None]).reshape(n, d_model).to(x.dtype))

        spec_tensor = None
        if spectral_diffs:
            # Select 4 evenly spaced fine-octree levels so SpectralHingeLoss always sees a
            # canonical 4-mode residual tensor [4, N_sample, d_model] regardless of seq_len.
            m = len(spectral_diffs)
            if m >= 4:
                picks = [int(round(i * (m - 1) / 3.0)) for i in range(4)]
                spec_tensor = torch.stack([spectral_diffs[i] for i in picks], dim=0)
            else:
                spec_tensor = torch.stack(spectral_diffs, dim=0)
        return out, spec_tensor

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        sequence_ids: torch.Tensor | None = None,
        *,
        return_spectral_residual: bool = False,
        spectral_max_queries: int = 256,
        single_doc_verified: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Process (B, S, d_model) with exact per-document isolation."""
        b, s, d = x.shape
        if single_doc_verified:
            all_valid = True
            single_doc = True
        else:
            all_valid = attention_mask is None or bool(attention_mask.all().item())
            single_doc = sequence_ids is None or bool((sequence_ids[:, :1] == sequence_ids).all().item())

        spec_collect = []
        if all_valid and single_doc:
            if self.use_fused and not return_spectral_residual:
                return self._forward_batched_docs_fused(x), None
            rows = []
            for r in range(b):
                y_r, sp_r = self._forward_single_doc(
                    x[r],
                    return_spectral_residual=return_spectral_residual,
                    spectral_max_queries=spectral_max_queries,
                )
                rows.append(y_r)
                if sp_r is not None:
                    spec_collect.append(sp_r)
            out = torch.stack(rows, dim=0)
        else:
            mask = torch.ones((b, s), device=x.device, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
            dummy_ids = torch.zeros((b, s), device=x.device, dtype=torch.long)
            groups = packed_sequence_groups(dummy_ids, sequence_ids)
            rows = []
            for r in range(b):
                r_mask = mask[r]
                r_grp = groups[r]
                change = torch.ones(s, device=x.device, dtype=torch.bool)
                if s > 1:
                    change[1:] = (r_grp[1:] != r_grp[:-1]) | (r_mask[1:] != r_mask[:-1])
                starts = change.nonzero(as_tuple=False).squeeze(-1).tolist()
                starts.append(s)
                segs = []
                for a, c in zip(starts[:-1], starts[1:]):
                    if bool(r_mask[a].item()):
                        y_seg, sp_seg = self._forward_single_doc(
                            x[r, a:c],
                            return_spectral_residual=return_spectral_residual,
                            spectral_max_queries=spectral_max_queries,
                        )
                        segs.append(y_seg)
                        if sp_seg is not None and (c - a) >= (1 << (self.fine_start_level + 1)):
                            spec_collect.append(sp_seg)
                    else:
                        segs.append(x.new_zeros((c - a, d)))
                rows.append(torch.cat(segs, dim=0))
            out = torch.stack(rows, dim=0)

        if not spec_collect:
            return out, None
        # Concatenate sampled queries across documents/batch rows (only matching mode-0 counts).
        target_m = spec_collect[0].shape[0]
        matching = [t for t in spec_collect if t.shape[0] == target_m]
        spec = torch.cat(matching, dim=1)
        if spec.shape[1] > spectral_max_queries:
            spec = spec[:, :spectral_max_queries]
        return out, spec


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(u) * v)


class ORBNv2Block(nn.Module):
    def __init__(
        self,
        d_model: int = 384,
        n_charts: int = 8,
        d_ff: int = 1024,
        *,
        fine_start_level: int = 3,
        ultra_start_level: int | None = None,
        spatial_basis: str = 'bspline',
        max_level_buckets: int = 16,
        ood_gate_decay: float = 0.25,
        mass_floor: float = 1e-3,
        mass_mode: str = 'softplus',
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = OctreeRefinedBasisMixer(
            d_model,
            n_charts,
            fine_start_level=fine_start_level,
            ultra_start_level=ultra_start_level,
            spatial_basis=spatial_basis,
            max_level_buckets=max_level_buckets,
            ood_gate_decay=ood_gate_decay,
            mass_floor=mass_floor,
            mass_mode=mass_mode,
        )
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)
        # Optional parameter-free smooth leaky spectral hinge (lazily created only if spectral_weight > 0
        # so the core ORBN v2 package stays 100% standalone with zero external module requirements).
        self._spectral_hinge = None

    @property
    def spectral_hinge(self):
        if self._spectral_hinge is None:
            from .spectral import SpectralHingeLoss
            self._spectral_hinge = SpectralHingeLoss(taus=(0.35, 0.12, 0.04))
        return self._spectral_hinge

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        sequence_ids: torch.Tensor | None = None,
        *,
        return_spectral_residual: bool = False,
        spectral_max_queries: int = 256,
        single_doc_verified: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        mix_out, spec_res = self.mixer(
            self.norm1(x),
            attention_mask=attention_mask,
            sequence_ids=sequence_ids,
            return_spectral_residual=return_spectral_residual,
            spectral_max_queries=spectral_max_queries,
            single_doc_verified=single_doc_verified,
        )
        x = x + mix_out
        x = x + self.ffn(self.norm2(x))
        return x, spec_res


class ORBNv2_LM(nn.Module):
    @classmethod
    def from_config(cls, config: ORBNv2Config) -> 'ORBNv2_LM':
        model = cls(
            vocab_size=config.vocab_size,
            n_layers=config.n_layers,
            d_model=config.d_model,
            n_charts=config.n_charts,
            d_ff=config.d_ff,
            fine_start_level=config.fine_start_level,
            ultra_start_level=config.ultra_start_level,
            spatial_basis=config.spatial_basis,
            max_level_buckets=config.max_level_buckets,
            ood_gate_decay=config.ood_gate_decay,
            mass_floor=config.mass_floor,
            mass_mode=config.mass_mode,
            checkpoint_blocks=config.checkpoint_blocks,
        )
        for blk in model.blocks:
            blk.mixer.use_fused = config.use_fused
            blk.mixer.use_triton = config.use_triton
        return model

    def __init__(
        self,
        vocab_size: int = 50257,
        *,
        n_layers: int = 4,
        d_model: int = 384,
        n_charts: int = 8,
        d_ff: int = 1024,
        fine_start_level: int | tuple[int, ...] | list[int] = 3,
        ultra_start_level: int | None | tuple[int | None, ...] | list[int | None] = None,
        spatial_basis: str = 'bspline',
        max_level_buckets: int = 16,
        ood_gate_decay: float = 0.25,
        mass_floor: float = 1e-3,
        mass_mode: str = 'softplus',
        checkpoint_blocks: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_charts = n_charts
        self.d_ff = d_ff
        self.checkpoint_blocks = checkpoint_blocks

        fine_levels = _resolve_per_layer(fine_start_level, n_layers, 'fine_start_level')
        ultra_levels = _resolve_per_layer(ultra_start_level, n_layers, 'ultra_start_level')

        self.embedding = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embedding.weight, std=d_model ** -0.5)
        self.blocks = nn.ModuleList([
            ORBNv2Block(
                d_model=d_model,
                n_charts=n_charts,
                d_ff=d_ff,
                fine_start_level=fine_levels[i],
                ultra_start_level=ultra_levels[i],
                spatial_basis=spatial_basis,
                max_level_buckets=max_level_buckets,
                ood_gate_decay=ood_gate_decay,
                mass_floor=mass_floor,
                mass_mode=mass_mode,
            )
            for i in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

        # Scale residual output projections by 1/sqrt(2*L) for clean deep initialization.
        scale = (2.0 * n_layers) ** -0.5
        with torch.no_grad():
            for blk in self.blocks:
                blk.mixer.out_proj.weight.mul_(scale)
                blk.ffn.w3.weight.mul_(scale)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        sequence_ids: torch.Tensor | None = None,
        *,
        mixed: bool = True,
        return_spectral_residuals: bool = False,
        spectral_max_queries: int = 256,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor | None]]:
        if input_ids.ndim == 1:
            input_ids = input_ids[None]
            if attention_mask is not None:
                attention_mask = attention_mask[None]
            if sequence_ids is not None:
                sequence_ids = sequence_ids[None]
        # Check single-doc validity ONCE for the entire stack (avoids 2*L GPU->CPU syncs!).
        all_valid = attention_mask is None or bool(attention_mask.all().item())
        single_doc = sequence_ids is None or bool((sequence_ids[:, :1] == sequence_ids).all().item())
        single_doc_verified = all_valid and single_doc
        residuals: list[torch.Tensor | None] = []
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed and input_ids.is_cuda):
            x = self.embedding(input_ids)
            for blk in self.blocks:
                if self.checkpoint_blocks and self.training and torch.is_grad_enabled() and not return_spectral_residuals:
                    def _run(h_in, b=blk):
                        y, _ = b(
                            h_in, attention_mask=attention_mask, sequence_ids=sequence_ids,
                            return_spectral_residual=False, single_doc_verified=single_doc_verified,
                        )
                        return y
                    x = checkpoint(_run, x, use_reentrant=False)
                    residuals.append(None)
                elif self.checkpoint_blocks and self.training and torch.is_grad_enabled():
                    def _run_spec(h_in, b=blk):
                        y, sp = b(
                            h_in,
                            attention_mask=attention_mask,
                            sequence_ids=sequence_ids,
                            return_spectral_residual=True,
                            spectral_max_queries=spectral_max_queries,
                            single_doc_verified=single_doc_verified,
                        )
                        if sp is None:
                            sp = y.new_zeros((0,))
                        return y, sp
                    x, sp = checkpoint(_run_spec, x, use_reentrant=False)
                    residuals.append(None if sp.numel() == 0 else sp)
                else:
                    x, sp = blk(
                        x,
                        attention_mask=attention_mask,
                        sequence_ids=sequence_ids,
                        return_spectral_residual=return_spectral_residuals,
                        spectral_max_queries=spectral_max_queries,
                        single_doc_verified=single_doc_verified,
                    )
                    residuals.append(sp)
            x = self.norm_f(x)
        if return_spectral_residuals:
            return x, residuals
        return x

    def set_mass_reg_tracking(self, enabled: bool) -> None:
        for blk in self.blocks:
            blk.mixer.track_mass_reg = enabled
            if not enabled:
                blk.mixer._last_mass_reg = None

    def pop_mass_sparsity_loss(self) -> torch.Tensor:
        vals = []
        for blk in self.blocks:
            if blk.mixer._last_mass_reg is not None:
                vals.append(blk.mixer._last_mass_reg)
                blk.mixer._last_mass_reg = None
        if not vals:
            return self.embedding.weight.new_zeros((), dtype=torch.float32)
        return torch.stack(vals).mean()

    def chunked_nll(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        sequence_ids: torch.Tensor | None = None,
        *,
        mixed: bool = True,
        ce_chunk_size: int = 256,
        spectral_weight: float = 0.0,
        spectral_max_queries: int = 256,
    ) -> tuple[torch.Tensor, dict]:
        if input_ids.ndim == 1:
            input_ids = input_ids[None]
            if attention_mask is not None:
                attention_mask = attention_mask[None]
            if sequence_ids is not None:
                sequence_ids = sequence_ids[None]
        mask = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        adjacent = prediction_mask(input_ids, mask, sequence_ids)
        positions = torch.arange(input_ids.numel(), device=input_ids.device).reshape_as(input_ids)
        queries = positions[..., :-1][adjacent]
        targets = input_ids[..., 1:][adjacent]
        if not len(queries):
            raise ValueError('batch has no valid next-token targets')

        want_spec = spectral_weight > 0.0
        if want_spec:
            hidden, residuals = self.forward_hidden(
                input_ids,
                attention_mask=mask,
                sequence_ids=sequence_ids,
                mixed=mixed,
                return_spectral_residuals=True,
                spectral_max_queries=spectral_max_queries,
            )
        else:
            hidden = self.forward_hidden(
                input_ids,
                attention_mask=mask,
                sequence_ids=sequence_ids,
                mixed=mixed,
                return_spectral_residuals=False,
            )
            residuals = []

        flat_h = hidden.reshape(-1, self.d_model)
        parts = []
        for start in range(0, len(queries), ce_chunk_size):
            q = queries[start:start + ce_chunk_size]
            t = targets[start:start + ce_chunk_size]

            def _ce(h_slice, t_slice):
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed and h_slice.is_cuda):
                    logits = self.lm_head(h_slice)
                return F.cross_entropy(logits.float(), t_slice, reduction='mean')

            val = (
                checkpoint(_ce, flat_h[q], t, use_reentrant=False)
                if (self.training and torch.is_grad_enabled())
                else _ce(flat_h[q], t)
            )
            parts.append(val * len(q))
        nll = torch.stack(parts).sum() / len(queries)

        spec_loss = nll.new_zeros(())
        spec_price = nll.new_zeros(())
        if want_spec:
            s_losses, s_prices, s_fines, s_viols = [], [], [], []
            for blk, res in zip(self.blocks, residuals):
                if res is not None and res.ndim == 3 and res.shape[0] >= 2 and res.shape[1] >= 4:
                    m_modes, q_cnt, _ = res.shape
                    # Per-chart 3-party tensor [H, M, Q, d_chart] with attached RMS normalization
                    # so average singular value is 1.0 (pure scale-invariant rank geometry;
                    # optimizer cannot cheat by shrinking fine-octree amplitude to zero).
                    r_chart = res.float().view(m_modes, q_cnt, self.n_charts, self.d_model // self.n_charts)
                    r_chart = r_chart.permute(2, 0, 1, 3).contiguous()
                    chart_rms = r_chart.square().mean(dim=(-3, -2, -1), keepdim=True).add(1e-8).sqrt()
                    r_norm = r_chart / (chart_rms * math.sqrt(float(m_modes * q_cnt)))
                    audit = blk.spectral_hinge(r_norm)
                    s_losses.append(audit['loss'].mean())
                    s_prices.append(audit['price'].detach().mean())
                    s_fines.append(audit['fine_price'].detach().mean())
                    s_viols.append(audit['violation'].detach().mean())
            if s_losses:
                spec_loss = torch.stack(s_losses).mean()
                spec_price = torch.stack(s_prices).mean()
                spec_fine = torch.stack(s_fines).mean()
                spec_viol = torch.stack(s_viols).mean()
            else:
                spec_fine = nll.new_zeros(())
                spec_viol = nll.new_zeros(())
        else:
            spec_fine = nll.new_zeros(())
            spec_viol = nll.new_zeros(())

        total = nll + spectral_weight * spec_loss
        return total, dict(
            loss=total.detach(),
            nll=nll.detach(),
            spectral_loss=spec_loss.detach(),
            spectral_price=spec_price.detach(),
            spectral_fine_price=spec_fine.detach(),
            spectral_violation=spec_viol.detach(),
            targets=len(queries),
        )
