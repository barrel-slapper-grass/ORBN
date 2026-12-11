"""O(log N) streaming autoregressive inference (prefill + decode_step) for ORBN v2.

Uses a fixed 4-slot ring buffer per dyadic temporal level (L_cache = 20 covers up to
1,048,576 tokens in ~31 MB total fp32 across 4 layers) with:
  1. Query-first strict causality (2 batched Tensor-Core GEMMs across all active levels).
  2. Branchless path-specific accumulator deposit into ring[ell, cur_ell & 3].
  3. Bit-for-bit exact mathematical equivalence to full parallel forward_hidden.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F

from .fused_octree import _normalize_fwd, _query_level_raw
from .model import (
    ORBNv2_LM,
    OctreeRefinedBasisMixer,
    bernstein_3d_coarse,
    bernstein_3d_deg4,
    bernstein_3d_fine,
)


def _ood_level_scale(ell: int, l_max: int, decay: float) -> float:
    return (decay ** (ell - l_max + 1)) if (ell >= l_max and decay != 1.0) else 1.0


def _ood_level_scales_tensor(levels: torch.Tensor, l_max: int, decay: float) -> torch.Tensor:
    if decay == 1.0:
        return torch.ones(levels.shape, device=levels.device, dtype=torch.float32)
    exp_k = (levels - (l_max - 1)).clamp_min(0)
    if decay == 0.0:
        return (exp_k == 0).to(torch.float32)
    return torch.pow(torch.full_like(exp_k, decay, dtype=torch.float32), exp_k.to(torch.float32))


@dataclass
class OctreeLayerCache:
    """Per-layer 4-slot ring buffer for exact O(log N) Barnes-Hut streaming decode."""
    ring_c: torch.Tensor              # (L_cache, 4, H, 8, dp1)
    ring_f: torch.Tensor              # (L_cache - fine_start, 4, H, 64, rf + 1)
    shifts_c: torch.Tensor            # (L_cache,) int64
    masks_c: torch.Tensor             # (L_cache,) int64: (1 << ell) - 1
    level_idx_c: torch.Tensor         # (L_cache,) int64
    level_idx_f: torch.Tensor         # (L_cache - fine_start,) int64
    fine_start: int
    length: int
    ring_u: torch.Tensor | None = None        # (L_cache - ultra_start, 4, H, 125, dp1)
    level_idx_u: torch.Tensor | None = None   # (L_cache - ultra_start,) int64
    ultra_start: int | None = None
    fine_proj_u: torch.Tensor | None = None   # Optional (H, d_chart, r) orthonormal subspace basis
    fine_proj_u_t: torch.Tensor | None = None # Optional (H, r, d_chart) transpose cache

    def memory_bytes(self) -> int:
        total = self.ring_c.numel() * self.ring_c.element_size() + self.ring_f.numel() * self.ring_f.element_size()
        if self.ring_u is not None:
            total += self.ring_u.numel() * self.ring_u.element_size()
        return total


@dataclass
class ORBNv2GenerationCache:
    layers: list[OctreeLayerCache]
    max_cache_levels: int

    @property
    def length(self) -> int:
        return self.layers[0].length if self.layers else 0

    def memory_mb(self) -> float:
        return sum(layer.memory_bytes() for layer in self.layers) / 1e6


def _alloc_layer_cache(
    mixer: OctreeRefinedBasisMixer,
    device: torch.device,
    *,
    max_cache_levels: int = 20,
    cache_dtype: torch.dtype = torch.float32,
    fine_proj_u: torch.Tensor | None = None,
) -> OctreeLayerCache:
    h, dp1 = mixer.n_charts, mixer.d_chart + 1
    fs = mixer.fine_start_level
    us = mixer.ultra_start_level
    if max_cache_levels <= fs:
        raise ValueError(f'max_cache_levels ({max_cache_levels}) must exceed fine_start_level ({fs})')
    if us is not None and max_cache_levels <= us:
        raise ValueError(f'max_cache_levels ({max_cache_levels}) must exceed ultra_start_level ({us})')

    u_mat = None
    u_t = None
    rfp1 = dp1
    if fine_proj_u is not None:
        if fine_proj_u.ndim != 3 or fine_proj_u.shape[0] != h or fine_proj_u.shape[1] != mixer.d_chart:
            raise ValueError(f'fine_proj_u must have shape ({h}, {mixer.d_chart}, r), got {tuple(fine_proj_u.shape)}')
        u_mat = fine_proj_u.to(device=device, dtype=torch.float32).contiguous()
        u_t = u_mat.transpose(-1, -2).contiguous()
        rfp1 = u_mat.shape[-1] + 1

    ring_c = torch.zeros((max_cache_levels, 4, h, 8, dp1), device=device, dtype=cache_dtype)
    ring_f = torch.zeros((max_cache_levels - fs, 4, h, 64, rfp1), device=device, dtype=cache_dtype)
    shifts_c = torch.arange(max_cache_levels, device=device, dtype=torch.long)
    masks_c = (1 << shifts_c) - 1
    level_idx_c = torch.arange(max_cache_levels, device=device, dtype=torch.long)
    level_idx_f = torch.arange(max_cache_levels - fs, device=device, dtype=torch.long)
    ring_u = None
    level_idx_u = None
    if us is not None:
        ring_u = torch.zeros((max_cache_levels - us, 4, h, 125, dp1), device=device, dtype=cache_dtype)
        level_idx_u = torch.arange(max_cache_levels - us, device=device, dtype=torch.long)
    return OctreeLayerCache(
        ring_c=ring_c,
        ring_f=ring_f,
        shifts_c=shifts_c,
        masks_c=masks_c,
        level_idx_c=level_idx_c,
        level_idx_f=level_idx_f,
        fine_start=fs,
        length=0,
        ring_u=ring_u,
        level_idx_u=level_idx_u,
        ultra_start=us,
        fine_proj_u=u_mat,
        fine_proj_u_t=u_t,
    )


def _parallel_compressed_forward(
    mixer: OctreeRefinedBasisMixer,
    x: torch.Tensor,
    v: torch.Tensor,
    coords: torch.Tensor,
    dep_mass: torch.Tensor,
    vm: torch.Tensor,
    vm_pad: torch.Tensor,
    vm_f_pad: torch.Tensor,
    phi_dep_c: torch.Tensor,
    phi_c_pad: torch.Tensor,
    phi_f_pad: torch.Tensor,
    u_mat: torch.Tensor,
    u_t: torch.Tensor,
    n: int,
    n_pad: int,
    pad_n: int,
) -> torch.Tensor:
    """Exact parallel forward matching compressed ring_f (64 x (r + 1)) prefill & decode."""
    h, dc = mixer.n_charts, mixer.d_chart
    d_model = mixer.d_model
    if n <= 1:
        return mixer.out_proj(x.new_zeros((n, d_model)))

    num_levels = max(1, (n - 1).bit_length())
    n_pad_loc = 1 << num_levels
    pad_loc = n_pad_loc - n
    fs = min(mixer.fine_start_level, num_levels)
    us = mixer.ultra_start_level
    has_u = (us is not None) and (num_levels > us)
    l_max = mixer.max_level_buckets
    rfp1 = u_mat.shape[-1] + 1

    p_qry = (1e-4 + (1.0 - 2e-4) * torch.sigmoid(coords[:, 1])).transpose(0, 1).contiguous()  # (H, N, 3)
    gates_h = torch.sigmoid(
        mixer.level_gate_proj(x).float().view(n, h, l_max) + mixer.level_bias[None]
    ).transpose(0, 1).contiguous()
    prior_c = F.softplus(mixer.raw_prior_coarse.float()) + 1e-3
    prior_f = F.softplus(mixer.raw_prior_fine.float()) + 1e-3
    fine_scale = mixer.fine_residual_scale.float()

    phi_qry_c = bernstein_3d_coarse(p_qry)
    phi_qry_c_s = F.pad(phi_qry_c, (0, 0, 1, pad_loc)).contiguous()
    vm_loc = vm_pad[:, :n_pad_loc]
    phi_c_loc = phi_c_pad[:, :n_pad_loc]

    acc = torch.zeros((h, n, dc), device=x.device, dtype=torch.float32)

    # Level 0 (B = 1)
    if num_levels >= 1 and n >= 2:
        y0_val = torch.zeros((h, n, dc), device=x.device, dtype=torch.float32)
        y0_mass = torch.zeros((h, n, 1), device=x.device, dtype=torch.float32)
        w1 = (phi_qry_c[:, 1:] * phi_dep_c[:, :-1]).sum(dim=-1, keepdim=True)
        y0_val[:, 1:] = w1 * vm[:, :-1, :-1]
        y0_mass[:, 1:] = w1 * vm[:, :-1, -1:]
        if n >= 3:
            w2 = (phi_qry_c[:, 2::2] * phi_dep_c[:, 0:n - 2:2]).sum(dim=-1, keepdim=True)
            y0_val[:, 2::2].add_(w2 * vm[:, 0:n - 2:2, :-1])
            y0_mass[:, 2::2].add_(w2 * vm[:, 0:n - 2:2, -1:])
        y0 = y0_val / (y0_mass + prior_c[:, 0:1, None])
        acc.addcmul_(gates_h[:, :, 0:1], y0)

    tree_c = None
    if num_levels >= 2:
        k1 = n_pad_loc // 2
        tree_c = torch.matmul(
            phi_c_loc.view(h, k1, 2, 8).transpose(-1, -2),
            vm_loc.view(h, k1, 2, dc + 1),
        )

    tree_f = None
    phi_qry_f_s = None
    if num_levels > fs:
        phi_qry_f = mixer._eval_fine_basis(p_qry)
        phi_qry_f_s = F.pad(phi_qry_f, (0, 0, 1, pad_loc)).contiguous()
        bf = 1 << fs
        kf = n_pad_loc // bf
        tree_f = torch.matmul(
            phi_f_pad[:, :n_pad_loc].view(h, kf, bf, 64).transpose(-1, -2),
            vm_f_pad[:, :n_pad_loc].view(h, kf, bf, rfp1),
        )

    tree_u = None
    phi_qry_u_s = None
    prior_u = None
    ultra_scale = None
    if has_u:
        p_dep = (1e-4 + (1.0 - 2e-4) * torch.sigmoid(coords[:, 0])).transpose(0, 1).contiguous()
        phi_dep_u = bernstein_3d_deg4(p_dep)
        phi_qry_u = bernstein_3d_deg4(p_qry)
        phi_u_loc = F.pad(phi_dep_u, (0, 0, 0, pad_loc)) if pad_loc > 0 else phi_dep_u
        phi_qry_u_s = F.pad(phi_qry_u, (0, 0, 1, pad_loc)).contiguous()
        bu = 1 << us
        ku = n_pad_loc // bu
        tree_u = torch.matmul(
            phi_u_loc.view(h, ku, bu, 125).transpose(-1, -2),
            vm_loc.view(h, ku, bu, dc + 1),
        )
        prior_u = F.softplus(mixer.raw_prior_ultra.float()) + 1e-3
        ultra_scale = mixer.ultra_residual_scale.float()

    for ell in range(1, num_levels):
        b_size = 1 << ell
        start = 2 * b_size - 1
        bucket = min(ell, l_max - 1)
        if start < n:
            raw_c, _ = _query_level_raw(phi_qry_c_s, tree_c, b_size, n, n_pad_loc)
            y_c, _ = _normalize_fwd(raw_c, prior_c[:, bucket])  # (H, L_act, dc)
            if tree_f is not None and ell >= fs:
                raw_f, _ = _query_level_raw(phi_qry_f_s, tree_f, b_size, n, n_pad_loc)
                y_f_r, _ = _normalize_fwd(raw_f, prior_f[:, bucket])  # (H, L_act, r)
                y_c_r = torch.matmul(y_c, u_mat)                      # (H, L_act, r)
                diff_f = torch.matmul(y_f_r - y_c_r, u_t)             # (H, L_act, dc)
                fsc = fine_scale[:, bucket:bucket + 1, None]
                y_ell = y_c + fsc * diff_f
                if tree_u is not None and ell >= us:
                    raw_u, _ = _query_level_raw(phi_qry_u_s, tree_u, b_size, n, n_pad_loc)
                    y_u, _ = _normalize_fwd(raw_u, prior_u[:, bucket])
                    usc = ultra_scale[:, bucket:bucket + 1, None]
                    y_ell = y_ell + usc * (y_u - (y_c + diff_f))
            else:
                y_ell = y_c
            ood_sc = _ood_level_scale(ell, l_max, mixer.ood_gate_decay)
            if ood_sc != 0.0:
                acc[:, start:n].addcmul_(gates_h[:, start:n, bucket:bucket + 1], y_ell, value=ood_sc)

        if ell + 1 < num_levels:
            tree_c = tree_c[:, 0::2] + tree_c[:, 1::2]
            if tree_f is not None and ell >= fs:
                tree_f = tree_f[:, 0::2] + tree_f[:, 1::2]
            if tree_u is not None and ell >= us:
                tree_u = tree_u[:, 0::2] + tree_u[:, 1::2]

    t_idx = torch.arange(1, n + 1, device=x.device, dtype=torch.float32)
    inv_sqrt_active = torch.rsqrt(torch.floor(torch.log2(t_idx)).clamp_min(1.0))
    out_h = (acc * inv_sqrt_active[None, :, None]).transpose(0, 1).contiguous().view(n, d_model)
    return mixer.out_proj(out_h.to(x.dtype))


@torch.inference_mode()
def prefill_mixer(
    mixer: OctreeRefinedBasisMixer,
    x: torch.Tensor,
    *,
    max_cache_levels: int = 20,
    cache_dtype: torch.dtype = torch.float32,
    fine_proj_u: torch.Tensor | None = None,
) -> tuple[torch.Tensor, OctreeLayerCache]:
    """Parallel O(N log N) prefill returning prompt outputs AND initialized 4-slot ring cache.

    When `fine_proj_u` of shape (H, d_chart, r) is provided, deposits `[m * (v @ U), m]`
    into a compressed `64 x (r + 1)` fine ring buffer and computes exact compressed prompt
    outputs `y_ell = y_c + fine_scale * ((y_f @ U - y_c @ U) @ U.T)` matching subsequent
    compressed decode steps bit-for-bit.

    x: (N, d_model)
    """
    n, d_model = x.shape
    device = x.device
    cache = _alloc_layer_cache(
        mixer, device, max_cache_levels=max_cache_levels, cache_dtype=cache_dtype, fine_proj_u=fine_proj_u
    )
    if n == 0:
        return x.new_empty((0, d_model)), cache
    if n >= (1 << max_cache_levels):
        raise ValueError(f'prompt length {n} exceeds max_cache_levels={max_cache_levels} ({1 << max_cache_levels})')

    h, dc = mixer.n_charts, mixer.d_chart
    dp1 = dc + 1
    fs = mixer.fine_start_level
    us = mixer.ultra_start_level
    u_mat = cache.fine_proj_u
    u_t = cache.fine_proj_u_t

    # Populate the 4-slot ring buffer from the prompt deposits in O(N) parallel work.
    v = mixer.v_proj(x).view(n, h, dc).transpose(0, 1).float()  # (H, N, dc)
    coords = mixer.coord_proj(x).float().view(n, 2, h, 3)
    p_dep = (1e-4 + (1.0 - 2e-4) * torch.sigmoid(coords[:, 0])).transpose(0, 1).contiguous()  # (H, N, 3)
    dep_mass = mixer._eval_dep_mass(mixer.mass_proj(x)).transpose(0, 1).contiguous()   # (H, N)
    vm = torch.cat((v * dep_mass[..., None], dep_mass[..., None]), dim=-1)  # (H, N, dp1) fp32

    phi_dep_c = bernstein_3d_coarse(p_dep)       # (H, N, 8) fp32
    phi_dep_f = mixer._eval_fine_basis(p_dep)    # (H, N, 64) fp32

    if u_mat is not None:
        v_r = torch.matmul(v, u_mat)  # (H, N, r)
        vm_f = torch.cat((v_r * dep_mass[..., None], dep_mass[..., None]), dim=-1)  # (H, N, r + 1)
        rfp1 = u_mat.shape[-1] + 1
    else:
        vm_f = vm
        rfp1 = dp1

    # Level 0 (B = 1): store last <= 4 individual token deposits in ring_c[0].
    s0 = max(0, n - 4)
    for s in range(s0, n):
        cache.ring_c[0, s & 3] = (phi_dep_c[:, s, :, None] * vm[:, s, None, :]).to(cache_dtype)

    # Pad up to exact power of 2 >= max(n, 1 << fs, 1 << us) so upward tree covers through root.
    min_lv = max(fs, us) if us is not None else fs
    num_levels = max(min_lv, (n - 1).bit_length() if n > 1 else 1)
    n_pad = 1 << num_levels
    pad_n = n_pad - n
    vm_pad = F.pad(vm, (0, 0, 0, pad_n)) if pad_n > 0 else vm
    vm_f_pad = F.pad(vm_f, (0, 0, 0, pad_n)) if pad_n > 0 else vm_f
    phi_c_pad = F.pad(phi_dep_c, (0, 0, 0, pad_n)) if pad_n > 0 else phi_dep_c
    phi_f_pad = F.pad(phi_dep_f, (0, 0, 0, pad_n)) if pad_n > 0 else phi_dep_f

    # Compute prompt outputs: exact fused forward when uncompressed, or exact compressed readout when u_mat is set.
    if u_mat is None:
        out = mixer._forward_single_doc_fused(x)
    else:
        out = _parallel_compressed_forward(mixer, x, v, coords, dep_mass, vm, vm_pad, vm_f_pad, phi_dep_c, phi_c_pad, phi_f_pad, u_mat, u_t, n, n_pad, pad_n)

    # Coarse upward pass ell = 1 .. num_levels (root at ell = num_levels has K = 1).
    k1 = n_pad // 2
    tc = torch.matmul(
        phi_c_pad.view(h, k1, 2, 8).transpose(-1, -2),
        vm_pad.view(h, k1, 2, dp1),
    )  # (H, K1, 8, dp1)
    for ell in range(1, num_levels):
        cur = n >> ell
        k_ell = tc.shape[1]
        b_lo = max(0, cur - 3)
        b_hi = min(k_ell - 1, cur)
        for b in range(b_lo, b_hi + 1):
            cache.ring_c[ell, b & 3] = tc[:, b].to(cache_dtype)
        tc = tc[:, 0::2] + tc[:, 1::2]
    root_c = tc[:, 0].to(cache_dtype)
    if num_levels < max_cache_levels:
        cache.ring_c[num_levels:, 0] = root_c[None]

    # Fine upward pass ell = fs .. num_levels (compressed 64 x (r+1) when fine_proj_u is set).
    bf = 1 << fs
    kf = n_pad // bf
    tf = torch.matmul(
        phi_f_pad.view(h, kf, bf, 64).transpose(-1, -2),
        vm_f_pad.view(h, kf, bf, rfp1),
    )  # (H, Kf, 64, rfp1)
    for ell in range(fs, num_levels):
        cur = n >> ell
        k_ell = tf.shape[1]
        b_lo = max(0, cur - 3)
        b_hi = min(k_ell - 1, cur)
        for b in range(b_lo, b_hi + 1):
            cache.ring_f[ell - fs, b & 3] = tf[:, b].to(cache_dtype)
        tf = tf[:, 0::2] + tf[:, 1::2]
    root_f = tf[:, 0].to(cache_dtype)
    if num_levels < max_cache_levels:
        cache.ring_f[num_levels - fs:, 0] = root_f[None]

    # Optional ultra-fine upward pass ell = us .. num_levels (only on 3-tier layers).
    if us is not None and cache.ring_u is not None:
        phi_dep_u = bernstein_3d_deg4(p_dep)  # (H, N, 125) fp32
        phi_u_pad = F.pad(phi_dep_u, (0, 0, 0, pad_n)) if pad_n > 0 else phi_dep_u
        bu = 1 << us
        ku = n_pad // bu
        tu = torch.matmul(
            phi_u_pad.view(h, ku, bu, 125).transpose(-1, -2),
            vm_pad.view(h, ku, bu, dp1),
        )  # (H, Ku, 125, dp1)
        for ell in range(us, num_levels):
            cur = n >> ell
            k_ell = tu.shape[1]
            b_lo = max(0, cur - 3)
            b_hi = min(k_ell - 1, cur)
            for b in range(b_lo, b_hi + 1):
                cache.ring_u[ell - us, b & 3] = tu[:, b].to(cache_dtype)
            tu = tu[:, 0::2] + tu[:, 1::2]
        root_u = tu[:, 0].to(cache_dtype)
        if num_levels < max_cache_levels:
            cache.ring_u[num_levels - us:, 0] = root_u[None]

    cache.length = n
    return out, cache


@torch.inference_mode()
def decode_step_mixer(
    mixer: OctreeRefinedBasisMixer,
    x_t: torch.Tensor,
    cache: OctreeLayerCache,
) -> torch.Tensor:
    """Single-token O(log N) causal query + branchless path-specific ring deposit.

    x_t: (1, d_model) -> returns (1, d_model) and updates cache in-place.
    """
    t = cache.length
    if t >= (1 << cache.ring_c.shape[0]):
        raise ValueError(f'decode step {t} exceeds cache capacity {1 << cache.ring_c.shape[0]}')

    h, dc = mixer.n_charts, mixer.d_chart
    d_model = mixer.d_model
    fs = cache.fine_start
    us = cache.ultra_start
    l_max = mixer.max_level_buckets

    # 1. Project token t.
    v = mixer.v_proj(x_t).view(h, dc).float()
    coords = mixer.coord_proj(x_t).float().view(2, h, 3)
    p_both = 1e-4 + (1.0 - 2e-4) * torch.sigmoid(coords)  # (2, H, 3)
    dep_mass = mixer._eval_dep_mass(mixer.mass_proj(x_t)).view(h)  # (H,)
    gates = torch.sigmoid(mixer.level_gate_proj(x_t).float().view(h, l_max) + mixer.level_bias)  # (H, L_max)
    phi_c = bernstein_3d_coarse(p_both)  # (2, H, 8)
    phi_f = mixer._eval_fine_basis(p_both)    # (2, H, 64)
    phi_u = bernstein_3d_deg4(p_both) if (us is not None and cache.ring_u is not None) else None
    vm = torch.cat((v * dep_mass[:, None], dep_mass[:, None]), dim=-1)  # (H, dc + 1)
    u_mat = cache.fine_proj_u
    u_t = cache.fine_proj_u_t
    if u_mat is not None:
        v_r = torch.bmm(v[:, None, :], u_mat).squeeze(1)  # (H, r)
        vm_f = torch.cat((v_r * dep_mass[:, None], dep_mass[:, None]), dim=-1)  # (H, r + 1)
    else:
        vm_f = vm

    # 2. QUERY FIRST (strictly causal: reads only deposited tokens < t, across all active levels in 2 GEMMs).
    if t == 0:
        out = mixer.out_proj(x_t.new_zeros((1, d_model)))
    else:
        active_levels = (t + 1).bit_length() - 1  # floor(log2(t + 1)) >= 1
        shifts_a = cache.shifts_c[:active_levels]
        idx_a = cache.level_idx_c[:active_levels]
        q = (t + 1) >> shifts_a
        slot_a = (q - 2) & 3
        slot_b = (q - 3) & 3
        is_odd = (q & 1).to(torch.float32)[:, None, None, None]

        # Batched coarse query over ALL active levels 0 .. active_levels - 1 in ONE GEMM.
        t_qry_c = cache.ring_c[idx_a, slot_a].float() + is_odd * cache.ring_c[idx_a, slot_b].float()  # (L, H, 8, dp1)
        qry_c = phi_c[1][None, :, None, :].expand(active_levels, h, 1, 8)
        raw_c = torch.matmul(qry_c, t_qry_c).squeeze(-2)  # (L, H, dp1)

        buckets = shifts_a.clamp_max(l_max - 1)
        prior_c = (F.softplus(mixer.raw_prior_coarse.float()) + 1e-3)[:, buckets].transpose(0, 1)  # (L, H)
        y_c = raw_c[..., :-1] / (raw_c[..., -1:] + prior_c[:, :, None])  # (L, H, dc)

        if active_levels > fs:
            idx_f = cache.level_idx_f[:active_levels - fs]
            t_qry_f = (
                cache.ring_f[idx_f, slot_a[fs:]].float()
                + is_odd[fs:] * cache.ring_f[idx_f, slot_b[fs:]].float()
            )  # (L_f, H, 64, dp1)
            qry_f = phi_f[1][None, :, None, :].expand(active_levels - fs, h, 1, 64)
            raw_f = torch.matmul(qry_f, t_qry_f).squeeze(-2)  # (L_f, H, dp1)

            buckets_f = buckets[fs:]
            prior_f = (F.softplus(mixer.raw_prior_fine.float()) + 1e-3)[:, buckets_f].transpose(0, 1)  # (L_f, H)
            y_f = raw_f[..., :-1] / (raw_f[..., -1:] + prior_f[:, :, None])
            fine_sc = mixer.fine_residual_scale.float()[:, buckets_f].transpose(0, 1)[:, :, None]
            if u_mat is not None:
                y_c_r = torch.matmul(y_c[fs:].unsqueeze(-2), u_mat[None]).squeeze(-2)  # (L_f, H, r)
                diff_f = torch.matmul((y_f - y_c_r).unsqueeze(-2), u_t[None]).squeeze(-2)  # (L_f, H, dc)
                y_fine_blend = y_c[fs:] + fine_sc * diff_f
                y_f_full = y_c[fs:] + diff_f
            else:
                y_fine_blend = y_c[fs:] + fine_sc * (y_f - y_c[fs:])
                y_f_full = y_f
            if us is not None and cache.ring_u is not None and active_levels > us:
                idx_u = cache.level_idx_u[:active_levels - us]
                t_qry_u = (
                    cache.ring_u[idx_u, slot_a[us:]].float()
                    + is_odd[us:] * cache.ring_u[idx_u, slot_b[us:]].float()
                )  # (L_u, H, 125, dp1)
                qry_u = phi_u[1][None, :, None, :].expand(active_levels - us, h, 1, 125)
                raw_u = torch.matmul(qry_u, t_qry_u).squeeze(-2)
                buckets_u = buckets[us:]
                prior_u = (F.softplus(mixer.raw_prior_ultra.float()) + 1e-3)[:, buckets_u].transpose(0, 1)
                y_u = raw_u[..., :-1] / (raw_u[..., -1:] + prior_u[:, :, None])
                ultra_sc = mixer.ultra_residual_scale.float()[:, buckets_u].transpose(0, 1)[:, :, None]
                u_off = us - fs
                y_fine_blend = torch.cat(
                    (y_fine_blend[:u_off], y_fine_blend[u_off:] + ultra_sc * (y_u - y_f_full[u_off:])),
                    dim=0,
                )
            y_ell = torch.cat((y_c[:fs], y_fine_blend), dim=0)
        else:
            y_ell = y_c

        ood_s = _ood_level_scales_tensor(shifts_a, l_max, mixer.ood_gate_decay)[:, None, None]  # (L, 1, 1)
        gates_a = gates[:, buckets].transpose(0, 1)[:, :, None] * ood_s  # (L, H, 1)
        acc = (gates_a * y_ell).sum(dim=0) / math.sqrt(float(active_levels))  # (H, dc)
        out = mixer.out_proj(acc.reshape(1, d_model).to(x_t.dtype))

    # 3. DEPOSIT SECOND (branchless path-specific accumulator across all L_cache levels).
    cache_dtype = cache.ring_c.dtype
    delta_c = (phi_c[0][:, :, None] * vm[:, None, :]).to(cache_dtype)      # (H, 8, dp1)
    delta_f = (phi_f[0][:, :, None] * vm_f[:, None, :]).to(cache_dtype)    # (H, 64, rfp1)

    cur = t >> cache.shifts_c
    slot = cur & 3
    keep = ((t & cache.masks_c) != 0).to(cache_dtype)[:, None, None, None]

    # When t % 2^ell == 0, keep == 0 resets the new ring slot cleanly before adding delta.
    cache.ring_c[cache.level_idx_c, slot] = cache.ring_c[cache.level_idx_c, slot] * keep + delta_c[None]
    cache.ring_f[cache.level_idx_f, slot[fs:]] = (
        cache.ring_f[cache.level_idx_f, slot[fs:]] * keep[fs:] + delta_f[None]
    )
    if us is not None and cache.ring_u is not None and phi_u is not None:
        delta_u = (phi_u[0][:, :, None] * vm[:, None, :]).to(cache_dtype)  # (H, 125, dp1)
        cache.ring_u[cache.level_idx_u, slot[us:]] = (
            cache.ring_u[cache.level_idx_u, slot[us:]] * keep[us:] + delta_u[None]
        )
    cache.length = t + 1
    return out


@torch.inference_mode()
def prefill_orbn_v2(
    model: ORBNv2_LM,
    prompt_ids: torch.Tensor,
    *,
    max_cache_levels: int = 20,
    mixed: bool = True,
    cache_dtype: torch.dtype = torch.float32,
    fine_proj_u: list[torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, ORBNv2GenerationCache]:
    """Prefill a single prompt (1D or (1, N) int64) and return (hidden: (1, N, d), cache)."""
    if prompt_ids.ndim == 2:
        if prompt_ids.shape[0] != 1:
            raise ValueError('streaming prefill supports batch size 1')
        ids = prompt_ids[0]
    elif prompt_ids.ndim == 1:
        ids = prompt_ids
    else:
        raise ValueError('prompt_ids must be 1D or (1, N)')

    if fine_proj_u is not None and len(fine_proj_u) != len(model.blocks):
        raise ValueError(f'fine_proj_u length ({len(fine_proj_u)}) must equal n_layers ({len(model.blocks)})')

    caches: list[OctreeLayerCache] = []
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed and ids.is_cuda):
        x = model.embedding(ids)  # (N, d_model)
        for l_idx, blk in enumerate(model.blocks):
            u_l = None if fine_proj_u is None else fine_proj_u[l_idx]
            mix_out, layer_cache = prefill_mixer(
                blk.mixer, blk.norm1(x), max_cache_levels=max_cache_levels,
                cache_dtype=cache_dtype, fine_proj_u=u_l,
            )
            x = x + mix_out
            x = x + blk.ffn(blk.norm2(x))
            caches.append(layer_cache)
        x = model.norm_f(x)
    return x[None], ORBNv2GenerationCache(layers=caches, max_cache_levels=max_cache_levels)


def _read_ring_block(ring_ell: torch.Tensor, q_val: int) -> torch.Tensor | None:
    """Read Barnes-Hut query state for shifted block index q_val from a 4-slot ring level."""
    if q_val < 2:
        return None
    base = ring_ell[(q_val - 2) & 3].float()
    if q_val & 1:
        return base + ring_ell[(q_val - 3) & 3].float()
    return base


@torch.inference_mode()
def prefill_mixer_chunk(
    mixer: OctreeRefinedBasisMixer,
    x: torch.Tensor,
    cache: OctreeLayerCache,
) -> torch.Tensor:
    """Process one power-of-2 chunk x: (C, d_model) at aligned offset t0 = cache.length (C | t0).

    Bit-for-bit mathematically identical to monolithic parallel forward_hidden while keeping
    VRAM O(C) instead of O(N) — enables exact 1,048,576-token prefill in seconds on 1 GPU.
    """
    c_len, d_model = x.shape
    if c_len < 2 or (c_len & (c_len - 1)) != 0:
        raise ValueError(f'chunk_size must be a power of 2 >= 2, got {c_len}')
    t0 = cache.length
    if (t0 & (c_len - 1)) != 0:
        raise ValueError(f'cache.length ({t0}) must be an exact multiple of chunk_size ({c_len})')
    c_pow = c_len.bit_length() - 1
    fs = cache.fine_start
    if c_pow < fs:
        raise ValueError(f'chunk_size ({c_len} = 2^{c_pow}) must be >= 2^fine_start ({1 << fs})')
    if cache.ring_u is not None:
        raise NotImplementedError('prefill_mixer_chunk currently supports 2-tier layers (ultra_start_level=None)')
    max_lv = cache.ring_c.shape[0]
    if t0 + c_len > (1 << max_lv):
        raise ValueError(f'chunk end {t0 + c_len} exceeds max_cache_levels={max_lv} ({1 << max_lv})')

    h, dc = mixer.n_charts, mixer.d_chart
    dp1 = dc + 1
    l_max = mixer.max_level_buckets
    cache_dtype = cache.ring_c.dtype
    u_mat = cache.fine_proj_u
    u_t = cache.fine_proj_u_t

    v = mixer.v_proj(x).view(c_len, h, dc).transpose(0, 1).float()  # (H, C, dc)
    coords = mixer.coord_proj(x).float().view(c_len, 2, h, 3)
    p_dep = (1e-4 + (1.0 - 2e-4) * torch.sigmoid(coords[:, 0])).transpose(0, 1).contiguous()
    p_qry = (1e-4 + (1.0 - 2e-4) * torch.sigmoid(coords[:, 1])).transpose(0, 1).contiguous()
    dep_mass = mixer._eval_dep_mass(mixer.mass_proj(x)).transpose(0, 1).contiguous()
    gates_h = torch.sigmoid(
        mixer.level_gate_proj(x).float().view(c_len, h, l_max) + mixer.level_bias[None]
    ).transpose(0, 1).contiguous()

    prior_c = F.softplus(mixer.raw_prior_coarse.float()) + 1e-3
    prior_f = F.softplus(mixer.raw_prior_fine.float()) + 1e-3
    fine_scale = mixer.fine_residual_scale.float()

    phi_dep_c = bernstein_3d_coarse(p_dep)      # (H, C, 8) fp32
    phi_qry_c = bernstein_3d_coarse(p_qry)      # (H, C, 8) fp32
    phi_dep_f = mixer._eval_fine_basis(p_dep)   # (H, C, 64) fp32
    phi_qry_f = mixer._eval_fine_basis(p_qry)   # (H, C, 64) fp32

    vm = torch.cat((v * dep_mass[..., None], dep_mass[..., None]), dim=-1)  # (H, C, dp1)
    if u_mat is not None:
        v_r = torch.matmul(v, u_mat)
        vm_f = torch.cat((v_r * dep_mass[..., None], dep_mass[..., None]), dim=-1)
        rfp1 = u_mat.shape[-1] + 1
    else:
        vm_f = vm
        rfp1 = dp1

    acc = torch.zeros((h, c_len, dc), device=x.device, dtype=torch.float32)

    # 1. Level 0 (B = 1): token u=0 (even t0) reads ring_c[0] when t0 >= 2; u>=1 reads strictly inside chunk.
    y0_val = torch.zeros((h, c_len, dc), device=x.device, dtype=torch.float32)
    y0_mass = torch.zeros((h, c_len, 1), device=x.device, dtype=torch.float32)
    if t0 >= 2:
        t0_prev = cache.ring_c[0, (t0 - 1) & 3].float() + cache.ring_c[0, (t0 - 2) & 3].float()  # (H, 8, dp1)
        raw0_0 = torch.matmul(phi_qry_c[:, 0:1, :], t0_prev)  # (H, 1, dp1)
        y0_val[:, 0:1] = raw0_0[..., :-1]
        y0_mass[:, 0:1] = raw0_0[..., -1:]
    w1 = (phi_qry_c[:, 1:] * phi_dep_c[:, :-1]).sum(dim=-1, keepdim=True)
    y0_val[:, 1:] = w1 * vm[:, :-1, :-1]
    y0_mass[:, 1:] = w1 * vm[:, :-1, -1:]
    if c_len >= 3:
        w2 = (phi_qry_c[:, 2::2] * phi_dep_c[:, 0:c_len - 2:2]).sum(dim=-1, keepdim=True)
        y0_val[:, 2::2].add_(w2 * vm[:, 0:c_len - 2:2, :-1])
        y0_mass[:, 2::2].add_(w2 * vm[:, 0:c_len - 2:2, -1:])
    y0 = y0_val / (y0_mass + prior_c[:, 0:1, None])
    acc.addcmul_(gates_h[:, :, 0:1], y0)

    # Update ring_c[0] with trailing <= 4 individual tokens of this chunk.
    s0 = max(0, c_len - 4)
    for u in range(s0, c_len):
        cache.ring_c[0, (t0 + u) & 3] = (phi_dep_c[:, u, :, None] * vm[:, u, None, :]).to(cache_dtype)

    # 2. Local levels ell = 1 .. c_pow - 1 (2^ell < C): prepend 2 ring blocks and run 1 batched GEMM per level.
    k1 = c_len // 2
    tc_loc = torch.matmul(
        phi_dep_c.view(h, k1, 2, 8).transpose(-1, -2),
        vm.view(h, k1, 2, dp1),
    )  # (H, K1, 8, dp1)
    bf = 1 << fs
    kf = c_len // bf
    tf_loc = torch.matmul(
        phi_dep_f.view(h, kf, bf, 64).transpose(-1, -2),
        vm_f.view(h, kf, bf, rfp1),
    )  # (H, Kf, 64, rfp1)

    for ell in range(1, c_pow):
        b_size = 1 << ell
        k_loc = tc_loc.shape[1]  # always even >= 2
        q_base = t0 >> ell       # always even
        bucket = min(ell, l_max - 1)

        if t0 > 0:
            prev2_c = cache.ring_c[ell, (q_base - 2) & 3].float().unsqueeze(1)
            prev1_c = cache.ring_c[ell, (q_base - 1) & 3].float().unsqueeze(1)
            t_ext_c = torch.cat((prev2_c, prev1_c, tc_loc), dim=1)  # (H, K_loc + 2, 8, dp1)
        else:
            t_ext_c = F.pad(tc_loc, (0, 0, 0, 0, 2, 0))
        t_qry_c = t_ext_c[:, :k_loc + 1].clone()
        t_qry_c[:, 1:k_loc:2].add_(t_ext_c[:, 0:k_loc - 1:2])

        qry_c_blk = F.pad(phi_qry_c, (0, 0, 1, b_size - 1)).view(h, k_loc + 1, b_size, 8)
        raw_c = torch.matmul(qry_c_blk, t_qry_c).reshape(h, (k_loc + 1) * b_size, dp1)[:, 1:1 + c_len]
        y_c = raw_c[..., :-1] / (raw_c[..., -1:] + prior_c[:, bucket:bucket + 1, None])

        if ell >= fs:
            if t0 > 0:
                prev2_f = cache.ring_f[ell - fs, (q_base - 2) & 3].float().unsqueeze(1)
                prev1_f = cache.ring_f[ell - fs, (q_base - 1) & 3].float().unsqueeze(1)
                t_ext_f = torch.cat((prev2_f, prev1_f, tf_loc), dim=1)
            else:
                t_ext_f = F.pad(tf_loc, (0, 0, 0, 0, 2, 0))
            t_qry_f = t_ext_f[:, :k_loc + 1].clone()
            t_qry_f[:, 1:k_loc:2].add_(t_ext_f[:, 0:k_loc - 1:2])

            qry_f_blk = F.pad(phi_qry_f, (0, 0, 1, b_size - 1)).view(h, k_loc + 1, b_size, 64)
            raw_f = torch.matmul(qry_f_blk, t_qry_f).reshape(h, (k_loc + 1) * b_size, rfp1)[:, 1:1 + c_len]
            y_f = raw_f[..., :-1] / (raw_f[..., -1:] + prior_f[:, bucket:bucket + 1, None])
            if u_mat is not None:
                y_c_r = torch.matmul(y_c, u_mat)
                diff_f = torch.matmul(y_f - y_c_r, u_t)
            else:
                diff_f = y_f - y_c
            y_ell = y_c + fine_scale[:, bucket:bucket + 1, None] * diff_f

            # Save trailing 2 blocks of tf_loc into ring_f[ell - fs]
            cache.ring_f[ell - fs, (q_base + k_loc - 2) & 3] = tf_loc[:, k_loc - 2].to(cache_dtype)
            cache.ring_f[ell - fs, (q_base + k_loc - 1) & 3] = tf_loc[:, k_loc - 1].to(cache_dtype)
            tf_loc = tf_loc[:, 0::2] + tf_loc[:, 1::2]
        else:
            y_ell = y_c

        ood_sc = _ood_level_scale(ell, l_max, mixer.ood_gate_decay)
        if ood_sc != 0.0:
            acc.addcmul_(gates_h[:, :, bucket:bucket + 1], y_ell, value=ood_sc)

        # Save trailing 2 blocks of tc_loc into ring_c[ell]
        cache.ring_c[ell, (q_base + k_loc - 2) & 3] = tc_loc[:, k_loc - 2].to(cache_dtype)
        cache.ring_c[ell, (q_base + k_loc - 1) & 3] = tc_loc[:, k_loc - 1].to(cache_dtype)
        tc_loc = tc_loc[:, 0::2] + tc_loc[:, 1::2]

    # Now tc_loc: (H, 1, 8, dp1) and tf_loc: (H, 1, 64, rfp1) hold exact totals of this chunk!
    root_c = tc_loc[:, 0]
    root_f = tf_loc[:, 0]

    # 3. Global levels ell = c_pow .. max_active - 1 (2^ell >= C): constant tree state across chunk!
    max_active_end = (t0 + c_len).bit_length() - 1
    for ell in range(c_pow, max_active_end):
        bucket = min(ell, l_max - 1)
        q_main = t0 >> ell
        q_last = (t0 + c_len) >> ell

        def _eval_slice(sl_c: torch.Tensor, sl_f: torch.Tensor, q_v: int) -> torch.Tensor | None:
            tc_g = _read_ring_block(cache.ring_c[ell], q_v)
            if tc_g is None:
                return None
            rc = torch.matmul(sl_c, tc_g)
            yc = rc[..., :-1] / (rc[..., -1:] + prior_c[:, bucket:bucket + 1, None])
            tf_g = _read_ring_block(cache.ring_f[ell - fs], q_v)
            rf = torch.matmul(sl_f, tf_g)
            yf = rf[..., :-1] / (rf[..., -1:] + prior_f[:, bucket:bucket + 1, None])
            if u_mat is not None:
                df = torch.matmul(yf - torch.matmul(yc, u_mat), u_t)
            else:
                df = yf - yc
            return yc + fine_scale[:, bucket:bucket + 1, None] * df

        ood_sc = _ood_level_scale(ell, l_max, mixer.ood_gate_decay)
        if ood_sc == 0.0:
            continue
        if q_main == q_last:
            y_g = _eval_slice(phi_qry_c, phi_qry_f, q_main)
            if y_g is not None:
                acc.addcmul_(gates_h[:, :, bucket:bucket + 1], y_g, value=ood_sc)
        else:
            y_m = _eval_slice(phi_qry_c[:, :-1], phi_qry_f[:, :-1], q_main)
            if y_m is not None:
                acc[:, :-1].addcmul_(gates_h[:, :-1, bucket:bucket + 1], y_m, value=ood_sc)
            y_l = _eval_slice(phi_qry_c[:, -1:], phi_qry_f[:, -1:], q_last)
            if y_l is not None:
                acc[:, -1:].addcmul_(gates_h[:, -1:, bucket:bucket + 1], y_l, value=ood_sc)

    # 4. Deposit chunk roots into ALL global levels ell = c_pow .. max_lv - 1.
    rc_cast = root_c.to(cache_dtype)
    rf_cast = root_f.to(cache_dtype)
    for ell in range(c_pow, max_lv):
        slot = (t0 >> ell) & 3
        if (t0 & ((1 << ell) - 1)) == 0:
            cache.ring_c[ell, slot] = rc_cast
            cache.ring_f[ell - fs, slot] = rf_cast
        else:
            cache.ring_c[ell, slot].add_(rc_cast)
            cache.ring_f[ell - fs, slot].add_(rf_cast)

    cache.length = t0 + c_len

    # 5. Per-token causal active-level normalization and output projection.
    t_idx = torch.arange(t0 + 1, t0 + c_len + 1, device=x.device, dtype=torch.float32)
    inv_sqrt_active = torch.rsqrt(torch.floor(torch.log2(t_idx)).clamp_min(1.0))
    out_h = (acc * inv_sqrt_active[None, :, None]).transpose(0, 1).contiguous().view(c_len, d_model)
    return mixer.out_proj(out_h.to(x.dtype))


@torch.inference_mode()
def prefill_orbn_v2_chunked(
    model: ORBNv2_LM,
    prompt_ids: torch.Tensor,
    *,
    chunk_size: int = 32768,
    max_cache_levels: int = 20,
    mixed: bool = True,
    cache_dtype: torch.dtype = torch.float32,
    fine_proj_u: list[torch.Tensor | None] | None = None,
    return_last_n: int | None = None,
) -> tuple[torch.Tensor, ORBNv2GenerationCache]:
    """Exact chunked streaming prefill supporting 1M+ tokens in O(chunk_size) VRAM.

    Processes all full power-of-2 chunks of size `chunk_size` via `prefill_mixer_chunk`,
    then processes any trailing `< chunk_size` tokens via exact `decode_step_orbn_v2`.
    Set `return_last_n` (e.g., 64) when prefilling 512K-1M tokens so only the final
    `return_last_n` hidden vectors are kept in GPU memory.
    """
    if prompt_ids.ndim == 2:
        if prompt_ids.shape[0] != 1:
            raise ValueError('chunked streaming prefill supports batch size 1')
        ids = prompt_ids[0]
    elif prompt_ids.ndim == 1:
        ids = prompt_ids
    else:
        raise ValueError('prompt_ids must be 1D or (1, N)')

    n = len(ids)
    device = model.embedding.weight.device
    if fine_proj_u is not None and len(fine_proj_u) != len(model.blocks):
        raise ValueError(f'fine_proj_u length ({len(fine_proj_u)}) must equal n_layers ({len(model.blocks)})')

    layers = [
        _alloc_layer_cache(
            blk.mixer, device, max_cache_levels=max_cache_levels,
            cache_dtype=cache_dtype,
            fine_proj_u=None if fine_proj_u is None else fine_proj_u[i],
        )
        for i, blk in enumerate(model.blocks)
    ]
    cache = ORBNv2GenerationCache(layers=layers, max_cache_levels=max_cache_levels)

    keep_start = 0 if return_last_n is None else max(0, n - return_last_n)
    kept_parts: list[torch.Tensor] = []

    n_full = (n // chunk_size) * chunk_size
    for start in range(0, n_full, chunk_size):
        end = start + chunk_size
        chunk_ids = ids[start:end].to(device, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed and device.type == 'cuda'):
            x = model.embedding(chunk_ids)  # (C, d_model)
            for blk, lc in zip(model.blocks, cache.layers):
                mix_out = prefill_mixer_chunk(blk.mixer, blk.norm1(x), lc)
                x = x + mix_out
                x = x + blk.ffn(blk.norm2(x))
            if end > keep_start:
                s_loc = max(0, keep_start - start)
                kept_parts.append(model.norm_f(x[s_loc:]).float())

    # Trailing remainder tokens (< chunk_size): use exact decode_step_orbn_v2
    for t in range(n_full, n):
        ht, cache = decode_step_orbn_v2(
            model, int(ids[t].item()), cache, mixed=mixed, return_logits=False
        )
        if t >= keep_start:
            kept_parts.append(ht.float())

    hidden = torch.cat(kept_parts, dim=0)[None] if kept_parts else torch.empty((1, 0, model.d_model), device=device)
    return hidden, cache


@torch.inference_mode()
def alloc_orbn_v2_cache(
    model: ORBNv2_LM,
    *,
    max_cache_levels: int = 20,
    cache_dtype: torch.dtype = torch.float32,
    fine_proj_u: list[torch.Tensor | None] | None = None,
) -> ORBNv2GenerationCache:
    """Allocate an empty O(log N) 4-slot ring cache ready for stream_advance_orbn_v2 / decode_step."""
    device = model.embedding.weight.device
    if fine_proj_u is not None and len(fine_proj_u) != len(model.blocks):
        raise ValueError(f'fine_proj_u length ({len(fine_proj_u)}) must equal n_layers ({len(model.blocks)})')
    layers = [
        _alloc_layer_cache(
            blk.mixer, device, max_cache_levels=max_cache_levels,
            cache_dtype=cache_dtype,
            fine_proj_u=None if fine_proj_u is None else fine_proj_u[i],
        )
        for i, blk in enumerate(model.blocks)
    ]
    return ORBNv2GenerationCache(layers=layers, max_cache_levels=max_cache_levels)


@torch.inference_mode()
def stream_advance_orbn_v2(
    model: ORBNv2_LM,
    token_ids: torch.Tensor,
    cache: ORBNv2GenerationCache,
    *,
    max_chunk_size: int = 32768,
    mixed: bool = True,
    return_last_logits: bool = True,
) -> tuple[torch.Tensor | None, ORBNv2GenerationCache]:
    """Advance an existing cache across any arbitrary-length token slice via exact dyadic chunking.

    Decomposes [cache.length, cache.length + len(token_ids)) into aligned power-of-2 parallel
    chunks (min chunk = 2^max(fine_start_level), max = max_chunk_size) plus single-token
    decode_step_orbn_v2 for alignment boundaries. Bit-for-bit identical to monolithic forward.
    """
    ids = token_ids[0] if token_ids.ndim == 2 else token_ids
    total = len(ids)
    if total == 0:
        return None, cache

    device = model.embedding.weight.device
    min_chunk = max(1 << blk.mixer.fine_start_level for blk in model.blocks)
    pos = 0
    last_h: torch.Tensor | None = None

    while pos < total:
        t = cache.length
        rem = total - pos
        # Largest power-of-2 chunk aligned with current global offset t (t == 0 aligns with any C).
        if t == 0:
            max_align = max_chunk_size
        else:
            max_align = min(max_chunk_size, t & -t)
        # Largest power-of-2 <= min(rem, max_align)
        c_max = min(rem, max_align)
        c = 1 << (c_max.bit_length() - 1) if c_max >= min_chunk else 0

        if c >= min_chunk:
            chunk_ids = ids[pos:pos + c].to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed and device.type == 'cuda'):
                x = model.embedding(chunk_ids)
                for blk, lc in zip(model.blocks, cache.layers):
                    mix_out = prefill_mixer_chunk(blk.mixer, blk.norm1(x), lc)
                    x = x + mix_out
                    x = x + blk.ffn(blk.norm2(x))
                if pos + c == total:
                    last_h = model.norm_f(x[-1:]).float()
            pos += c
        else:
            ht, cache = decode_step_orbn_v2(
                model, int(ids[pos].item()), cache, mixed=mixed, return_logits=False
            )
            if pos + 1 == total:
                last_h = ht.float()
            pos += 1

    if return_last_logits and last_h is not None:
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed and device.type == 'cuda'):
            logits = model.lm_head(last_h.to(model.lm_head.weight.dtype)).float()
        return logits, cache
    return last_h, cache


@torch.inference_mode()
def decode_step_orbn_v2(
    model: ORBNv2_LM,
    token_id: torch.Tensor | int,
    cache: ORBNv2GenerationCache,
    *,
    mixed: bool = True,
    return_logits: bool = True,
) -> tuple[torch.Tensor, ORBNv2GenerationCache]:
    """Decode one token in O(log N) compute and O(log N) cache memory."""
    device = model.embedding.weight.device
    if isinstance(token_id, int):
        tid = torch.tensor([token_id], device=device, dtype=torch.long)
    else:
        tid = token_id.to(device=device, dtype=torch.long).reshape(1)

    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed and tid.is_cuda):
        x = model.embedding(tid)  # (1, d_model)
        for blk, layer_cache in zip(model.blocks, cache.layers):
            mix_out = decode_step_mixer(blk.mixer, blk.norm1(x), layer_cache)
            x = x + mix_out
            x = x + blk.ffn(blk.norm2(x))
        x = model.norm_f(x)
        out = model.lm_head(x).float() if return_logits else x
    return out, cache


@dataclass
class _GraphLayerParams:
    """Precomputed static per-level tensors for zero-overhead CUDA Graph decode."""
    prior_c: torch.Tensor                  # (L_cache, H, 1) fp32
    prior_f: torch.Tensor                  # (L_cache - fs, H, 1) fp32
    fine_sc: torch.Tensor                  # (L_cache - fs, H, 1) fp32
    buckets: torch.Tensor                  # (L_cache,) int64
    ood_scale: torch.Tensor                # (L_cache, 1) fp32
    base_c: torch.Tensor                   # (L_cache,) int64: 4 * ell
    base_f: torch.Tensor                   # (L_cache - fs,) int64: 4 * (ell - fs)
    prior_u: torch.Tensor | None = None    # (L_cache - us, H, 1) fp32
    ultra_sc: torch.Tensor | None = None   # (L_cache - us, H, 1) fp32
    base_u: torch.Tensor | None = None     # (L_cache - us,) int64: 4 * (ell - us)


def _decode_step_mixer_static(
    mixer: OctreeRefinedBasisMixer,
    x_t: torch.Tensor,
    cache: OctreeLayerCache,
    gp: _GraphLayerParams,
    step_t: torch.Tensor,
) -> torch.Tensor:
    """100% static-shape, zero-branch, CUDA-Graph-capturable single-token decode."""
    h, dc = mixer.n_charts, mixer.d_chart
    d_model = mixer.d_model
    fs = cache.fine_start
    us = cache.ultra_start
    has_u = (us is not None) and (cache.ring_u is not None)
    l_cache = cache.ring_c.shape[0]
    l_f = l_cache - fs
    l_max = mixer.max_level_buckets
    cache_dtype = cache.ring_c.dtype

    # 1. Project token t.
    v = mixer.v_proj(x_t).view(h, dc).float()
    coords = mixer.coord_proj(x_t).float().view(2, h, 3)
    p_both = 1e-4 + (1.0 - 2e-4) * torch.sigmoid(coords)
    dep_mass = mixer._eval_dep_mass(mixer.mass_proj(x_t)).view(h)
    gates = torch.sigmoid(mixer.level_gate_proj(x_t).float().view(h, l_max) + mixer.level_bias)
    phi_c = bernstein_3d_coarse(p_both)  # (2, H, 8)
    phi_f = mixer._eval_fine_basis(p_both)    # (2, H, 64)
    phi_u = bernstein_3d_deg4(p_both) if has_u else None
    vm = torch.cat((v * dep_mass[:, None], dep_mass[:, None]), dim=-1)  # (H, dc + 1)
    u_mat = cache.fine_proj_u
    u_t = cache.fine_proj_u_t
    if u_mat is not None:
        v_r = torch.bmm(v[:, None, :], u_mat).squeeze(1)
        vm_f = torch.cat((v_r * dep_mass[:, None], dep_mass[:, None]), dim=-1)  # (H, r + 1)
        rfp1 = u_mat.shape[-1] + 1
    else:
        vm_f = vm
        rfp1 = dc + 1

    # 2. Static-shape query across all L_cache levels (inactive levels masked to 0).
    q = (step_t + 1) >> cache.shifts_c  # (L_cache,)
    active_mask = q >= 2
    active_f = active_mask.to(torch.float32)
    inv_sqrt_active = torch.rsqrt(active_f.sum().clamp_min(1.0))

    slot_a = (q - 2) & 3
    slot_b = (q - 3) & 3
    is_odd = (((q & 1) != 0) & active_mask).to(cache_dtype)[:, None, None, None]

    # Flattened 1D index_select on (L_cache * 4, H, M, dp1) -> fast & 100% CUDA-Graph-safe.
    ring_c_flat = cache.ring_c.view(l_cache * 4, h, 8, dc + 1)
    idx_ca = gp.base_c + slot_a
    idx_cb = gp.base_c + slot_b
    t_qry_c = (ring_c_flat.index_select(0, idx_ca) + is_odd * ring_c_flat.index_select(0, idx_cb)).float()
    qry_c = phi_c[1][None, :, None, :].expand(l_cache, h, 1, 8)
    raw_c = torch.matmul(qry_c, t_qry_c).squeeze(-2)  # (L_cache, H, dp1)
    y_c = raw_c[..., :-1] / (raw_c[..., -1:] + gp.prior_c)

    ring_f_flat = cache.ring_f.view(l_f * 4, h, 64, rfp1)
    idx_fa = gp.base_f + slot_a[fs:]
    idx_fb = gp.base_f + slot_b[fs:]
    t_qry_f = (ring_f_flat.index_select(0, idx_fa) + is_odd[fs:] * ring_f_flat.index_select(0, idx_fb)).float()
    qry_f = phi_f[1][None, :, None, :].expand(l_f, h, 1, 64)
    raw_f = torch.matmul(qry_f, t_qry_f).squeeze(-2)  # (L_f, H, rfp1)
    y_f = raw_f[..., :-1] / (raw_f[..., -1:] + gp.prior_f)

    if u_mat is not None:
        y_c_r = torch.matmul(y_c[fs:].unsqueeze(-2), u_mat[None]).squeeze(-2)
        diff_f = torch.matmul((y_f - y_c_r).unsqueeze(-2), u_t[None]).squeeze(-2)
        y_fine_blend = y_c[fs:] + gp.fine_sc * diff_f
        y_f_full = y_c[fs:] + diff_f
    else:
        y_fine_blend = y_c[fs:] + gp.fine_sc * (y_f - y_c[fs:])
        y_f_full = y_f
    if has_u:
        l_u = l_cache - us
        ring_u_flat = cache.ring_u.view(l_u * 4, h, 125, dc + 1)
        idx_ua = gp.base_u + slot_a[us:]
        idx_ub = gp.base_u + slot_b[us:]
        t_qry_u = (ring_u_flat.index_select(0, idx_ua) + is_odd[us:] * ring_u_flat.index_select(0, idx_ub)).float()
        qry_u = phi_u[1][None, :, None, :].expand(l_u, h, 1, 125)
        raw_u = torch.matmul(qry_u, t_qry_u).squeeze(-2)  # (L_u, H, dp1)
        y_u = raw_u[..., :-1] / (raw_u[..., -1:] + gp.prior_u)
        u_off = us - fs
        y_fine_blend = torch.cat(
            (y_fine_blend[:u_off], y_fine_blend[u_off:] + gp.ultra_sc * (y_u - y_f_full[u_off:])),
            dim=0,
        )
    y_ell = torch.cat((y_c[:fs], y_fine_blend), dim=0)  # (L_cache, H, dc)

    gates_all = gates[:, gp.buckets].transpose(0, 1) * (active_f[:, None] * gp.ood_scale)  # (L_cache, H)
    acc = (gates_all[:, :, None] * y_ell).sum(dim=0) * inv_sqrt_active
    out = mixer.out_proj(acc.reshape(1, d_model).to(x_t.dtype))

    # 3. Branchless static-shape deposit into 4-slot ring buffer via 1D index_copy_.
    delta_c = (phi_c[0][:, :, None] * vm[:, None, :]).to(cache_dtype)
    delta_f = (phi_f[0][:, :, None] * vm_f[:, None, :]).to(cache_dtype)

    cur = step_t >> cache.shifts_c
    slot_w = cur & 3
    keep = ((step_t & cache.masks_c) != 0).to(cache_dtype)[:, None, None, None]

    idx_cw = gp.base_c + slot_w
    new_c = ring_c_flat.index_select(0, idx_cw) * keep + delta_c[None]
    ring_c_flat.index_copy_(0, idx_cw, new_c)

    idx_fw = gp.base_f + slot_w[fs:]
    new_f = ring_f_flat.index_select(0, idx_fw) * keep[fs:] + delta_f[None]
    ring_f_flat.index_copy_(0, idx_fw, new_f)

    if has_u:
        delta_u = (phi_u[0][:, :, None] * vm[:, None, :]).to(cache_dtype)
        idx_uw = gp.base_u + slot_w[us:]
        new_u = ring_u_flat.index_select(0, idx_uw) * keep[us:] + delta_u[None]
        ring_u_flat.index_copy_(0, idx_uw, new_u)

    return out


class ORBNv2CUDAGraphDecoder:
    """CUDA-Graphed O(log N) streaming decoder for ORBN v2.

    Captures the entire multi-layer decode step (embedding -> all ORBNv2 blocks ->
    RMSNorm -> lm_head -> argmax -> step increment) into a single CUDA Graph with
    static O(log N) ring cache shapes valid from t = 0 up to 2**max_cache_levels - 1.
    """

    def __init__(
        self,
        model: ORBNv2_LM,
        *,
        max_cache_levels: int = 20,
        mixed: bool = True,
        cache_dtype: torch.dtype = torch.bfloat16,
        fine_proj_u: list[torch.Tensor | None] | None = None,
    ):
        if model.training:
            raise ValueError('call model.eval() before building ORBNv2CUDAGraphDecoder')
        device = model.embedding.weight.device
        if device.type != 'cuda':
            raise ValueError('ORBNv2CUDAGraphDecoder requires a CUDA model')
        if fine_proj_u is not None and len(fine_proj_u) != len(model.blocks):
            raise ValueError(f'fine_proj_u length ({len(fine_proj_u)}) must equal n_layers ({len(model.blocks)})')

        self.model = model
        self.device = device
        self.max_cache_levels = max_cache_levels
        self.mixed = mixed
        self.cache_dtype = cache_dtype
        self._fine_proj_u = fine_proj_u

        layers = [
            _alloc_layer_cache(
                blk.mixer, device, max_cache_levels=max_cache_levels,
                cache_dtype=cache_dtype,
                fine_proj_u=None if fine_proj_u is None else fine_proj_u[i],
            )
            for i, blk in enumerate(model.blocks)
        ]
        self.cache = ORBNv2GenerationCache(layers=layers, max_cache_levels=max_cache_levels)

        self._layer_params: list[_GraphLayerParams] = []
        with torch.inference_mode():
            for blk, lc in zip(model.blocks, layers):
                m = blk.mixer
                fs = lc.fine_start
                buckets = lc.shifts_c.clamp_max(m.max_level_buckets - 1)
                ood_scale = _ood_level_scales_tensor(lc.shifts_c, m.max_level_buckets, m.ood_gate_decay)[:, None].contiguous()
                prior_c = (F.softplus(m.raw_prior_coarse.float()) + 1e-3)[:, buckets].transpose(0, 1)[:, :, None].contiguous()
                prior_f = (F.softplus(m.raw_prior_fine.float()) + 1e-3)[:, buckets[fs:]].transpose(0, 1)[:, :, None].contiguous()
                fine_sc = m.fine_residual_scale.float()[:, buckets[fs:]].transpose(0, 1)[:, :, None].contiguous()
                base_c = lc.level_idx_c * 4
                base_f = lc.level_idx_f * 4
                prior_u = None
                ultra_sc = None
                base_u = None
                if lc.ultra_start is not None and lc.ring_u is not None:
                    us = lc.ultra_start
                    prior_u = (F.softplus(m.raw_prior_ultra.float()) + 1e-3)[:, buckets[us:]].transpose(0, 1)[:, :, None].contiguous()
                    ultra_sc = m.ultra_residual_scale.float()[:, buckets[us:]].transpose(0, 1)[:, :, None].contiguous()
                    base_u = lc.level_idx_u * 4
                self._layer_params.append(
                    _GraphLayerParams(
                        prior_c=prior_c, prior_f=prior_f, fine_sc=fine_sc,
                        buckets=buckets, ood_scale=ood_scale, base_c=base_c, base_f=base_f,
                        prior_u=prior_u, ultra_sc=ultra_sc, base_u=base_u,
                    )
                )

        # Static I/O buffers owned by the captured graph.
        self._token_buf = torch.zeros((1,), device=device, dtype=torch.long)
        self._step_buf = torch.zeros((1,), device=device, dtype=torch.long)
        self._hidden_buf = torch.empty((1, model.d_model), device=device, dtype=torch.float32)
        self._logits_buf = torch.empty((1, model.vocab_size), device=device, dtype=torch.float32)
        self._argmax_buf = torch.empty((1,), device=device, dtype=torch.long)
        self._length = 0

        self._graph = torch.cuda.CUDAGraph()
        self._capture()
        self.reset(0)

    def _run_step_ops(self) -> None:
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.mixed):
            x = self.model.embedding(self._token_buf)
            for blk, lc, gp in zip(self.model.blocks, self.cache.layers, self._layer_params):
                mix_out = _decode_step_mixer_static(blk.mixer, blk.norm1(x), lc, gp, self._step_buf)
                x = x + mix_out
                x = x + blk.ffn(blk.norm2(x))
            x = self.model.norm_f(x)
            logits = self.model.lm_head(x).float()
        self._hidden_buf.copy_(x.float())
        self._logits_buf.copy_(logits)
        self._argmax_buf.copy_(logits.argmax(dim=-1))
        self._step_buf.add_(1)

    def _capture(self) -> None:
        # Standard CUDA Graph warmup on side stream before capture.
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3):
                self._run_step_ops()
        torch.cuda.current_stream(self.device).wait_stream(s)

        self.reset(0)
        torch.cuda.synchronize(self.device)
        with torch.cuda.graph(self._graph), torch.inference_mode():
            self._run_step_ops()
        torch.cuda.synchronize(self.device)

    @property
    def length(self) -> int:
        return self._length

    def memory_mb(self) -> float:
        return self.cache.memory_mb()

    def reset(self, length: int = 0) -> None:
        """Zero all ring buffers and set current token offset (useful for clean starts/benchmarks)."""
        for lc in self.cache.layers:
            lc.ring_c.zero_()
            lc.ring_f.zero_()
            if lc.ring_u is not None:
                lc.ring_u.zero_()
            lc.length = length
        self._step_buf.fill_(length)
        self._length = length

    @torch.inference_mode()
    def prefill(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        """Prefill prompt in parallel and load the resulting 4-slot ring into the graph cache."""
        hidden, pre_cache = prefill_orbn_v2(
            self.model, prompt_ids, max_cache_levels=self.max_cache_levels,
            mixed=self.mixed, cache_dtype=self.cache_dtype, fine_proj_u=self._fine_proj_u,
        )
        for dst, src in zip(self.cache.layers, pre_cache.layers):
            dst.ring_c.copy_(src.ring_c)
            dst.ring_f.copy_(src.ring_f)
            if dst.ring_u is not None and src.ring_u is not None:
                dst.ring_u.copy_(src.ring_u)
            dst.length = src.length
        self._step_buf.fill_(pre_cache.length)
        self._length = pre_cache.length
        return hidden

    def step(self, token_id: int | torch.Tensor, *, return_hidden: bool = False) -> torch.Tensor:
        """Replay the captured CUDA Graph for one O(log N) decode step."""
        if isinstance(token_id, int):
            self._token_buf.fill_(token_id)
        else:
            self._token_buf.copy_(token_id.reshape(1))
        self._graph.replay()
        self._length += 1
        return self._hidden_buf if return_hidden else self._logits_buf

    def step_greedy(self, token_id: int | torch.Tensor) -> torch.Tensor:
        """Replay the captured CUDA Graph and return the GPU scalar next-token tensor (zero CPU sync)."""
        if isinstance(token_id, int):
            self._token_buf.fill_(token_id)
        else:
            self._token_buf.copy_(token_id.reshape(1))
        self._graph.replay()
        self._length += 1
        return self._argmax_buf
