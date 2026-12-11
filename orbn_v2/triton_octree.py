"""Fused Triton Tensor-Core 4D B-Spline Octree Engine for ORBN v2.

Eliminates ALL fine-basis (64-dim) and per-level query-tree HBM materialization:
  - Zero `phi_dep_f` or `phi_qry_f` tensors allocated in HBM (computed in-register from 3D coords).
  - Zero `t_qry_c`, `t_qry_f`, `raw_c`, `raw_f`, `y_c`, `y_f`, or `y_ell` intermediates in HBM.
  - Exact power-of-2 value-channel Tensor-Core `tl.dot` (separates `val` (DC) from scalar `mass`,
    avoiding 49% wasted padding when `d_chart = 64` -> `dp1 = 65`).
  - Handles arbitrary sequence lengths `n` (power-of-2 or non-power-of-2), `ood_gate_decay`,
    and exact analytical backward gradients for all inputs (`p_dep`, `p_qry`, `vm`, `gates`,
    `prior_c`, `prior_f`, `fine_scale`).

Automatic fallback to pure-PyTorch `fused_barnes_hut_octree` whenever Triton is unavailable
or for CPU / global Bernstein / 3-tier ultra-fine configurations.
"""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    TRITON_AVAILABLE = False

from .fused_octree import (
    _backward_level_raw,
    _build_t_qry_main,
    _normalize_bwd,
    _normalize_fwd,
    _query_level_raw,
)


_TRITON_RUNTIME_OK: bool | None = None


def triton_runtime_ready() -> bool:
    """Return True if Triton JIT compiles and executes on CUDA in the current process."""
    global _TRITON_RUNTIME_OK
    if _TRITON_RUNTIME_OK is not None:
        return _TRITON_RUNTIME_OK
    if not TRITON_AVAILABLE or not torch.cuda.is_available():
        _TRITON_RUNTIME_OK = False
        return False
    try:
        @triton.jit
        def _probe_k(x_ptr):
            tl.store(x_ptr, 1.0)
        buf = torch.zeros((1,), device='cuda', dtype=torch.float32)
        _probe_k[(1,)](buf)
        torch.cuda.synchronize()
        _TRITON_RUNTIME_OK = bool(buf.item() == 1.0)
    except Exception:
        _TRITON_RUNTIME_OK = False
    return _TRITON_RUNTIME_OK


def _next_pow2(x: int) -> int:
    return 1 << max(4, (x - 1).bit_length())


if TRITON_AVAILABLE:

    @triton.jit
    def _bspline_1d_vals(p):
        t = 2.0 * p - 1.0
        a = tl.maximum(-t, 0.0)
        b = tl.maximum(t, 0.0)
        a2 = a * a
        b2 = b * b
        n0 = a2
        n1 = (0.5 - t) - 1.5 * a2 + 0.5 * b2
        n2 = (0.5 + t) + 0.5 * a2 - 1.5 * b2
        n3 = b2
        return n0, n1, n2, n3

    @triton.jit
    def _bspline_1d_vals_and_grads(p):
        t = 2.0 * p - 1.0
        a = tl.maximum(-t, 0.0)
        b = tl.maximum(t, 0.0)
        a2 = a * a
        b2 = b * b
        n0 = a2
        n1 = (0.5 - t) - 1.5 * a2 + 0.5 * b2
        n2 = (0.5 + t) + 0.5 * a2 - 1.5 * b2
        n3 = b2
        dn0 = -4.0 * a
        dn1 = -2.0 + 6.0 * a + 2.0 * b
        dn2 = 2.0 - 2.0 * a - 6.0 * b
        dn3 = 4.0 * b
        return n0, n1, n2, n3, dn0, dn1, dn2, dn3

    @triton.jit
    def _bspline_3d_matrix(px, py, pz):
        """Build (BT, 64) fp32 quadratic B-spline basis in registers from (BT,) coords."""
        n0x, n1x, n2x, n3x = _bspline_1d_vals(px)
        n0y, n1y, n2y, n3y = _bspline_1d_vals(py)
        n0z, n1z, n2z, n3z = _bspline_1d_vals(pz)
        m = tl.arange(0, 64)
        ix = m >> 4
        iy = (m >> 2) & 3
        iz = m & 3
        wx = tl.where(
            ix[None, :] == 0, n0x[:, None],
            tl.where(ix[None, :] == 1, n1x[:, None], tl.where(ix[None, :] == 2, n2x[:, None], n3x[:, None])),
        )
        wy = tl.where(
            iy[None, :] == 0, n0y[:, None],
            tl.where(iy[None, :] == 1, n1y[:, None], tl.where(iy[None, :] == 2, n2y[:, None], n3y[:, None])),
        )
        wz = tl.where(
            iz[None, :] == 0, n0z[:, None],
            tl.where(iz[None, :] == 1, n1z[:, None], tl.where(iz[None, :] == 2, n2z[:, None], n3z[:, None])),
        )
        return wx * wy * wz

    @triton.jit
    def _bspline_3d_vals_and_grads(px, py, pz):
        """Return phi_f (BT, 64) and partial-derivative factors (dwx*wy*wz, wx*dwy*wz, wx*wy*dwz)."""
        n0x, n1x, n2x, n3x, d0x, d1x, d2x, d3x = _bspline_1d_vals_and_grads(px)
        n0y, n1y, n2y, n3y, d0y, d1y, d2y, d3y = _bspline_1d_vals_and_grads(py)
        n0z, n1z, n2z, n3z, d0z, d1z, d2z, d3z = _bspline_1d_vals_and_grads(pz)
        m = tl.arange(0, 64)
        ix = m >> 4
        iy = (m >> 2) & 3
        iz = m & 3
        wx = tl.where(
            ix[None, :] == 0, n0x[:, None],
            tl.where(ix[None, :] == 1, n1x[:, None], tl.where(ix[None, :] == 2, n2x[:, None], n3x[:, None])),
        )
        wy = tl.where(
            iy[None, :] == 0, n0y[:, None],
            tl.where(iy[None, :] == 1, n1y[:, None], tl.where(iy[None, :] == 2, n2y[:, None], n3y[:, None])),
        )
        wz = tl.where(
            iz[None, :] == 0, n0z[:, None],
            tl.where(iz[None, :] == 1, n1z[:, None], tl.where(iz[None, :] == 2, n2z[:, None], n3z[:, None])),
        )
        dwx = tl.where(
            ix[None, :] == 0, d0x[:, None],
            tl.where(ix[None, :] == 1, d1x[:, None], tl.where(ix[None, :] == 2, d2x[:, None], d3x[:, None])),
        )
        dwy = tl.where(
            iy[None, :] == 0, d0y[:, None],
            tl.where(iy[None, :] == 1, d1y[:, None], tl.where(iy[None, :] == 2, d2y[:, None], d3y[:, None])),
        )
        dwz = tl.where(
            iz[None, :] == 0, d0z[:, None],
            tl.where(iz[None, :] == 1, d1z[:, None], tl.where(iz[None, :] == 2, d2z[:, None], d3z[:, None])),
        )
        wyz = wy * wz
        return wx * wyz, dwx * wyz, wx * dwy * wz, wx * wy * dwz

    @triton.jit
    def _bernstein_c_16(px, py, pz):
        """Build (BT, 16) fp32 coarse 8-basis (cols 8..15 zero-padded for Tensor-Core tl.dot)."""
        mc = tl.arange(0, 16)
        valid = mc < 8
        cx = (mc >> 2) & 1
        cy = (mc >> 1) & 1
        cz = mc & 1
        bx = tl.where(cx[None, :] == 0, 1.0 - px[:, None], px[:, None])
        by = tl.where(cy[None, :] == 0, 1.0 - py[:, None], py[:, None])
        bz = tl.where(cz[None, :] == 0, 1.0 - pz[:, None], pz[:, None])
        return tl.where(valid[None, :], bx * by * bz, 0.0)

    @triton.jit
    def _bernstein_c_16_vals_and_grads(px, py, pz):
        mc = tl.arange(0, 16)
        valid = mc < 8
        cx = (mc >> 2) & 1
        cy = (mc >> 1) & 1
        cz = mc & 1
        bx = tl.where(cx[None, :] == 0, 1.0 - px[:, None], px[:, None])
        by = tl.where(cy[None, :] == 0, 1.0 - py[:, None], py[:, None])
        bz = tl.where(cz[None, :] == 0, 1.0 - pz[:, None], pz[:, None])
        dbx = tl.where(cx[None, :] == 0, -1.0, 1.0)
        dby = tl.where(cy[None, :] == 0, -1.0, 1.0)
        dbz = tl.where(cz[None, :] == 0, -1.0, 1.0)
        v_m = valid[None, :]
        phi = tl.where(v_m, bx * by * bz, 0.0)
        gpx = tl.where(v_m, dbx * by * bz, 0.0)
        gpy = tl.where(v_m, bx * dby * bz, 0.0)
        gpz = tl.where(v_m, bx * by * dbz, 0.0)
        return phi, gpx, gpy, gpz

    # -------------------------------------------------------------------------
    # Kernel 1: Fused In-Register Fine Deposit (p_dep, vm -> tree_f[ell=fine_start])
    # -------------------------------------------------------------------------
    @triton.jit
    def _bspline_deposit_fwd_kernel(
        p_dep_ptr,       # (H, N, 3) fp32 contiguous
        vm_ptr,          # (H, N_pad, DP1) work_dtype contiguous
        tree_f_ptr,      # (H, Kf, 64, DP1) work_dtype contiguous
        n,
        n_pad,
        kf,
        dc: tl.constexpr,
        dp1: tl.constexpr,
        BF: tl.constexpr,        # 1 << fine_start (typically 8, 16, ...)
        BT_PAD: tl.constexpr,    # max(16, BF)
        DC_PAD: tl.constexpr,    # next_pow2(dc)
        USE_BF16: tl.constexpr,
    ):
        pid_k = tl.program_id(0)
        pid_h = tl.program_id(1)
        t_base = pid_k * BF
        offs_t = tl.arange(0, BT_PAD)
        t_idx = t_base + offs_t
        t_mask = (offs_t < BF) & (t_idx < n)

        # Load p_dep: (BT_PAD, 3)
        p_base = pid_h * n * 3 + t_idx * 3
        px = tl.load(p_dep_ptr + p_base + 0, mask=t_mask, other=0.5).to(tl.float32)
        py = tl.load(p_dep_ptr + p_base + 1, mask=t_mask, other=0.5).to(tl.float32)
        pz = tl.load(p_dep_ptr + p_base + 2, mask=t_mask, other=0.5).to(tl.float32)

        phi_f = _bspline_3d_matrix(px, py, pz)  # (BT_PAD, 64) fp32
        phi_f = tl.where(t_mask[:, None], phi_f, 0.0)

        # Load vm_val (BT_PAD, DC_PAD) and vm_mass (BT_PAD,)
        offs_d = tl.arange(0, DC_PAD)
        d_mask = offs_d < dc
        vm_row = pid_h * n_pad * dp1 + t_idx * dp1
        vm_val = tl.load(vm_ptr + vm_row[:, None] + offs_d[None, :], mask=t_mask[:, None] & d_mask[None, :], other=0.0)
        vm_mass = tl.load(vm_ptr + vm_row + dc, mask=t_mask, other=0.0).to(tl.float32)

        # Tensor-Core deposit: (64, BT_PAD) @ (BT_PAD, DC_PAD) -> (64, DC_PAD)
        if USE_BF16:
            t_val = tl.dot(tl.trans(phi_f.to(tl.bfloat16)), vm_val.to(tl.bfloat16))
        else:
            t_val = tl.dot(tl.trans(phi_f), vm_val.to(tl.float32), allow_tf32=False)
        t_mass = tl.sum(tl.trans(phi_f) * vm_mass[None, :], axis=1)  # (64,)

        # Store tree_f[pid_h, pid_k, 0..63, 0..dc]
        offs_m = tl.arange(0, 64)
        out_base = (pid_h * kf + pid_k) * 64 * dp1 + offs_m * dp1
        tl.store(tree_f_ptr + out_base[:, None] + offs_d[None, :], t_val, mask=d_mask[None, :])
        tl.store(tree_f_ptr + out_base + dc, t_mass)

    # -------------------------------------------------------------------------
    # Kernel 2: Fused In-Register Fine Deposit Backward
    # -------------------------------------------------------------------------
    @triton.jit
    def _bspline_deposit_bwd_kernel(
        p_dep_ptr,       # (H, N, 3) fp32
        vm_ptr,          # (H, N_pad, DP1) work_dtype
        d_tree_f_ptr,    # (H, Kf, 64, DP1) fp32
        d_p_dep_ptr,     # (H, N, 3) fp32 (added in-place)
        d_vm_ptr,        # (H, N_pad, DP1) fp32 (added in-place)
        n,
        n_pad,
        kf,
        dc: tl.constexpr,
        dp1: tl.constexpr,
        BF: tl.constexpr,
        BT_PAD: tl.constexpr,
        DC_PAD: tl.constexpr,
        USE_BF16: tl.constexpr,
    ):
        pid_k = tl.program_id(0)
        pid_h = tl.program_id(1)
        t_base = pid_k * BF
        offs_t = tl.arange(0, BT_PAD)
        t_idx = t_base + offs_t
        t_mask = (offs_t < BF) & (t_idx < n)

        p_base = pid_h * n * 3 + t_idx * 3
        px = tl.load(p_dep_ptr + p_base + 0, mask=t_mask, other=0.5).to(tl.float32)
        py = tl.load(p_dep_ptr + p_base + 1, mask=t_mask, other=0.5).to(tl.float32)
        pz = tl.load(p_dep_ptr + p_base + 2, mask=t_mask, other=0.5).to(tl.float32)

        phi_f, gpx, gpy, gpz = _bspline_3d_vals_and_grads(px, py, pz)
        phi_f = tl.where(t_mask[:, None], phi_f, 0.0)

        offs_m = tl.arange(0, 64)
        offs_d = tl.arange(0, DC_PAD)
        d_mask = offs_d < dc

        # Load d_tree_f[pid_h, pid_k, 64, dc+1]
        dt_base = (pid_h * kf + pid_k) * 64 * dp1 + offs_m * dp1
        dt_val = tl.load(d_tree_f_ptr + dt_base[:, None] + offs_d[None, :], mask=d_mask[None, :], other=0.0).to(tl.float32)
        dt_mass = tl.load(d_tree_f_ptr + dt_base + dc).to(tl.float32)  # (64,)

        # Load vm
        vm_row = pid_h * n_pad * dp1 + t_idx * dp1
        vm_val = tl.load(vm_ptr + vm_row[:, None] + offs_d[None, :], mask=t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        vm_mass = tl.load(vm_ptr + vm_row + dc, mask=t_mask, other=0.0).to(tl.float32)

        # d_vm = phi_f @ d_tree_f
        if USE_BF16:
            d_vm_val = tl.dot(phi_f.to(tl.bfloat16), dt_val.to(tl.bfloat16))
            d_phi_val = tl.dot(vm_val.to(tl.bfloat16), tl.trans(dt_val.to(tl.bfloat16)))
        else:
            d_vm_val = tl.dot(phi_f, dt_val, allow_tf32=False)
            d_phi_val = tl.dot(vm_val, tl.trans(dt_val), allow_tf32=False)

        d_vm_mass = tl.sum(phi_f * dt_mass[None, :], axis=1)
        d_phi = d_phi_val + vm_mass[:, None] * dt_mass[None, :]

        d_px = tl.sum(d_phi * gpx, axis=1)
        d_py = tl.sum(d_phi * gpy, axis=1)
        d_pz = tl.sum(d_phi * gpz, axis=1)

        # Accumulate into d_p_dep and d_vm (no write contention: disjoint tokens per (h, k))
        old_px = tl.load(d_p_dep_ptr + p_base + 0, mask=t_mask, other=0.0)
        old_py = tl.load(d_p_dep_ptr + p_base + 1, mask=t_mask, other=0.0)
        old_pz = tl.load(d_p_dep_ptr + p_base + 2, mask=t_mask, other=0.0)
        tl.store(d_p_dep_ptr + p_base + 0, old_px + d_px, mask=t_mask)
        tl.store(d_p_dep_ptr + p_base + 1, old_py + d_py, mask=t_mask)
        tl.store(d_p_dep_ptr + p_base + 2, old_pz + d_pz, mask=t_mask)

        old_vv = tl.load(d_vm_ptr + vm_row[:, None] + offs_d[None, :], mask=t_mask[:, None] & d_mask[None, :], other=0.0)
        old_vm = tl.load(d_vm_ptr + vm_row + dc, mask=t_mask, other=0.0)
        tl.store(d_vm_ptr + vm_row[:, None] + offs_d[None, :], old_vv + d_vm_val, mask=t_mask[:, None] & d_mask[None, :])
        tl.store(d_vm_ptr + vm_row + dc, old_vm + d_vm_mass, mask=t_mask)

    # -------------------------------------------------------------------------
    # Kernel 3: Fused Multi-Resolution Level Query (Coarse + Fine + Blend + Gate)
    # -------------------------------------------------------------------------
    @triton.jit
    def _fused_level_query_fwd_kernel(
        p_qry_ptr,       # (H, N, 3) fp32
        tree_c_ptr,      # (H, K, 8, DP1) work_dtype
        tree_f_ptr,      # (H, K, 64, DP1) work_dtype
        gates_ptr,       # (H, N, L_max) fp32
        prior_c_ptr,     # (H, L_max) fp32
        prior_f_ptr,     # (H, L_max) fp32
        fscale_ptr,      # (H, L_max) fp32
        acc_ptr,         # (H, N, DC) fp32 (updated in-place)
        n,
        k_blocks,
        b_size,
        bucket,
        ood_sc,
        tiles_per_q,
        dc: tl.constexpr,
        dp1: tl.constexpr,
        l_max: tl.constexpr,
        BT: tl.constexpr,
        DC_PAD: tl.constexpr,
        USE_BF16: tl.constexpr,
    ):
        pid_tile = tl.program_id(0)
        pid_h = tl.program_id(1)
        q_rel = pid_tile // tiles_per_q
        sub = pid_tile % tiles_per_q
        q = q_rel + 2  # q in [2 .. K]

        t_start = q * b_size - 1 + sub * BT
        t_blk_end = tl.minimum(n, (q + 1) * b_size - 1)
        offs_t = tl.arange(0, BT)
        t_idx = t_start + offs_t
        t_mask = t_idx < t_blk_end

        # Load tree_c[h, q-2] (+ tree_c[h, q-3] if q odd)
        offs_d = tl.arange(0, DC_PAD)
        d_mask = offs_d < dc
        is_odd = (q & 1) == 1
        q2 = q - 2
        q3 = q - 3

        mc = tl.arange(0, 16)
        mc_valid = mc < 8
        tc_base2 = (pid_h * k_blocks + q2) * 8 * dp1 + mc * dp1
        tc_val = tl.load(tree_c_ptr + tc_base2[:, None] + offs_d[None, :], mask=mc_valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        tc_mass = tl.load(tree_c_ptr + tc_base2 + dc, mask=mc_valid, other=0.0).to(tl.float32)
        if is_odd:
            tc_base3 = (pid_h * k_blocks + q3) * 8 * dp1 + mc * dp1
            tc_val += tl.load(tree_c_ptr + tc_base3[:, None] + offs_d[None, :], mask=mc_valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            tc_mass += tl.load(tree_c_ptr + tc_base3 + dc, mask=mc_valid, other=0.0).to(tl.float32)

        # Load tree_f[h, q-2] (+ tree_f[h, q-3] if q odd)
        mf = tl.arange(0, 64)
        tf_base2 = (pid_h * k_blocks + q2) * 64 * dp1 + mf * dp1
        tf_val = tl.load(tree_f_ptr + tf_base2[:, None] + offs_d[None, :], mask=d_mask[None, :], other=0.0).to(tl.float32)
        tf_mass = tl.load(tree_f_ptr + tf_base2 + dc).to(tl.float32)
        if is_odd:
            tf_base3 = (pid_h * k_blocks + q3) * 64 * dp1 + mf * dp1
            tf_val += tl.load(tree_f_ptr + tf_base3[:, None] + offs_d[None, :], mask=d_mask[None, :], other=0.0).to(tl.float32)
            tf_mass += tl.load(tree_f_ptr + tf_base3 + dc).to(tl.float32)

        # Load p_qry and build phi_c (BT, 16) and phi_f (BT, 64) in registers
        p_base = pid_h * n * 3 + t_idx * 3
        px = tl.load(p_qry_ptr + p_base + 0, mask=t_mask, other=0.5).to(tl.float32)
        py = tl.load(p_qry_ptr + p_base + 1, mask=t_mask, other=0.5).to(tl.float32)
        pz = tl.load(p_qry_ptr + p_base + 2, mask=t_mask, other=0.5).to(tl.float32)

        phi_c = _bernstein_c_16(px, py, pz)
        phi_f = _bspline_3d_matrix(px, py, pz)

        if USE_BF16:
            rc_val = tl.dot(phi_c.to(tl.bfloat16), tc_val.to(tl.bfloat16))
            rf_val = tl.dot(phi_f.to(tl.bfloat16), tf_val.to(tl.bfloat16))
        else:
            rc_val = tl.dot(phi_c, tc_val, allow_tf32=False)
            rf_val = tl.dot(phi_f, tf_val, allow_tf32=False)

        rc_mass = tl.sum(phi_c * tc_mass[None, :], axis=1)
        rf_mass = tl.sum(phi_f * tf_mass[None, :], axis=1)

        pc = tl.load(prior_c_ptr + pid_h * l_max + bucket).to(tl.float32)
        pf = tl.load(prior_f_ptr + pid_h * l_max + bucket).to(tl.float32)
        fsc = tl.load(fscale_ptr + pid_h * l_max + bucket).to(tl.float32)

        y_c = rc_val / (rc_mass[:, None] + pc)
        y_f = rf_val / (rf_mass[:, None] + pf)
        y_ell = y_c + fsc * (y_f - y_c)

        g = tl.load(gates_ptr + (pid_h * n + t_idx) * l_max + bucket, mask=t_mask, other=0.0).to(tl.float32) * ood_sc
        acc_row = pid_h * n * dc + t_idx * dc
        old_acc = tl.load(acc_ptr + acc_row[:, None] + offs_d[None, :], mask=t_mask[:, None] & d_mask[None, :], other=0.0)
        tl.store(acc_ptr + acc_row[:, None] + offs_d[None, :], old_acc + g[:, None] * y_ell, mask=t_mask[:, None] & d_mask[None, :])

    # -------------------------------------------------------------------------
    # Kernel 4: Fused Multi-Resolution Level Query Backward
    # -------------------------------------------------------------------------
    @triton.jit
    def _fused_level_query_bwd_kernel(
        d_acc_ptr,       # (H, N, DC) fp32
        p_qry_ptr,       # (H, N, 3) fp32
        tree_c_ptr,      # (H, K, 8, DP1) work_dtype
        tree_f_ptr,      # (H, K, 64, DP1) work_dtype
        gates_ptr,       # (H, N, L_max) fp32
        prior_c_ptr,     # (H, L_max) fp32
        prior_f_ptr,     # (H, L_max) fp32
        fscale_ptr,      # (H, L_max) fp32
        d_p_qry_ptr,     # (H, N, 3) fp32 (added in-place)
        d_tree_c_ptr,    # (H, K, 8, DP1) fp32 (atomic_add)
        d_tree_f_ptr,    # (H, K, 64, DP1) fp32 (atomic_add)
        d_gates_ptr,     # (H, N, L_max) fp32 (added in-place)
        d_prior_c_ptr,   # (H, L_max) fp32 (atomic_add)
        d_prior_f_ptr,   # (H, L_max) fp32 (atomic_add)
        d_fscale_ptr,    # (H, L_max) fp32 (atomic_add)
        n,
        k_blocks,
        b_size,
        bucket,
        ood_sc,
        chunks_per_q,
        chunk_len,
        dc: tl.constexpr,
        dp1: tl.constexpr,
        l_max: tl.constexpr,
        BT: tl.constexpr,
        DC_PAD: tl.constexpr,
        USE_BF16: tl.constexpr,
    ):
        pid_chunk = tl.program_id(0)
        pid_h = tl.program_id(1)
        q_rel = pid_chunk // chunks_per_q
        sub_c = pid_chunk % chunks_per_q
        q = q_rel + 2

        q_start = q * b_size - 1
        q_end = tl.minimum(n, (q + 1) * b_size - 1)
        c_start = q_start + sub_c * chunk_len
        c_end = tl.minimum(q_end, c_start + chunk_len)
        if c_start >= c_end:
            return

        offs_d = tl.arange(0, DC_PAD)
        d_mask = offs_d < dc
        is_odd = (q & 1) == 1
        q2 = q - 2
        q3 = q - 3

        mc = tl.arange(0, 16)
        mc_valid = mc < 8
        tc_base2 = (pid_h * k_blocks + q2) * 8 * dp1 + mc * dp1
        tc_val = tl.load(tree_c_ptr + tc_base2[:, None] + offs_d[None, :], mask=mc_valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        tc_mass = tl.load(tree_c_ptr + tc_base2 + dc, mask=mc_valid, other=0.0).to(tl.float32)
        if is_odd:
            tc_base3 = (pid_h * k_blocks + q3) * 8 * dp1 + mc * dp1
            tc_val += tl.load(tree_c_ptr + tc_base3[:, None] + offs_d[None, :], mask=mc_valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            tc_mass += tl.load(tree_c_ptr + tc_base3 + dc, mask=mc_valid, other=0.0).to(tl.float32)

        mf = tl.arange(0, 64)
        tf_base2 = (pid_h * k_blocks + q2) * 64 * dp1 + mf * dp1
        tf_val = tl.load(tree_f_ptr + tf_base2[:, None] + offs_d[None, :], mask=d_mask[None, :], other=0.0).to(tl.float32)
        tf_mass = tl.load(tree_f_ptr + tf_base2 + dc).to(tl.float32)
        if is_odd:
            tf_base3 = (pid_h * k_blocks + q3) * 64 * dp1 + mf * dp1
            tf_val += tl.load(tree_f_ptr + tf_base3[:, None] + offs_d[None, :], mask=d_mask[None, :], other=0.0).to(tl.float32)
            tf_mass += tl.load(tree_f_ptr + tf_base3 + dc).to(tl.float32)

        pc = tl.load(prior_c_ptr + pid_h * l_max + bucket).to(tl.float32)
        pf = tl.load(prior_f_ptr + pid_h * l_max + bucket).to(tl.float32)
        fsc = tl.load(fscale_ptr + pid_h * l_max + bucket).to(tl.float32)

        # Accumulators over all BT tiles inside this chunk (reduces atomic_add to ONCE per chunk!)
        acc_dtc_val = tl.zeros((16, DC_PAD), dtype=tl.float32)
        acc_dtc_mass = tl.zeros((16,), dtype=tl.float32)
        acc_dtf_val = tl.zeros((64, DC_PAD), dtype=tl.float32)
        acc_dtf_mass = tl.zeros((64,), dtype=tl.float32)
        acc_dpc = 0.0
        acc_dpf = 0.0
        acc_dfs = 0.0

        offs_t = tl.arange(0, BT)
        for t0 in range(c_start, c_end, BT):
            t_idx = t0 + offs_t
            t_mask = t_idx < c_end

            p_base = pid_h * n * 3 + t_idx * 3
            px = tl.load(p_qry_ptr + p_base + 0, mask=t_mask, other=0.5).to(tl.float32)
            py = tl.load(p_qry_ptr + p_base + 1, mask=t_mask, other=0.5).to(tl.float32)
            pz = tl.load(p_qry_ptr + p_base + 2, mask=t_mask, other=0.5).to(tl.float32)

            phi_c, cgx, cgy, cgz = _bernstein_c_16_vals_and_grads(px, py, pz)
            phi_f, fgx, fgy, fgz = _bspline_3d_vals_and_grads(px, py, pz)

            if USE_BF16:
                rc_val = tl.dot(phi_c.to(tl.bfloat16), tc_val.to(tl.bfloat16))
                rf_val = tl.dot(phi_f.to(tl.bfloat16), tf_val.to(tl.bfloat16))
            else:
                rc_val = tl.dot(phi_c, tc_val, allow_tf32=False)
                rf_val = tl.dot(phi_f, tf_val, allow_tf32=False)

            rc_mass = tl.sum(phi_c * tc_mass[None, :], axis=1)
            rf_mass = tl.sum(phi_f * tf_mass[None, :], axis=1)

            inv_dc = 1.0 / (rc_mass + pc)
            inv_df = 1.0 / (rf_mass + pf)
            y_c = rc_val * inv_dc[:, None]
            y_f = rf_val * inv_df[:, None]
            diff = y_f - y_c
            y_ell = y_c + fsc * diff

            d_acc_row = pid_h * n * dc + t_idx * dc
            d_acc = tl.load(d_acc_ptr + d_acc_row[:, None] + offs_d[None, :], mask=t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            g_off = (pid_h * n + t_idx) * l_max + bucket
            g_raw = tl.load(gates_ptr + g_off, mask=t_mask, other=0.0).to(tl.float32)

            # d_gates (no contention: unique (h, t))
            dg_val = tl.sum(d_acc * y_ell, axis=1) * ood_sc
            old_dg = tl.load(d_gates_ptr + g_off, mask=t_mask, other=0.0)
            tl.store(d_gates_ptr + g_off, old_dg + dg_val, mask=t_mask)

            d_yell = d_acc * (g_raw * ood_sc)[:, None]
            d_yell = tl.where(t_mask[:, None] & d_mask[None, :], d_yell, 0.0)

            acc_dfs += tl.sum(d_yell * diff)
            d_yf = d_yell * fsc
            d_yc = d_yell * (1.0 - fsc)

            d_rc_val = d_yc * inv_dc[:, None]
            d_rc_mass = -tl.sum(d_yc * y_c, axis=1) * inv_dc
            d_rc_mass = tl.where(t_mask, d_rc_mass, 0.0)
            acc_dpc += tl.sum(d_rc_mass)

            d_rf_val = d_yf * inv_df[:, None]
            d_rf_mass = -tl.sum(d_yf * y_f, axis=1) * inv_df
            d_rf_mass = tl.where(t_mask, d_rf_mass, 0.0)
            acc_dpf += tl.sum(d_rf_mass)

            # Accumulate d_tree_c and d_tree_f in registers
            phi_c_m = tl.where(t_mask[:, None], phi_c, 0.0)
            phi_f_m = tl.where(t_mask[:, None], phi_f, 0.0)
            if USE_BF16:
                acc_dtc_val += tl.dot(tl.trans(phi_c_m.to(tl.bfloat16)), d_rc_val.to(tl.bfloat16))
                acc_dtf_val += tl.dot(tl.trans(phi_f_m.to(tl.bfloat16)), d_rf_val.to(tl.bfloat16))
                d_phic_val = tl.dot(d_rc_val.to(tl.bfloat16), tl.trans(tc_val.to(tl.bfloat16)))
                d_phif_val = tl.dot(d_rf_val.to(tl.bfloat16), tl.trans(tf_val.to(tl.bfloat16)))
            else:
                acc_dtc_val += tl.dot(tl.trans(phi_c_m), d_rc_val, allow_tf32=False)
                acc_dtf_val += tl.dot(tl.trans(phi_f_m), d_rf_val, allow_tf32=False)
                d_phic_val = tl.dot(d_rc_val, tl.trans(tc_val), allow_tf32=False)
                d_phif_val = tl.dot(d_rf_val, tl.trans(tf_val), allow_tf32=False)

            acc_dtc_mass += tl.sum(tl.trans(phi_c_m) * d_rc_mass[None, :], axis=1)
            acc_dtf_mass += tl.sum(tl.trans(phi_f_m) * d_rf_mass[None, :], axis=1)

            d_phic = d_phic_val + d_rc_mass[:, None] * tc_mass[None, :]
            d_phif = d_phif_val + d_rf_mass[:, None] * tf_mass[None, :]

            d_px = tl.sum(d_phic * cgx, axis=1) + tl.sum(d_phif * fgx, axis=1)
            d_py = tl.sum(d_phic * cgy, axis=1) + tl.sum(d_phif * fgy, axis=1)
            d_pz = tl.sum(d_phic * cgz, axis=1) + tl.sum(d_phif * fgz, axis=1)

            old_px = tl.load(d_p_qry_ptr + p_base + 0, mask=t_mask, other=0.0)
            old_py = tl.load(d_p_qry_ptr + p_base + 1, mask=t_mask, other=0.0)
            old_pz = tl.load(d_p_qry_ptr + p_base + 2, mask=t_mask, other=0.0)
            tl.store(d_p_qry_ptr + p_base + 0, old_px + d_px, mask=t_mask)
            tl.store(d_p_qry_ptr + p_base + 1, old_py + d_py, mask=t_mask)
            tl.store(d_p_qry_ptr + p_base + 2, old_pz + d_pz, mask=t_mask)

        # Flush chunk gradient accumulators via atomic_add (once per chunk!)
        tl.atomic_add(d_prior_c_ptr + pid_h * l_max + bucket, acc_dpc)
        tl.atomic_add(d_prior_f_ptr + pid_h * l_max + bucket, acc_dpf)
        tl.atomic_add(d_fscale_ptr + pid_h * l_max + bucket, acc_dfs)

        dtc_base2 = (pid_h * k_blocks + q2) * 8 * dp1 + mc * dp1
        tl.atomic_add(d_tree_c_ptr + dtc_base2[:, None] + offs_d[None, :], acc_dtc_val, mask=mc_valid[:, None] & d_mask[None, :])
        tl.atomic_add(d_tree_c_ptr + dtc_base2 + dc, acc_dtc_mass, mask=mc_valid)
        dtf_base2 = (pid_h * k_blocks + q2) * 64 * dp1 + mf * dp1
        tl.atomic_add(d_tree_f_ptr + dtf_base2[:, None] + offs_d[None, :], acc_dtf_val, mask=d_mask[None, :])
        tl.atomic_add(d_tree_f_ptr + dtf_base2 + dc, acc_dtf_mass)

        if is_odd:
            dtc_base3 = (pid_h * k_blocks + q3) * 8 * dp1 + mc * dp1
            tl.atomic_add(d_tree_c_ptr + dtc_base3[:, None] + offs_d[None, :], acc_dtc_val, mask=mc_valid[:, None] & d_mask[None, :])
            tl.atomic_add(d_tree_c_ptr + dtc_base3 + dc, acc_dtc_mass, mask=mc_valid)
            dtf_base3 = (pid_h * k_blocks + q3) * 64 * dp1 + mf * dp1
            tl.atomic_add(d_tree_f_ptr + dtf_base3[:, None] + offs_d[None, :], acc_dtf_val, mask=d_mask[None, :])
            tl.atomic_add(d_tree_f_ptr + dtf_base3 + dc, acc_dtf_mass)

    # -------------------------------------------------------------------------
    # Kernel 4b: Zero-Atomic Paired Backward (handles pair q_even=2p+2, q_odd=2p+3)
    # Eliminates 100% of d_tree_c / d_tree_f atomic_add traffic across all lower levels!
    # -------------------------------------------------------------------------
    @triton.jit
    def _fused_level_query_bwd_paired_kernel(
        d_acc_ptr,       # (H, N, DC) fp32
        p_qry_ptr,       # (H, N, 3) fp32
        tree_c_ptr,      # (H, K, 8, DP1) work_dtype
        tree_f_ptr,      # (H, K, 64, DP1) work_dtype
        gates_ptr,       # (H, N, L_max) fp32
        prior_c_ptr,     # (H, L_max) fp32
        prior_f_ptr,     # (H, L_max) fp32
        fscale_ptr,      # (H, L_max) fp32
        d_p_qry_ptr,     # (H, N, 3) fp32 (added in-place)
        d_tree_c_ptr,    # (H, K, 8, DP1) fp32 (plain load+add+store, ZERO atomics!)
        d_tree_f_ptr,    # (H, K, 64, DP1) fp32 (plain load+add+store, ZERO atomics!)
        d_gates_ptr,     # (H, N, L_max) fp32 (added in-place)
        d_prior_c_ptr,   # (H, L_max) fp32 (atomic_add)
        d_prior_f_ptr,   # (H, L_max) fp32 (atomic_add)
        d_fscale_ptr,    # (H, L_max) fp32 (atomic_add)
        n,
        k_blocks,
        b_size,
        q_max,
        bucket,
        ood_sc,
        dc: tl.constexpr,
        dp1: tl.constexpr,
        l_max: tl.constexpr,
        BT: tl.constexpr,
        DC_PAD: tl.constexpr,
        USE_BF16: tl.constexpr,
    ):
        pid_p = tl.program_id(0)
        pid_h = tl.program_id(1)
        b0 = 2 * pid_p          # tree index for q_even (and shared by q_odd)
        b1 = b0 + 1             # tree index exclusively for q_odd
        q_even = b0 + 2
        q_odd = b0 + 3

        offs_d = tl.arange(0, DC_PAD)
        d_mask = offs_d < dc
        mc = tl.arange(0, 16)
        mc_valid = mc < 8
        mf = tl.arange(0, 64)
        offs_t = tl.arange(0, BT)

        pc = tl.load(prior_c_ptr + pid_h * l_max + bucket).to(tl.float32)
        pf = tl.load(prior_f_ptr + pid_h * l_max + bucket).to(tl.float32)
        fsc = tl.load(fscale_ptr + pid_h * l_max + bucket).to(tl.float32)

        # Load tree[b0] once
        tc_base0 = (pid_h * k_blocks + b0) * 8 * dp1 + mc * dp1
        tc_val = tl.load(tree_c_ptr + tc_base0[:, None] + offs_d[None, :], mask=mc_valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        tc_mass = tl.load(tree_c_ptr + tc_base0 + dc, mask=mc_valid, other=0.0).to(tl.float32)
        tf_base0 = (pid_h * k_blocks + b0) * 64 * dp1 + mf * dp1
        tf_val = tl.load(tree_f_ptr + tf_base0[:, None] + offs_d[None, :], mask=d_mask[None, :], other=0.0).to(tl.float32)
        tf_mass = tl.load(tree_f_ptr + tf_base0 + dc).to(tl.float32)

        acc_dpc = 0.0
        acc_dpf = 0.0
        acc_dfs = 0.0

        # --- Pass 1: q_even = b0 + 2 (reads ONLY tree[b0]) ---
        acc_dtc0_val = tl.zeros((16, DC_PAD), dtype=tl.float32)
        acc_dtc0_mass = tl.zeros((16,), dtype=tl.float32)
        acc_dtf0_val = tl.zeros((64, DC_PAD), dtype=tl.float32)
        acc_dtf0_mass = tl.zeros((64,), dtype=tl.float32)

        e_start = q_even * b_size - 1
        e_end = tl.minimum(n, (q_even + 1) * b_size - 1)
        for t0 in range(e_start, e_end, BT):
            t_idx = t0 + offs_t
            t_mask = t_idx < e_end
            p_base = pid_h * n * 3 + t_idx * 3
            px = tl.load(p_qry_ptr + p_base + 0, mask=t_mask, other=0.5).to(tl.float32)
            py = tl.load(p_qry_ptr + p_base + 1, mask=t_mask, other=0.5).to(tl.float32)
            pz = tl.load(p_qry_ptr + p_base + 2, mask=t_mask, other=0.5).to(tl.float32)

            phi_c, cgx, cgy, cgz = _bernstein_c_16_vals_and_grads(px, py, pz)
            phi_f, fgx, fgy, fgz = _bspline_3d_vals_and_grads(px, py, pz)

            if USE_BF16:
                rc_val = tl.dot(phi_c.to(tl.bfloat16), tc_val.to(tl.bfloat16))
                rf_val = tl.dot(phi_f.to(tl.bfloat16), tf_val.to(tl.bfloat16))
            else:
                rc_val = tl.dot(phi_c, tc_val, allow_tf32=False)
                rf_val = tl.dot(phi_f, tf_val, allow_tf32=False)

            rc_mass = tl.sum(phi_c * tc_mass[None, :], axis=1)
            rf_mass = tl.sum(phi_f * tf_mass[None, :], axis=1)
            inv_dc = 1.0 / (rc_mass + pc)
            inv_df = 1.0 / (rf_mass + pf)
            y_c = rc_val * inv_dc[:, None]
            y_f = rf_val * inv_df[:, None]
            diff = y_f - y_c
            y_ell = y_c + fsc * diff

            d_acc_row = pid_h * n * dc + t_idx * dc
            d_acc = tl.load(d_acc_ptr + d_acc_row[:, None] + offs_d[None, :], mask=t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            g_off = (pid_h * n + t_idx) * l_max + bucket
            g_raw = tl.load(gates_ptr + g_off, mask=t_mask, other=0.0).to(tl.float32)

            dg_val = tl.sum(d_acc * y_ell, axis=1) * ood_sc
            tl.store(d_gates_ptr + g_off, tl.load(d_gates_ptr + g_off, mask=t_mask, other=0.0) + dg_val, mask=t_mask)

            d_yell = tl.where(t_mask[:, None] & d_mask[None, :], d_acc * (g_raw * ood_sc)[:, None], 0.0)
            acc_dfs += tl.sum(d_yell * diff)
            d_yf = d_yell * fsc
            d_yc = d_yell * (1.0 - fsc)

            d_rc_val = d_yc * inv_dc[:, None]
            d_rc_mass = tl.where(t_mask, -tl.sum(d_yc * y_c, axis=1) * inv_dc, 0.0)
            acc_dpc += tl.sum(d_rc_mass)

            d_rf_val = d_yf * inv_df[:, None]
            d_rf_mass = tl.where(t_mask, -tl.sum(d_yf * y_f, axis=1) * inv_df, 0.0)
            acc_dpf += tl.sum(d_rf_mass)

            phi_c_m = tl.where(t_mask[:, None], phi_c, 0.0)
            phi_f_m = tl.where(t_mask[:, None], phi_f, 0.0)
            if USE_BF16:
                acc_dtc0_val += tl.dot(tl.trans(phi_c_m.to(tl.bfloat16)), d_rc_val.to(tl.bfloat16))
                acc_dtf0_val += tl.dot(tl.trans(phi_f_m.to(tl.bfloat16)), d_rf_val.to(tl.bfloat16))
                d_phic_val = tl.dot(d_rc_val.to(tl.bfloat16), tl.trans(tc_val.to(tl.bfloat16)))
                d_phif_val = tl.dot(d_rf_val.to(tl.bfloat16), tl.trans(tf_val.to(tl.bfloat16)))
            else:
                acc_dtc0_val += tl.dot(tl.trans(phi_c_m), d_rc_val, allow_tf32=False)
                acc_dtf0_val += tl.dot(tl.trans(phi_f_m), d_rf_val, allow_tf32=False)
                d_phic_val = tl.dot(d_rc_val, tl.trans(tc_val), allow_tf32=False)
                d_phif_val = tl.dot(d_rf_val, tl.trans(tf_val), allow_tf32=False)

            acc_dtc0_mass += tl.sum(tl.trans(phi_c_m) * d_rc_mass[None, :], axis=1)
            acc_dtf0_mass += tl.sum(tl.trans(phi_f_m) * d_rf_mass[None, :], axis=1)

            d_phic = d_phic_val + d_rc_mass[:, None] * tc_mass[None, :]
            d_phif = d_phif_val + d_rf_mass[:, None] * tf_mass[None, :]
            d_px = tl.sum(d_phic * cgx, axis=1) + tl.sum(d_phif * fgx, axis=1)
            d_py = tl.sum(d_phic * cgy, axis=1) + tl.sum(d_phif * fgy, axis=1)
            d_pz = tl.sum(d_phic * cgz, axis=1) + tl.sum(d_phif * fgz, axis=1)

            tl.store(d_p_qry_ptr + p_base + 0, tl.load(d_p_qry_ptr + p_base + 0, mask=t_mask, other=0.0) + d_px, mask=t_mask)
            tl.store(d_p_qry_ptr + p_base + 1, tl.load(d_p_qry_ptr + p_base + 1, mask=t_mask, other=0.0) + d_py, mask=t_mask)
            tl.store(d_p_qry_ptr + p_base + 2, tl.load(d_p_qry_ptr + p_base + 2, mask=t_mask, other=0.0) + d_pz, mask=t_mask)

        # --- Pass 2: q_odd = b0 + 3 (reads tree[b0] + tree[b1], contributes to BOTH d_tree[b0] and d_tree[b1]) ---
        if q_odd <= q_max:
            o_start = q_odd * b_size - 1
            o_end = tl.minimum(n, (q_odd + 1) * b_size - 1)
            if o_start < o_end:
                tc_base1 = (pid_h * k_blocks + b1) * 8 * dp1 + mc * dp1
                tc_val += tl.load(tree_c_ptr + tc_base1[:, None] + offs_d[None, :], mask=mc_valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                tc_mass += tl.load(tree_c_ptr + tc_base1 + dc, mask=mc_valid, other=0.0).to(tl.float32)
                tf_base1 = (pid_h * k_blocks + b1) * 64 * dp1 + mf * dp1
                tf_val += tl.load(tree_f_ptr + tf_base1[:, None] + offs_d[None, :], mask=d_mask[None, :], other=0.0).to(tl.float32)
                tf_mass += tl.load(tree_f_ptr + tf_base1 + dc).to(tl.float32)

                acc_dtc1_val = tl.zeros((16, DC_PAD), dtype=tl.float32)
                acc_dtc1_mass = tl.zeros((16,), dtype=tl.float32)
                acc_dtf1_val = tl.zeros((64, DC_PAD), dtype=tl.float32)
                acc_dtf1_mass = tl.zeros((64,), dtype=tl.float32)

                for t0 in range(o_start, o_end, BT):
                    t_idx = t0 + offs_t
                    t_mask = t_idx < o_end
                    p_base = pid_h * n * 3 + t_idx * 3
                    px = tl.load(p_qry_ptr + p_base + 0, mask=t_mask, other=0.5).to(tl.float32)
                    py = tl.load(p_qry_ptr + p_base + 1, mask=t_mask, other=0.5).to(tl.float32)
                    pz = tl.load(p_qry_ptr + p_base + 2, mask=t_mask, other=0.5).to(tl.float32)

                    phi_c, cgx, cgy, cgz = _bernstein_c_16_vals_and_grads(px, py, pz)
                    phi_f, fgx, fgy, fgz = _bspline_3d_vals_and_grads(px, py, pz)

                    if USE_BF16:
                        rc_val = tl.dot(phi_c.to(tl.bfloat16), tc_val.to(tl.bfloat16))
                        rf_val = tl.dot(phi_f.to(tl.bfloat16), tf_val.to(tl.bfloat16))
                    else:
                        rc_val = tl.dot(phi_c, tc_val, allow_tf32=False)
                        rf_val = tl.dot(phi_f, tf_val, allow_tf32=False)

                    rc_mass = tl.sum(phi_c * tc_mass[None, :], axis=1)
                    rf_mass = tl.sum(phi_f * tf_mass[None, :], axis=1)
                    inv_dc = 1.0 / (rc_mass + pc)
                    inv_df = 1.0 / (rf_mass + pf)
                    y_c = rc_val * inv_dc[:, None]
                    y_f = rf_val * inv_df[:, None]
                    diff = y_f - y_c
                    y_ell = y_c + fsc * diff

                    d_acc_row = pid_h * n * dc + t_idx * dc
                    d_acc = tl.load(d_acc_ptr + d_acc_row[:, None] + offs_d[None, :], mask=t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                    g_off = (pid_h * n + t_idx) * l_max + bucket
                    g_raw = tl.load(gates_ptr + g_off, mask=t_mask, other=0.0).to(tl.float32)

                    dg_val = tl.sum(d_acc * y_ell, axis=1) * ood_sc
                    tl.store(d_gates_ptr + g_off, tl.load(d_gates_ptr + g_off, mask=t_mask, other=0.0) + dg_val, mask=t_mask)

                    d_yell = tl.where(t_mask[:, None] & d_mask[None, :], d_acc * (g_raw * ood_sc)[:, None], 0.0)
                    acc_dfs += tl.sum(d_yell * diff)
                    d_yf = d_yell * fsc
                    d_yc = d_yell * (1.0 - fsc)

                    d_rc_val = d_yc * inv_dc[:, None]
                    d_rc_mass = tl.where(t_mask, -tl.sum(d_yc * y_c, axis=1) * inv_dc, 0.0)
                    acc_dpc += tl.sum(d_rc_mass)

                    d_rf_val = d_yf * inv_df[:, None]
                    d_rf_mass = tl.where(t_mask, -tl.sum(d_yf * y_f, axis=1) * inv_df, 0.0)
                    acc_dpf += tl.sum(d_rf_mass)

                    phi_c_m = tl.where(t_mask[:, None], phi_c, 0.0)
                    phi_f_m = tl.where(t_mask[:, None], phi_f, 0.0)
                    if USE_BF16:
                        acc_dtc1_val += tl.dot(tl.trans(phi_c_m.to(tl.bfloat16)), d_rc_val.to(tl.bfloat16))
                        acc_dtf1_val += tl.dot(tl.trans(phi_f_m.to(tl.bfloat16)), d_rf_val.to(tl.bfloat16))
                        d_phic_val = tl.dot(d_rc_val.to(tl.bfloat16), tl.trans(tc_val.to(tl.bfloat16)))
                        d_phif_val = tl.dot(d_rf_val.to(tl.bfloat16), tl.trans(tf_val.to(tl.bfloat16)))
                    else:
                        acc_dtc1_val += tl.dot(tl.trans(phi_c_m), d_rc_val, allow_tf32=False)
                        acc_dtf1_val += tl.dot(tl.trans(phi_f_m), d_rf_val, allow_tf32=False)
                        d_phic_val = tl.dot(d_rc_val, tl.trans(tc_val), allow_tf32=False)
                        d_phif_val = tl.dot(d_rf_val, tl.trans(tf_val), allow_tf32=False)

                    acc_dtc1_mass += tl.sum(tl.trans(phi_c_m) * d_rc_mass[None, :], axis=1)
                    acc_dtf1_mass += tl.sum(tl.trans(phi_f_m) * d_rf_mass[None, :], axis=1)

                    d_phic = d_phic_val + d_rc_mass[:, None] * tc_mass[None, :]
                    d_phif = d_phif_val + d_rf_mass[:, None] * tf_mass[None, :]
                    d_px = tl.sum(d_phic * cgx, axis=1) + tl.sum(d_phif * fgx, axis=1)
                    d_py = tl.sum(d_phic * cgy, axis=1) + tl.sum(d_phif * fgy, axis=1)
                    d_pz = tl.sum(d_phic * cgz, axis=1) + tl.sum(d_phif * fgz, axis=1)

                    tl.store(d_p_qry_ptr + p_base + 0, tl.load(d_p_qry_ptr + p_base + 0, mask=t_mask, other=0.0) + d_px, mask=t_mask)
                    tl.store(d_p_qry_ptr + p_base + 1, tl.load(d_p_qry_ptr + p_base + 1, mask=t_mask, other=0.0) + d_py, mask=t_mask)
                    tl.store(d_p_qry_ptr + p_base + 2, tl.load(d_p_qry_ptr + p_base + 2, mask=t_mask, other=0.0) + d_pz, mask=t_mask)

                # Plain coalesced load+add+store to d_tree[b1] (ZERO atomics!)
                old_c1v = tl.load(d_tree_c_ptr + tc_base1[:, None] + offs_d[None, :], mask=mc_valid[:, None] & d_mask[None, :], other=0.0)
                old_c1m = tl.load(d_tree_c_ptr + tc_base1 + dc, mask=mc_valid, other=0.0)
                tl.store(d_tree_c_ptr + tc_base1[:, None] + offs_d[None, :], old_c1v + acc_dtc1_val, mask=mc_valid[:, None] & d_mask[None, :])
                tl.store(d_tree_c_ptr + tc_base1 + dc, old_c1m + acc_dtc1_mass, mask=mc_valid)

                old_f1v = tl.load(d_tree_f_ptr + tf_base1[:, None] + offs_d[None, :], mask=d_mask[None, :], other=0.0)
                old_f1m = tl.load(d_tree_f_ptr + tf_base1 + dc)
                tl.store(d_tree_f_ptr + tf_base1[:, None] + offs_d[None, :], old_f1v + acc_dtf1_val, mask=d_mask[None, :])
                tl.store(d_tree_f_ptr + tf_base1 + dc, old_f1m + acc_dtf1_mass)

                acc_dtc0_val += acc_dtc1_val
                acc_dtc0_mass += acc_dtc1_mass
                acc_dtf0_val += acc_dtf1_val
                acc_dtf0_mass += acc_dtf1_mass

        # Plain coalesced load+add+store to d_tree[b0] (ZERO atomics!)
        old_c0v = tl.load(d_tree_c_ptr + tc_base0[:, None] + offs_d[None, :], mask=mc_valid[:, None] & d_mask[None, :], other=0.0)
        old_c0m = tl.load(d_tree_c_ptr + tc_base0 + dc, mask=mc_valid, other=0.0)
        tl.store(d_tree_c_ptr + tc_base0[:, None] + offs_d[None, :], old_c0v + acc_dtc0_val, mask=mc_valid[:, None] & d_mask[None, :])
        tl.store(d_tree_c_ptr + tc_base0 + dc, old_c0m + acc_dtc0_mass, mask=mc_valid)

        old_f0v = tl.load(d_tree_f_ptr + tf_base0[:, None] + offs_d[None, :], mask=d_mask[None, :], other=0.0)
        old_f0m = tl.load(d_tree_f_ptr + tf_base0 + dc)
        tl.store(d_tree_f_ptr + tf_base0[:, None] + offs_d[None, :], old_f0v + acc_dtf0_val, mask=d_mask[None, :])
        tl.store(d_tree_f_ptr + tf_base0 + dc, old_f0m + acc_dtf0_mass)

        tl.atomic_add(d_prior_c_ptr + pid_h * l_max + bucket, acc_dpc)
        tl.atomic_add(d_prior_f_ptr + pid_h * l_max + bucket, acc_dpf)
        tl.atomic_add(d_fscale_ptr + pid_h * l_max + bucket, acc_dfs)


def _bernstein_c_3d_torch(p: torch.Tensor) -> torch.Tensor:
    px, py, pz = p[..., 0], p[..., 1], p[..., 2]
    qx, qy, qz = 1.0 - px, 1.0 - py, 1.0 - pz
    return torch.stack(
        (
            qx * qy * qz, qx * qy * pz, qx * py * qz, qx * py * pz,
            px * qy * qz, px * qy * pz, px * py * qz, px * py * pz,
        ),
        dim=-1,
    )


def _bernstein_c_3d_bwd_torch(p: torch.Tensor, d_phi: torch.Tensor) -> torch.Tensor:
    px, py, pz = p[..., 0], p[..., 1], p[..., 2]
    qx, qy, qz = 1.0 - px, 1.0 - py, 1.0 - pz
    d0, d1, d2, d3, d4, d5, d6, d7 = d_phi.unbind(dim=-1)
    dpx = (d4 - d0) * qy * qz + (d5 - d1) * qy * pz + (d6 - d2) * py * qz + (d7 - d3) * py * pz
    dpy = (d2 - d0) * qx * qz + (d3 - d1) * qx * pz + (d6 - d4) * px * qz + (d7 - d5) * px * pz
    dpz = (d1 - d0) * qx * qy + (d3 - d2) * qx * py + (d5 - d4) * px * qy + (d7 - d6) * px * py
    return torch.stack((dpx, dpy, dpz), dim=-1)


class _TritonBSpline4DOctree(torch.autograd.Function):
    """Fused Triton Tensor-Core 4D B-Spline Barnes-Hut Octree autograd Function."""

    @staticmethod
    def forward(
        ctx,
        vm_pad: torch.Tensor,          # (H, N_pad, D+1) work_dtype contiguous
        p_dep: torch.Tensor,           # (H, N, 3) fp32 contiguous
        p_qry: torch.Tensor,           # (H, N, 3) fp32 contiguous
        gates_h: torch.Tensor,         # (H, N, L_max) fp32 contiguous
        prior_c: torch.Tensor,         # (H, L_max) fp32 contiguous
        prior_f: torch.Tensor,         # (H, L_max) fp32 contiguous
        fine_scale: torch.Tensor,      # (H, L_max) fp32 contiguous
        n: int,
        fine_start: int,
        ood_gate_decay: float = 0.25,
    ) -> torch.Tensor:
        h, n_pad, dp1 = vm_pad.shape
        dc = dp1 - 1
        work_dtype = vm_pad.dtype
        use_bf16 = (work_dtype == torch.bfloat16)
        num_levels = max(1, (n - 1).bit_length())
        l_max = gates_h.shape[-1]
        has_fine = num_levels > fine_start
        dc_pad = _next_pow2(dc)
        pad_n = n_pad - n

        acc = torch.zeros((h, n, dc), device=vm_pad.device, dtype=torch.float32)

        # Coarse 8-basis is tiny (8 floats) -> exact fast PyTorch for ell = 0 .. fine_start - 1
        phi_dep_c = _bernstein_c_3d_torch(p_dep)  # (H, N, 8) fp32
        phi_qry_c = _bernstein_c_3d_torch(p_qry)  # (H, N, 8) fp32

        # --- Level 0 (B = 1) ---
        if num_levels >= 1 and n >= 2:
            vm_f = vm_pad[:, :n].float()
            y0_val = torch.zeros((h, n, dc), device=vm_pad.device, dtype=torch.float32)
            y0_mass = torch.zeros((h, n, 1), device=vm_pad.device, dtype=torch.float32)
            w1 = (phi_qry_c[:, 1:] * phi_dep_c[:, :-1]).sum(dim=-1, keepdim=True)
            y0_val[:, 1:] = w1 * vm_f[:, :-1, :-1]
            y0_mass[:, 1:] = w1 * vm_f[:, :-1, -1:]
            if n >= 3:
                w2 = (phi_qry_c[:, 2::2] * phi_dep_c[:, 0:n - 2:2]).sum(dim=-1, keepdim=True)
                y0_val[:, 2::2].add_(w2 * vm_f[:, 0:n - 2:2, :-1])
                y0_mass[:, 2::2].add_(w2 * vm_f[:, 0:n - 2:2, -1:])
            y0 = y0_val / (y0_mass + prior_c[:, 0:1, None])
            acc.addcmul_(gates_h[:, :, 0:1], y0)

        # --- Deposit coarse (ell = 1, B = 2) ---
        tree_c = None
        phi_dep_c_pad = (F.pad(phi_dep_c, (0, 0, 0, pad_n)) if pad_n > 0 else phi_dep_c).to(work_dtype).contiguous()
        phi_qry_c_s = F.pad(phi_qry_c, (0, 0, 1, pad_n)).to(work_dtype).contiguous()
        if num_levels >= 2:
            k1 = n_pad // 2
            tree_c = torch.matmul(
                phi_dep_c_pad.view(h, k1, 2, 8).transpose(-1, -2),
                vm_pad.view(h, k1, 2, dp1),
            ).contiguous()

        # --- Fused Triton Fine Deposit (ell = fine_start, ZERO phi_dep_f!) ---
        tree_f = None
        if has_fine:
            bf = 1 << fine_start
            kf = n_pad // bf
            tree_f = torch.empty((h, kf, 64, dp1), device=vm_pad.device, dtype=work_dtype)
            bt_pad = max(16, bf)
            _bspline_deposit_fwd_kernel[(kf, h)](
                p_dep, vm_pad, tree_f,
                n, n_pad, kf,
                dc=dc, dp1=dp1,
                BF=bf, BT_PAD=bt_pad, DC_PAD=dc_pad, USE_BF16=use_bf16,
                num_warps=4, num_stages=2,
            )

        # --- Upward sweep ell = 1 .. num_levels - 1 ---
        for ell in range(1, num_levels):
            b_size = 1 << ell
            start = 2 * b_size - 1
            bucket = min(ell, l_max - 1)
            ood_sc = (ood_gate_decay ** (ell - l_max + 1)) if (ell >= l_max and ood_gate_decay != 1.0) else 1.0

            if start < n and ood_sc != 0.0:
                if has_fine and ell >= fine_start:
                    # Fused Triton coarse + fine query + normalize + blend + gate!
                    k_blocks = tree_f.shape[1]
                    q_max = k_blocks if (n == n_pad) else (k_blocks - 1)
                    n_q = q_max - 1  # q in [2 .. q_max]
                    if n_q > 0:
                        bt = 16 if b_size <= 16 else (32 if b_size == 32 else 64)
                        tiles_per_q = max(1, (b_size + bt - 1) // bt)
                        _fused_level_query_fwd_kernel[(n_q * tiles_per_q, h)](
                            p_qry, tree_c, tree_f, gates_h, prior_c, prior_f, fine_scale, acc,
                            n, k_blocks, b_size, bucket, float(ood_sc), tiles_per_q,
                            dc=dc, dp1=dp1, l_max=l_max,
                            BT=bt, DC_PAD=dc_pad, USE_BF16=use_bf16,
                            num_warps=4, num_stages=2,
                        )
                else:
                    # Coarse-only levels ell = 1 .. fine_start - 1 (tiny 8-basis)
                    raw_c, _ = _query_level_raw(phi_qry_c_s, tree_c, b_size, n, n_pad)
                    y_c, _ = _normalize_fwd(raw_c, prior_c[:, bucket])
                    if ood_sc == 1.0:
                        acc[:, start:n].addcmul_(gates_h[:, start:n, bucket:bucket + 1], y_c)
                    else:
                        acc[:, start:n].addcmul_(gates_h[:, start:n, bucket:bucket + 1], y_c, value=ood_sc)

            if ell + 1 < num_levels:
                tree_c = (tree_c[:, 0::2] + tree_c[:, 1::2]).contiguous()
                if has_fine and ell >= fine_start:
                    tree_f = (tree_f[:, 0::2] + tree_f[:, 1::2]).contiguous()

        ctx.save_for_backward(vm_pad, p_dep, p_qry, gates_h, prior_c, prior_f, fine_scale)
        ctx.n = n
        ctx.fine_start = fine_start
        ctx.ood_gate_decay = ood_gate_decay
        return acc

    @staticmethod
    def backward(ctx, d_acc: torch.Tensor):
        vm_pad, p_dep, p_qry, gates_h, prior_c, prior_f, fine_scale = ctx.saved_tensors
        n = ctx.n
        fine_start = ctx.fine_start
        ood_gate_decay = ctx.ood_gate_decay

        h, n_pad, dp1 = vm_pad.shape
        dc = dp1 - 1
        pad_n = n_pad - n
        work_dtype = vm_pad.dtype
        use_bf16 = (work_dtype == torch.bfloat16)
        num_levels = max(1, (n - 1).bit_length())
        l_max = gates_h.shape[-1]
        has_fine = num_levels > fine_start
        dc_pad = _next_pow2(dc)
        d_acc = d_acc.float().contiguous()

        d_vm_pad = torch.zeros_like(vm_pad, dtype=torch.float32)
        d_p_dep = torch.zeros_like(p_dep, dtype=torch.float32)
        d_p_qry = torch.zeros_like(p_qry, dtype=torch.float32)
        d_gates_h = torch.zeros_like(gates_h, dtype=torch.float32)
        d_prior_c = torch.zeros_like(prior_c, dtype=torch.float32)
        d_prior_f = torch.zeros_like(prior_f, dtype=torch.float32)
        d_fine_scale = torch.zeros_like(fine_scale, dtype=torch.float32)

        phi_dep_c = _bernstein_c_3d_torch(p_dep)  # (H, N, 8) fp32
        phi_qry_c = _bernstein_c_3d_torch(p_qry)  # (H, N, 8) fp32
        phi_dep_c_pad = (F.pad(phi_dep_c, (0, 0, 0, pad_n)) if pad_n > 0 else phi_dep_c).to(work_dtype).contiguous()
        phi_qry_c_s = F.pad(phi_qry_c, (0, 0, 1, pad_n)).to(work_dtype).contiguous()
        d_phi_dep_c_pad = torch.zeros_like(phi_dep_c_pad, dtype=torch.float32)
        d_phi_qry_c_s = torch.zeros_like(phi_qry_c_s, dtype=work_dtype)

        # --- Level 0 backward ---
        if num_levels >= 1 and n >= 2:
            vm_f = vm_pad[:, :n].float()
            y0_val = torch.zeros((h, n, dc), device=vm_pad.device, dtype=torch.float32)
            y0_mass = torch.zeros((h, n, 1), device=vm_pad.device, dtype=torch.float32)
            w1 = (phi_qry_c[:, 1:] * phi_dep_c[:, :-1]).sum(dim=-1, keepdim=True)
            y0_val[:, 1:] = w1 * vm_f[:, :-1, :-1]
            y0_mass[:, 1:] = w1 * vm_f[:, :-1, -1:]
            if n >= 3:
                w2 = (phi_qry_c[:, 2::2] * phi_dep_c[:, 0:n - 2:2]).sum(dim=-1, keepdim=True)
                y0_val[:, 2::2].add_(w2 * vm_f[:, 0:n - 2:2, :-1])
                y0_mass[:, 2::2].add_(w2 * vm_f[:, 0:n - 2:2, -1:])
            inv_d0 = 1.0 / (y0_mass + prior_c[:, 0:1, None])
            y0 = y0_val * inv_d0

            d_gates_h[:, :, 0] = (d_acc * y0).sum(dim=-1)
            d_y0 = d_acc * gates_h[:, :, 0:1]
            d_y0_val = d_y0 * inv_d0
            d_y0_mass = -(d_y0 * y0).sum(dim=-1, keepdim=True) * inv_d0
            d_prior_c[:, 0] = d_y0_mass.sum(dim=(1, 2))

            d_w1 = (d_y0_val[:, 1:] * vm_f[:, :-1, :-1]).sum(dim=-1, keepdim=True) + d_y0_mass[:, 1:] * vm_f[:, :-1, -1:]
            d_vm_pad[:, :n - 1, :-1].add_(d_y0_val[:, 1:] * w1)
            d_vm_pad[:, :n - 1, -1:].add_(d_y0_mass[:, 1:] * w1)
            d_pqc_0 = torch.zeros_like(phi_qry_c)
            d_pqc_0[:, 1:].add_(d_w1 * phi_dep_c[:, :-1])
            d_phi_dep_c_pad[:, :n - 1].add_(d_w1 * phi_qry_c[:, 1:])

            if n >= 3:
                d_w2 = (
                    (d_y0_val[:, 2::2] * vm_f[:, 0:n - 2:2, :-1]).sum(dim=-1, keepdim=True)
                    + d_y0_mass[:, 2::2] * vm_f[:, 0:n - 2:2, -1:]
                )
                d_vm_pad[:, 0:n - 2:2, :-1].add_(d_y0_val[:, 2::2] * w2)
                d_vm_pad[:, 0:n - 2:2, -1:].add_(d_y0_mass[:, 2::2] * w2)
                d_pqc_0[:, 2::2].add_(d_w2 * phi_dep_c[:, 0:n - 2:2])
                d_phi_dep_c_pad[:, 0:n - 2:2].add_(d_w2 * phi_qry_c[:, 2::2])
            d_phi_qry_c_s[:, 1:1 + n].add_(d_pqc_0.to(work_dtype))

        # --- Rebuild compact upward trees ---
        trees_c: list[torch.Tensor | None] = [None] * num_levels
        trees_f: list[torch.Tensor | None] = [None] * num_levels
        if num_levels >= 2:
            k1 = n_pad // 2
            tc = torch.matmul(
                phi_dep_c_pad.view(h, k1, 2, 8).transpose(-1, -2),
                vm_pad.view(h, k1, 2, dp1),
            ).contiguous()
            trees_c[1] = tc
            for ell in range(2, num_levels):
                tc = (tc[:, 0::2] + tc[:, 1::2]).contiguous()
                trees_c[ell] = tc

        if has_fine:
            bf = 1 << fine_start
            kf = n_pad // bf
            tf = torch.empty((h, kf, 64, dp1), device=vm_pad.device, dtype=work_dtype)
            _bspline_deposit_fwd_kernel[(kf, h)](
                p_dep, vm_pad, tf,
                n, n_pad, kf,
                dc=dc, dp1=dp1,
                BF=bf, BT_PAD=max(16, bf), DC_PAD=dc_pad, USE_BF16=use_bf16,
                num_warps=4, num_stages=2,
            )
            trees_f[fine_start] = tf
            for ell in range(fine_start + 1, num_levels):
                tf = (tf[:, 0::2] + tf[:, 1::2]).contiguous()
                trees_f[ell] = tf

        # --- Downward gradient sweep ell = num_levels - 1 .. 1 ---
        d_tree_c = None
        d_tree_f = None
        for ell in range(num_levels - 1, 0, -1):
            b_size = 1 << ell
            start = 2 * b_size - 1
            bucket = min(ell, l_max - 1)
            ood_sc = (ood_gate_decay ** (ell - l_max + 1)) if (ell >= l_max and ood_gate_decay != 1.0) else 1.0

            tc = trees_c[ell]
            if d_tree_c is None:
                d_tree_c = torch.zeros_like(tc, dtype=torch.float32)
            else:
                d_prev = torch.empty(tc.shape, device=tc.device, dtype=torch.float32)
                d_prev[:, 0::2] = d_tree_c
                d_prev[:, 1::2] = d_tree_c
                d_tree_c = d_prev

            use_fine_ell = has_fine and (ell >= fine_start)
            if use_fine_ell:
                tf = trees_f[ell]
                if d_tree_f is None:
                    d_tree_f = torch.zeros_like(tf, dtype=torch.float32)
                else:
                    d_prev_f = torch.empty(tf.shape, device=tf.device, dtype=torch.float32)
                    d_prev_f[:, 0::2] = d_tree_f
                    d_prev_f[:, 1::2] = d_tree_f
                    d_tree_f = d_prev_f

            if start < n and ood_sc != 0.0:
                if use_fine_ell:
                    k_blocks = tf.shape[1]
                    q_max = k_blocks if (n == n_pad) else (k_blocks - 1)
                    n_q = q_max - 1
                    if n_q > 0:
                        bt = 16 if b_size <= 16 else (64 if (use_bf16 and b_size >= 64) else 32)
                        n_pairs = (n_q + 1) // 2
                        if n_pairs * h >= 64:
                            # Zero-atomic paired kernel: plain coalesced stores into d_tree_c / d_tree_f!
                            _fused_level_query_bwd_paired_kernel[(n_pairs, h)](
                                d_acc, p_qry, tc, tf, gates_h, prior_c, prior_f, fine_scale,
                                d_p_qry, d_tree_c, d_tree_f, d_gates_h, d_prior_c, d_prior_f, d_fine_scale,
                                n, k_blocks, b_size, q_max, bucket, float(ood_sc),
                                dc=dc, dp1=dp1, l_max=l_max,
                                BT=bt, DC_PAD=dc_pad, USE_BF16=use_bf16,
                                num_warps=4, num_stages=1 if not use_bf16 else 2,
                            )
                        else:
                            # Top coarse levels (few q blocks, huge b_size): split across SMs
                            target_blocks = max(128, h * 16)
                            chunks_per_q = max(1, min((b_size + bt - 1) // bt, (target_blocks + h * n_q - 1) // (h * n_q)))
                            chunk_len = ((b_size + chunks_per_q - 1) // chunks_per_q + bt - 1) // bt * bt
                            _fused_level_query_bwd_kernel[(n_q * chunks_per_q, h)](
                                d_acc, p_qry, tc, tf, gates_h, prior_c, prior_f, fine_scale,
                                d_p_qry, d_tree_c, d_tree_f, d_gates_h, d_prior_c, d_prior_f, d_fine_scale,
                                n, k_blocks, b_size, bucket, float(ood_sc), chunks_per_q, chunk_len,
                                dc=dc, dp1=dp1, l_max=l_max,
                                BT=bt, DC_PAD=dc_pad, USE_BF16=use_bf16,
                                num_warps=4, num_stages=1 if not use_bf16 else 2,
                            )
                else:
                    # Coarse-only levels ell = 1 .. fine_start - 1
                    d_acc_s = d_acc[:, start:n]
                    g_s = gates_h[:, start:n, bucket:bucket + 1] if ood_sc == 1.0 else (gates_h[:, start:n, bucket:bucket + 1] * ood_sc)
                    raw_c, t_qry_c = _query_level_raw(phi_qry_c_s, tc, b_size, n, n_pad)
                    y_c, inv_dc = _normalize_fwd(raw_c, prior_c[:, bucket])
                    d_gates_h[:, start:n, bucket].add_((d_acc_s * y_c).sum(dim=-1), alpha=ood_sc)
                    d_yc = d_acc_s * g_s
                    d_raw_c, dp_c = _normalize_bwd(d_yc, y_c, inv_dc, work_dtype)
                    d_prior_c[:, bucket].add_(dp_c)
                    d_tc_loc = torch.zeros_like(tc)
                    _backward_level_raw(d_raw_c, phi_qry_c_s, tc, t_qry_c, d_phi_qry_c_s, d_tc_loc, b_size, n, n_pad)
                    d_tree_c.add_(d_tc_loc.float())

            trees_c[ell] = None
            if use_fine_ell:
                trees_f[ell] = None
                if ell == fine_start:
                    bf = 1 << fine_start
                    kf = n_pad // bf
                    _bspline_deposit_bwd_kernel[(kf, h)](
                        p_dep, vm_pad, d_tree_f, d_p_dep, d_vm_pad,
                        n, n_pad, kf,
                        dc=dc, dp1=dp1,
                        BF=bf, BT_PAD=max(16, bf), DC_PAD=dc_pad, USE_BF16=use_bf16,
                        num_warps=4, num_stages=2,
                    )
                    d_tree_f = None

        if num_levels >= 2 and d_tree_c is not None:
            k1 = n_pad // 2
            vm_b1 = vm_pad.view(h, k1, 2, dp1)
            dep_b1 = phi_dep_c_pad.view(h, k1, 2, 8)
            d_tc_w = d_tree_c.to(work_dtype)
            d_dep_c1 = torch.matmul(vm_b1, d_tc_w.transpose(-1, -2)).reshape(h, n_pad, 8)
            d_vm_c1 = torch.matmul(dep_b1, d_tc_w).reshape(h, n_pad, dp1)
            d_phi_dep_c_pad.add_(d_dep_c1.float())
            d_vm_pad.add_(d_vm_c1.float())

        # Backprop coarse 8-basis grads from levels 0..fine_start-1 into d_p_dep and d_p_qry
        d_p_dep.add_(_bernstein_c_3d_bwd_torch(p_dep, d_phi_dep_c_pad[:, :n]))
        d_p_qry.add_(_bernstein_c_3d_bwd_torch(p_qry, d_phi_qry_c_s[:, 1:1 + n].float()))

        return (
            d_vm_pad.to(work_dtype),
            d_p_dep,
            d_p_qry,
            d_gates_h,
            d_prior_c,
            d_prior_f,
            d_fine_scale,
            None,
            None,
            None,
        )


def triton_bspline_octree(
    vm_pad: torch.Tensor,
    p_dep: torch.Tensor,
    p_qry: torch.Tensor,
    gates_h: torch.Tensor,
    prior_c: torch.Tensor,
    prior_f: torch.Tensor,
    fine_scale: torch.Tensor,
    n: int,
    fine_start: int,
    ood_gate_decay: float = 0.25,
) -> torch.Tensor:
    """Entry point with automatic chart-axis chunking for >256 MB fine trees."""
    h, n_pad, dp1 = vm_pad.shape
    num_levels = max(1, (n - 1).bit_length())
    has_f = num_levels > fine_start

    chunk_h = h
    if h > 1 and has_f:
        per_chart_tree_bytes = (n_pad >> fine_start) * 64 * dp1 * vm_pad.element_size()
        if h * per_chart_tree_bytes > 256_000_000:
            chunk_h = max(1, 256_000_000 // max(1, per_chart_tree_bytes))

    if chunk_h >= h:
        return _TritonBSpline4DOctree.apply(
            vm_pad, p_dep, p_qry, gates_h, prior_c, prior_f, fine_scale,
            n, fine_start, ood_gate_decay,
        )

    parts = []
    for hs in range(0, h, chunk_h):
        he = min(h, hs + chunk_h)
        parts.append(_TritonBSpline4DOctree.apply(
            vm_pad[hs:he].contiguous(),
            p_dep[hs:he].contiguous(),
            p_qry[hs:he].contiguous(),
            gates_h[hs:he].contiguous(),
            prior_c[hs:he].contiguous(),
            prior_f[hs:he].contiguous(),
            fine_scale[hs:he].contiguous(),
            n, fine_start, ood_gate_decay,
        ))
    return torch.cat(parts, dim=0)
