"""Fused chart-major (H, N, ...) 4D Bernstein Deposit + Barnes-Hut Multi-Resolution Query.

Eliminates per-level F.pad / .permute() copies, skips empty q={0,1} blocks, reduces the
boundary block q=K to a single token vector-matrix product, and collapses the 14-level
autograd tape into a single custom torch.autograd.Function with ~80x lower saved memory.

Mathematically identical to the reference _forward_single_doc in V2/orbn_v2.py.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


def _build_t_qry_main(tree: torch.Tensor) -> torch.Tensor:
    """Build contiguous query states T_qry[q] for q = 2 .. K - 1 (K2 = K - 2 blocks).

    tree: (H, K, M, D+1) with K >= 4 even -> returns (H, K - 2, M, D+1).
      q=2 (idx 0): tree[:, 0]
      q=3 (idx 1): tree[:, 1] + tree[:, 0]
      q=4 (idx 2): tree[:, 2]
      q=5 (idx 3): tree[:, 3] + tree[:, 2]
    """
    k2 = tree.shape[1] - 2
    t_qry = tree[:, :k2].clone()
    if k2 >= 2:
        t_qry[:, 1::2].add_(tree[:, 0:k2 - 1:2])
    return t_qry


def _query_level_raw(
    phi_qry_s: torch.Tensor,
    tree: torch.Tensor,
    b_size: int,
    n: int,
    n_pad: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute raw [val, mass] for active tokens t in [start, n) where start = 2*b_size - 1.

    Returns (raw_active, t_qry_main) where raw_active has shape (H, n - start, D+1).
    """
    h, k, m, dp1 = tree.shape
    start = 2 * b_size - 1
    k2 = k - 2
    t_qry_main = None

    has_last = (n == n_pad)
    t_main_end = min(n, n_pad - 1)
    n_main = max(0, t_main_end - start)

    if k2 > 0 and n_main > 0:
        t_qry_main = _build_t_qry_main(tree)  # (H, K2, M, D+1)
        qry_main = phi_qry_s[:, 2 * b_size:n_pad, :].view(h, k2, b_size, m)
        raw_main = torch.matmul(qry_main, t_qry_main).reshape(h, k2 * b_size, dp1)
        if n_main < k2 * b_size:
            raw_main = raw_main[:, :n_main]
        if has_last:
            raw_last = torch.matmul(phi_qry_s[:, n_pad:n_pad + 1, :], tree[:, k - 2])  # (H, 1, D+1)
            raw = torch.cat((raw_main, raw_last), dim=1)
        else:
            raw = raw_main
    elif has_last:
        # Top level (K == 2, B == n_pad // 2): only the single last token t = n_pad - 1 is active!
        raw = torch.matmul(phi_qry_s[:, n_pad:n_pad + 1, :], tree[:, k - 2])  # (H, 1, D+1)
    else:
        raw = phi_qry_s.new_empty((h, 0, dp1))
    return raw, t_qry_main


def _backward_level_raw(
    d_raw: torch.Tensor,
    phi_qry_s: torch.Tensor,
    tree: torch.Tensor,
    t_qry_main: torch.Tensor | None,
    d_phi_qry_s: torch.Tensor,
    d_tree: torch.Tensor,
    b_size: int,
    n: int,
    n_pad: int,
) -> None:
    """In-place backward of _query_level_raw into d_phi_qry_s and d_tree."""
    h, k, m, dp1 = tree.shape
    start = 2 * b_size - 1
    k2 = k - 2
    has_last = (n == n_pad)
    t_main_end = min(n, n_pad - 1)
    n_main = max(0, t_main_end - start)

    if has_last:
        d_raw_last = d_raw[:, -1:]  # (H, 1, D+1)
        d_phi_qry_s[:, n_pad:n_pad + 1].add_(
            torch.matmul(d_raw_last, tree[:, k - 2].transpose(-1, -2))
        )
        d_tree[:, k - 2].add_(
            torch.matmul(phi_qry_s[:, n_pad:n_pad + 1].transpose(-1, -2), d_raw_last)
        )
        d_raw_main_s = d_raw[:, :-1]
    else:
        d_raw_main_s = d_raw

    if k2 > 0 and n_main > 0:
        if n_main < k2 * b_size:
            d_raw_main_s = F.pad(d_raw_main_s, (0, 0, 0, k2 * b_size - n_main))
        d_raw_b = d_raw_main_s.view(h, k2, b_size, dp1)
        qry_main = phi_qry_s[:, 2 * b_size:n_pad, :].view(h, k2, b_size, m)
        d_qry_b = torch.matmul(d_raw_b, t_qry_main.transpose(-1, -2))
        d_phi_qry_s[:, 2 * b_size:n_pad].add_(d_qry_b.reshape(h, k2 * b_size, m))
        d_t_qry = torch.matmul(qry_main.transpose(-1, -2), d_raw_b)  # (H, K2, M, D+1)
        d_tree[:, :k2].add_(d_t_qry)
        if k2 >= 2:
            d_tree[:, 0:k2 - 1:2].add_(d_t_qry[:, 1::2])


def _normalize_fwd(raw: torch.Tensor, prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """raw: (H, L, D+1), prior: (H,) -> (y: (H, L, D) fp32, inv_denom: (H, L, 1) fp32)."""
    val = raw[..., :-1].float()
    mass = raw[..., -1:].float()
    inv_d = 1.0 / (mass + prior[:, None, None])
    return val * inv_d, inv_d


def _normalize_bwd(
    d_y: torch.Tensor,
    y: torch.Tensor,
    inv_d: torch.Tensor,
    work_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact backward of y = val / (mass + prior).

    Returns (d_raw: (H, L, D+1) in work_dtype, d_prior: (H,) in fp32).
    """
    h, l, d = d_y.shape
    d_raw = torch.empty((h, l, d + 1), device=d_y.device, dtype=work_dtype)
    d_raw[..., :-1] = (d_y * inv_d).to(work_dtype)
    d_mass = -(d_y * y).sum(dim=-1, keepdim=True) * inv_d
    d_raw[..., -1:] = d_mass.to(work_dtype)
    d_prior = d_mass.sum(dim=(1, 2))
    return d_raw, d_prior


class _FusedBarnesHut4DOctree(torch.autograd.Function):
    """Single-function forward & backward for the full multi-level 4D Bernstein octree.

    Supports optional 3rd ultra-fine spatial tier (e.g., 5^3=125 at ell >= ultra_start)
    for density-matched long-range refinement.
    """

    @staticmethod
    def forward(
        ctx,
        vm_pad: torch.Tensor,          # (H, N_pad, D+1) work_dtype
        phi_dep_c_pad: torch.Tensor,   # (H, N_pad, 8)   work_dtype
        phi_qry_c_s: torch.Tensor,     # (H, N_pad+1, 8) work_dtype (shifted by +1)
        phi_dep_f_pad: torch.Tensor,   # (H, N_pad, 64)  work_dtype (or empty)
        phi_qry_f_s: torch.Tensor,     # (H, N_pad+1, 64) work_dtype (or empty)
        phi_dep_u_pad: torch.Tensor,   # (H, N_pad, M_u) work_dtype (or empty)
        phi_qry_u_s: torch.Tensor,     # (H, N_pad+1, M_u) work_dtype (or empty)
        gates_h: torch.Tensor,         # (H, n, L_max)   fp32
        prior_c: torch.Tensor,         # (H, L_max)      fp32
        prior_f: torch.Tensor,         # (H, L_max)      fp32
        prior_u: torch.Tensor,         # (H, L_max)      fp32 (or empty)
        fine_scale: torch.Tensor,      # (H, L_max)      fp32
        ultra_scale: torch.Tensor,     # (H, L_max)      fp32 (or empty)
        n: int,
        fine_start: int,
        ultra_start: int,
        save_raw: bool = True,
        ood_gate_decay: float = 0.25,
    ) -> torch.Tensor:
        h, n_pad, dp1 = vm_pad.shape
        dc = dp1 - 1
        num_levels = max(1, (n - 1).bit_length())
        l_max = gates_h.shape[-1]
        has_fine = (num_levels > fine_start) and (phi_dep_f_pad.numel() > 0)
        has_ultra = (ultra_start > 0) and (num_levels > ultra_start) and (phi_dep_u_pad.numel() > 0)
        m_u = phi_dep_u_pad.shape[-1] if has_ultra else 0

        acc = torch.zeros((h, n, dc), device=vm_pad.device, dtype=torch.float32)

        # --- Level 0 (B = 1): exact algebraic shortcut ---
        if num_levels >= 1 and n >= 2:
            pqc = phi_qry_c_s[:, 1:1 + n].float()
            pdc = phi_dep_c_pad[:, :n].float()
            vm_f = vm_pad[:, :n].float()
            y0_val = torch.zeros((h, n, dc), device=vm_pad.device, dtype=torch.float32)
            y0_mass = torch.zeros((h, n, 1), device=vm_pad.device, dtype=torch.float32)
            w1 = (pqc[:, 1:] * pdc[:, :-1]).sum(dim=-1, keepdim=True)
            y0_val[:, 1:] = w1 * vm_f[:, :-1, :-1]
            y0_mass[:, 1:] = w1 * vm_f[:, :-1, -1:]
            if n >= 3:
                w2 = (pqc[:, 2::2] * pdc[:, 0:n - 2:2]).sum(dim=-1, keepdim=True)
                y0_val[:, 2::2].add_(w2 * vm_f[:, 0:n - 2:2, :-1])
                y0_mass[:, 2::2].add_(w2 * vm_f[:, 0:n - 2:2, -1:])
            y0 = y0_val / (y0_mass + prior_c[:, 0:1, None])
            acc.addcmul_(gates_h[:, :, 0:1], y0)

        # --- Deposit coarse (ell = 1, B = 2) ---
        tree_c = None
        if num_levels >= 2:
            k1 = n_pad // 2
            tree_c = torch.matmul(
                phi_dep_c_pad.view(h, k1, 2, 8).transpose(-1, -2),
                vm_pad.view(h, k1, 2, dp1),
            )

        # --- Deposit fine (ell = fine_start, B = 2^fine_start) ---
        tree_f = None
        if has_fine:
            bf = 1 << fine_start
            kf = n_pad // bf
            tree_f = torch.matmul(
                phi_dep_f_pad.view(h, kf, bf, 64).transpose(-1, -2),
                vm_pad.view(h, kf, bf, dp1),
            )

        # --- Deposit ultra-fine (ell = ultra_start, B = 2^ultra_start) ---
        tree_u = None
        if has_ultra:
            bu = 1 << ultra_start
            ku = n_pad // bu
            tree_u = torch.matmul(
                phi_dep_u_pad.view(h, ku, bu, m_u).transpose(-1, -2),
                vm_pad.view(h, ku, bu, dp1),
            )

        saved_raw_c: list[torch.Tensor | None] = [None] * num_levels
        saved_raw_f: list[torch.Tensor | None] = [None] * num_levels
        saved_raw_u: list[torch.Tensor | None] = [None] * num_levels

        # --- Upward sweep ell = 1 .. num_levels - 1 ---
        for ell in range(1, num_levels):
            b_size = 1 << ell
            start = 2 * b_size - 1
            bucket = min(ell, l_max - 1)
            ood_sc = (ood_gate_decay ** (ell - l_max + 1)) if (ell >= l_max and ood_gate_decay != 1.0) else 1.0
            if start < n and ood_sc != 0.0:
                raw_c, _ = _query_level_raw(phi_qry_c_s, tree_c, b_size, n, n_pad)
                if save_raw:
                    saved_raw_c[ell] = raw_c
                y_c, _ = _normalize_fwd(raw_c, prior_c[:, bucket])
                if has_fine and ell >= fine_start:
                    raw_f, _ = _query_level_raw(phi_qry_f_s, tree_f, b_size, n, n_pad)
                    if save_raw:
                        saved_raw_f[ell] = raw_f
                    y_f, _ = _normalize_fwd(raw_f, prior_f[:, bucket])
                    fs = fine_scale[:, bucket:bucket + 1, None]
                    y_ell = y_c + fs * (y_f - y_c)
                    if has_ultra and ell >= ultra_start:
                        raw_u, _ = _query_level_raw(phi_qry_u_s, tree_u, b_size, n, n_pad)
                        if save_raw:
                            saved_raw_u[ell] = raw_u
                        y_u, _ = _normalize_fwd(raw_u, prior_u[:, bucket])
                        us = ultra_scale[:, bucket:bucket + 1, None]
                        y_ell = y_ell + us * (y_u - y_f)
                else:
                    y_ell = y_c
                if ood_sc == 1.0:
                    acc[:, start:n].addcmul_(gates_h[:, start:n, bucket:bucket + 1], y_ell)
                else:
                    acc[:, start:n].addcmul_(gates_h[:, start:n, bucket:bucket + 1], y_ell, value=ood_sc)

            if ell + 1 < num_levels:
                tree_c = tree_c[:, 0::2] + tree_c[:, 1::2]
                if has_fine and ell >= fine_start:
                    tree_f = tree_f[:, 0::2] + tree_f[:, 1::2]
                if has_ultra and ell >= ultra_start:
                    tree_u = tree_u[:, 0::2] + tree_u[:, 1::2]

        ctx.save_for_backward(
            vm_pad, phi_dep_c_pad, phi_qry_c_s, phi_dep_f_pad, phi_qry_f_s,
            phi_dep_u_pad, phi_qry_u_s, gates_h, prior_c, prior_f, prior_u,
            fine_scale, ultra_scale,
        )
        ctx.saved_raw_c = saved_raw_c
        ctx.saved_raw_f = saved_raw_f
        ctx.saved_raw_u = saved_raw_u
        ctx.n = n
        ctx.fine_start = fine_start
        ctx.ultra_start = ultra_start
        ctx.save_raw = save_raw
        ctx.ood_gate_decay = ood_gate_decay
        return acc

    @staticmethod
    def backward(ctx, d_acc: torch.Tensor):
        (
            vm_pad, phi_dep_c_pad, phi_qry_c_s, phi_dep_f_pad, phi_qry_f_s,
            phi_dep_u_pad, phi_qry_u_s, gates_h, prior_c, prior_f, prior_u,
            fine_scale, ultra_scale,
        ) = ctx.saved_tensors
        saved_raw_c = ctx.saved_raw_c
        saved_raw_f = ctx.saved_raw_f
        saved_raw_u = ctx.saved_raw_u
        n = ctx.n
        fine_start = ctx.fine_start
        ultra_start = ctx.ultra_start
        save_raw = ctx.save_raw
        ood_gate_decay = ctx.ood_gate_decay
        h, n_pad, dp1 = vm_pad.shape
        dc = dp1 - 1
        work_dtype = vm_pad.dtype
        num_levels = max(1, (n - 1).bit_length())
        l_max = gates_h.shape[-1]
        has_fine = (num_levels > fine_start) and (phi_dep_f_pad.numel() > 0)
        has_ultra = (ultra_start > 0) and (num_levels > ultra_start) and (phi_dep_u_pad.numel() > 0)
        m_u = phi_dep_u_pad.shape[-1] if has_ultra else 0
        d_acc = d_acc.float()

        d_vm_pad = torch.zeros_like(vm_pad, dtype=torch.float32)
        d_phi_dep_c_pad = torch.zeros_like(phi_dep_c_pad, dtype=torch.float32)
        d_phi_qry_c_s = torch.zeros_like(phi_qry_c_s, dtype=work_dtype)
        d_phi_dep_f_pad = torch.zeros_like(phi_dep_f_pad, dtype=work_dtype) if has_fine else None
        d_phi_qry_f_s = torch.zeros_like(phi_qry_f_s, dtype=work_dtype) if has_fine else None
        d_phi_dep_u_pad = torch.zeros_like(phi_dep_u_pad, dtype=work_dtype) if has_ultra else None
        d_phi_qry_u_s = torch.zeros_like(phi_qry_u_s, dtype=work_dtype) if has_ultra else None
        d_gates_h = torch.zeros_like(gates_h)
        d_prior_c = torch.zeros_like(prior_c)
        d_prior_f = torch.zeros_like(prior_f)
        d_prior_u = torch.zeros_like(prior_u) if has_ultra else None
        d_fine_scale = torch.zeros_like(fine_scale)
        d_ultra_scale = torch.zeros_like(ultra_scale) if has_ultra else None

        # --- Level 0 backward (exact) ---
        if num_levels >= 1 and n >= 2:
            pqc = phi_qry_c_s[:, 1:1 + n].float()
            pdc = phi_dep_c_pad[:, :n].float()
            vm_f = vm_pad[:, :n].float()
            y0_val = torch.zeros((h, n, dc), device=vm_pad.device, dtype=torch.float32)
            y0_mass = torch.zeros((h, n, 1), device=vm_pad.device, dtype=torch.float32)
            w1 = (pqc[:, 1:] * pdc[:, :-1]).sum(dim=-1, keepdim=True)
            y0_val[:, 1:] = w1 * vm_f[:, :-1, :-1]
            y0_mass[:, 1:] = w1 * vm_f[:, :-1, -1:]
            if n >= 3:
                w2 = (pqc[:, 2::2] * pdc[:, 0:n - 2:2]).sum(dim=-1, keepdim=True)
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
            d_pqc_0 = torch.zeros_like(pqc)
            d_pqc_0[:, 1:].add_(d_w1 * pdc[:, :-1])
            d_phi_dep_c_pad[:, :n - 1].add_(d_w1 * pqc[:, 1:])

            if n >= 3:
                d_w2 = (
                    (d_y0_val[:, 2::2] * vm_f[:, 0:n - 2:2, :-1]).sum(dim=-1, keepdim=True)
                    + d_y0_mass[:, 2::2] * vm_f[:, 0:n - 2:2, -1:]
                )
                d_vm_pad[:, 0:n - 2:2, :-1].add_(d_y0_val[:, 2::2] * w2)
                d_vm_pad[:, 0:n - 2:2, -1:].add_(d_y0_mass[:, 2::2] * w2)
                d_pqc_0[:, 2::2].add_(d_w2 * pdc[:, 0:n - 2:2])
                d_phi_dep_c_pad[:, 0:n - 2:2].add_(d_w2 * pqc[:, 2::2])
            d_phi_qry_c_s[:, 1:1 + n].add_(d_pqc_0.to(work_dtype))

        # --- Rebuild compact upward trees ---
        trees_c: list[torch.Tensor | None] = [None] * num_levels
        trees_f: list[torch.Tensor | None] = [None] * num_levels
        trees_u: list[torch.Tensor | None] = [None] * num_levels
        if num_levels >= 2:
            k1 = n_pad // 2
            tc = torch.matmul(
                phi_dep_c_pad.view(h, k1, 2, 8).transpose(-1, -2),
                vm_pad.view(h, k1, 2, dp1),
            )
            trees_c[1] = tc
            for ell in range(2, num_levels):
                tc = tc[:, 0::2] + tc[:, 1::2]
                trees_c[ell] = tc

        if has_fine:
            bf = 1 << fine_start
            kf = n_pad // bf
            tf = torch.matmul(
                phi_dep_f_pad.view(h, kf, bf, 64).transpose(-1, -2),
                vm_pad.view(h, kf, bf, dp1),
            )
            trees_f[fine_start] = tf
            for ell in range(fine_start + 1, num_levels):
                tf = tf[:, 0::2] + tf[:, 1::2]
                trees_f[ell] = tf

        if has_ultra:
            bu = 1 << ultra_start
            ku = n_pad // bu
            tu = torch.matmul(
                phi_dep_u_pad.view(h, ku, bu, m_u).transpose(-1, -2),
                vm_pad.view(h, ku, bu, dp1),
            )
            trees_u[ultra_start] = tu
            for ell in range(ultra_start + 1, num_levels):
                tu = tu[:, 0::2] + tu[:, 1::2]
                trees_u[ell] = tu

        # --- Downward gradient sweep ell = num_levels - 1 .. 1 ---
        d_tree_c = None
        d_tree_f = None
        d_tree_u = None
        for ell in range(num_levels - 1, 0, -1):
            b_size = 1 << ell
            start = 2 * b_size - 1
            bucket = min(ell, l_max - 1)
            tc = trees_c[ell]
            if d_tree_c is None:
                d_tree_c = torch.zeros_like(tc)
            else:
                d_prev = torch.empty_like(tc)
                d_prev[:, 0::2] = d_tree_c
                d_prev[:, 1::2] = d_tree_c
                d_tree_c = d_prev

            use_fine_ell = has_fine and (ell >= fine_start)
            use_ultra_ell = has_ultra and (ell >= ultra_start)
            if use_fine_ell:
                tf = trees_f[ell]
                if d_tree_f is None:
                    d_tree_f = torch.zeros_like(tf)
                else:
                    d_prev_f = torch.empty_like(tf)
                    d_prev_f[:, 0::2] = d_tree_f
                    d_prev_f[:, 1::2] = d_tree_f
                    d_tree_f = d_prev_f

            if use_ultra_ell:
                tu = trees_u[ell]
                if d_tree_u is None:
                    d_tree_u = torch.zeros_like(tu)
                else:
                    d_prev_u = torch.empty_like(tu)
                    d_prev_u[:, 0::2] = d_tree_u
                    d_prev_u[:, 1::2] = d_tree_u
                    d_tree_u = d_prev_u

            ood_sc = (ood_gate_decay ** (ell - l_max + 1)) if (ell >= l_max and ood_gate_decay != 1.0) else 1.0
            if start < n and ood_sc != 0.0:
                d_acc_s = d_acc[:, start:n]
                g_s = gates_h[:, start:n, bucket:bucket + 1] if ood_sc == 1.0 else (gates_h[:, start:n, bucket:bucket + 1] * ood_sc)
                k2 = tc.shape[1] - 2
                if save_raw and saved_raw_c[ell] is not None:
                    raw_c = saved_raw_c[ell]
                    saved_raw_c[ell] = None
                    t_qry_c = _build_t_qry_main(tc) if (k2 > 0 and min(n, n_pad - 1) > start) else None
                else:
                    raw_c, t_qry_c = _query_level_raw(phi_qry_c_s, tc, b_size, n, n_pad)
                y_c, inv_dc = _normalize_fwd(raw_c, prior_c[:, bucket])

                if use_fine_ell:
                    if save_raw and saved_raw_f[ell] is not None:
                        raw_f = saved_raw_f[ell]
                        saved_raw_f[ell] = None
                        t_qry_f = _build_t_qry_main(tf) if (k2 > 0 and min(n, n_pad - 1) > start) else None
                    else:
                        raw_f, t_qry_f = _query_level_raw(phi_qry_f_s, tf, b_size, n, n_pad)
                    y_f, inv_df = _normalize_fwd(raw_f, prior_f[:, bucket])
                    fs = fine_scale[:, bucket:bucket + 1, None]
                    diff_fc = y_f - y_c
                    y_ell = y_c + fs * diff_fc

                    if use_ultra_ell:
                        if save_raw and saved_raw_u[ell] is not None:
                            raw_u = saved_raw_u[ell]
                            saved_raw_u[ell] = None
                            t_qry_u = _build_t_qry_main(tu) if (k2 > 0 and min(n, n_pad - 1) > start) else None
                        else:
                            raw_u, t_qry_u = _query_level_raw(phi_qry_u_s, tu, b_size, n, n_pad)
                        y_u, inv_du = _normalize_fwd(raw_u, prior_u[:, bucket])
                        us = ultra_scale[:, bucket:bucket + 1, None]
                        diff_uf = y_u - y_f
                        y_ell = y_ell + us * diff_uf

                        d_gates_h[:, start:n, bucket].add_((d_acc_s * y_ell).sum(dim=-1), alpha=ood_sc)
                        d_yell = d_acc_s * g_s
                        d_ultra_scale[:, bucket].add_((d_yell * diff_uf).sum(dim=(1, 2)))
                        d_fine_scale[:, bucket].add_((d_yell * diff_fc).sum(dim=(1, 2)))
                        d_yu = d_yell * us
                        d_yf = d_yell * (fs - us)
                        d_yc = d_yell * (1.0 - fs)

                        d_raw_u, dp_u = _normalize_bwd(d_yu, y_u, inv_du, work_dtype)
                        d_prior_u[:, bucket].add_(dp_u)
                        _backward_level_raw(d_raw_u, phi_qry_u_s, tu, t_qry_u, d_phi_qry_u_s, d_tree_u, b_size, n, n_pad)
                    else:
                        d_gates_h[:, start:n, bucket].add_((d_acc_s * y_ell).sum(dim=-1), alpha=ood_sc)
                        d_yell = d_acc_s * g_s
                        d_fine_scale[:, bucket].add_((d_yell * diff_fc).sum(dim=(1, 2)))
                        d_yf = d_yell * fs
                        d_yc = d_yell * (1.0 - fs)

                    d_raw_f, dp_f = _normalize_bwd(d_yf, y_f, inv_df, work_dtype)
                    d_prior_f[:, bucket].add_(dp_f)
                    _backward_level_raw(d_raw_f, phi_qry_f_s, tf, t_qry_f, d_phi_qry_f_s, d_tree_f, b_size, n, n_pad)
                else:
                    d_gates_h[:, start:n, bucket].add_((d_acc_s * y_c).sum(dim=-1), alpha=ood_sc)
                    d_yc = d_acc_s * g_s

                d_raw_c, dp_c = _normalize_bwd(d_yc, y_c, inv_dc, work_dtype)
                d_prior_c[:, bucket].add_(dp_c)
                _backward_level_raw(d_raw_c, phi_qry_c_s, tc, t_qry_c, d_phi_qry_c_s, d_tree_c, b_size, n, n_pad)

            trees_c[ell] = None
            if use_ultra_ell:
                trees_u[ell] = None
                if ell == ultra_start:
                    bu = 1 << ultra_start
                    ku = n_pad // bu
                    vm_bu = vm_pad.view(h, ku, bu, dp1)
                    dep_bu = phi_dep_u_pad.view(h, ku, bu, m_u)
                    d_phi_dep_u_pad = torch.matmul(vm_bu, d_tree_u.transpose(-1, -2)).reshape(h, n_pad, m_u)
                    d_vm_u = torch.matmul(dep_bu, d_tree_u).reshape(h, n_pad, dp1)
                    d_vm_pad.add_(d_vm_u.float())
                    d_tree_u = None
            if use_fine_ell:
                trees_f[ell] = None
                if ell == fine_start:
                    bf = 1 << fine_start
                    kf = n_pad // bf
                    vm_bf = vm_pad.view(h, kf, bf, dp1)
                    dep_bf = phi_dep_f_pad.view(h, kf, bf, 64)
                    d_phi_dep_f_pad = torch.matmul(vm_bf, d_tree_f.transpose(-1, -2)).reshape(h, n_pad, 64)
                    d_vm_f = torch.matmul(dep_bf, d_tree_f).reshape(h, n_pad, dp1)
                    d_vm_pad.add_(d_vm_f.float())
                    d_tree_f = None

        if num_levels >= 2 and d_tree_c is not None:
            k1 = n_pad // 2
            vm_b1 = vm_pad.view(h, k1, 2, dp1)
            dep_b1 = phi_dep_c_pad.view(h, k1, 2, 8)
            d_dep_c1 = torch.matmul(vm_b1, d_tree_c.transpose(-1, -2)).reshape(h, n_pad, 8)
            d_vm_c1 = torch.matmul(dep_b1, d_tree_c).reshape(h, n_pad, dp1)
            d_phi_dep_c_pad.add_(d_dep_c1.float())
            d_vm_pad.add_(d_vm_c1.float())

        return (
            d_vm_pad.to(work_dtype),
            d_phi_dep_c_pad.to(work_dtype),
            d_phi_qry_c_s,
            d_phi_dep_f_pad,
            d_phi_qry_f_s,
            d_phi_dep_u_pad,
            d_phi_qry_u_s,
            d_gates_h,
            d_prior_c,
            d_prior_f,
            d_prior_u,
            d_fine_scale,
            d_ultra_scale,
            None,
            None,
            None,
            None,
            None,
        )


def fused_barnes_hut_octree(
    vm_pad: torch.Tensor,
    phi_dep_c_pad: torch.Tensor,
    phi_qry_c_s: torch.Tensor,
    phi_dep_f_pad: torch.Tensor,
    phi_qry_f_s: torch.Tensor,
    gates_h: torch.Tensor,
    prior_c: torch.Tensor,
    prior_f: torch.Tensor,
    fine_scale: torch.Tensor,
    n: int,
    fine_start: int,
    save_raw: bool = True,
    *,
    phi_dep_u_pad: torch.Tensor | None = None,
    phi_qry_u_s: torch.Tensor | None = None,
    prior_u: torch.Tensor | None = None,
    ultra_scale: torch.Tensor | None = None,
    ultra_start: int = 0,
    ood_gate_decay: float = 0.25,
) -> torch.Tensor:
    empty_w = vm_pad.new_empty((0,))
    empty_f = gates_h.new_empty((0,))
    has_u = (ultra_start > 0) and (phi_dep_u_pad is not None) and (phi_dep_u_pad.numel() > 0)
    h, n_pad, dp1 = vm_pad.shape
    num_levels = max(1, (n - 1).bit_length())
    has_f = (num_levels > fine_start) and (phi_dep_f_pad.numel() > 0)

    # Charts h = 0..H-1 are 100% independent inside the 4D octree; chunking along H when the
    # fine tree exceeds 256 MB keeps 64K-128K multi-layer backward peak VRAM low with zero extra FLOPs.
    chunk_h = h
    if h > 1 and has_f:
        per_chart_tree_bytes = (n_pad >> fine_start) * 64 * dp1 * vm_pad.element_size()
        if h * per_chart_tree_bytes > 256_000_000:
            chunk_h = max(1, 256_000_000 // max(1, per_chart_tree_bytes))

    if chunk_h >= h:
        return _FusedBarnesHut4DOctree.apply(
            vm_pad,
            phi_dep_c_pad,
            phi_qry_c_s,
            phi_dep_f_pad,
            phi_qry_f_s,
            empty_w if not has_u else phi_dep_u_pad,
            empty_w if not has_u else phi_qry_u_s,
            gates_h,
            prior_c,
            prior_f,
            empty_f if not has_u else prior_u,
            fine_scale,
            empty_f if not has_u else ultra_scale,
            n,
            fine_start,
            ultra_start,
            save_raw,
            ood_gate_decay,
        )

    parts = []
    for hs in range(0, h, chunk_h):
        he = min(h, hs + chunk_h)
        parts.append(_FusedBarnesHut4DOctree.apply(
            vm_pad[hs:he],
            phi_dep_c_pad[hs:he],
            phi_qry_c_s[hs:he],
            phi_dep_f_pad[hs:he],
            phi_qry_f_s[hs:he],
            empty_w if not has_u else phi_dep_u_pad[hs:he],
            empty_w if not has_u else phi_qry_u_s[hs:he],
            gates_h[hs:he],
            prior_c[hs:he],
            prior_f[hs:he],
            empty_f if not has_u else prior_u[hs:he],
            fine_scale[hs:he],
            empty_f if not has_u else ultra_scale[hs:he],
            n,
            fine_start,
            ultra_start,
            save_raw,
            ood_gate_decay,
        ))
    return torch.cat(parts, dim=0)
