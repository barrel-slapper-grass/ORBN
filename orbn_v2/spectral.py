"""Self-contained SVD-free Spectral Effective Rank & SpectralHingeLoss for ORBN v2.

Provides:
  - smooth_effective_rank(X, tau): C^infty trace-rank tr(G (G + tau^2 I)^{-1}) with closed-form backward.
  - spectral_audit(residual_3d, ...): 3-party star-contraction spectral price audit.
  - SpectralHingeLoss: parameter-free smooth leaky spectral hinge over refinement residuals.
  - profile_octree_spectral_rank(model, input_ids, ...): read-only layer/level/chart diagnostic
    profiler for adaptive refinement allocation, low-rank compression, and chart diversity audits.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def _smooth_effective_rank_reference(x: torch.Tensor, tau: float) -> torch.Tensor:
    xd = x.double()
    m, n = xd.shape[-2], xd.shape[-1]
    if m <= n:
        g = xd @ xd.transpose(-1, -2)
        size = m
    else:
        g = xd.transpose(-1, -2) @ xd
        size = n
    tau2 = float(tau) * float(tau)
    eye = torch.eye(size, device=xd.device, dtype=torch.float64)
    chol = torch.linalg.cholesky(g + tau2 * eye)
    sol = torch.cholesky_solve(g, chol)
    return torch.diagonal(sol, dim1=-2, dim2=-1).sum(dim=-1).clamp(min=0.0, max=float(size)).to(dtype=x.dtype)


class _SmoothEffectiveRank(torch.autograd.Function):
    """SVD-free C^infty smooth rank tr(G (G + tau^2 I)^{-1}) with closed-form backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, tau: float) -> torch.Tensor:
        xd = x.double()
        m, n = xd.shape[-2], xd.shape[-1]
        tall = m > n
        g = (xd.transpose(-1, -2) @ xd) if tall else (xd @ xd.transpose(-1, -2))
        size = n if tall else m
        tau2 = float(tau) * float(tau)
        eye = torch.eye(size, device=xd.device, dtype=torch.float64)
        chol = torch.linalg.cholesky(g + tau2 * eye)
        sol = torch.cholesky_solve(g, chol)
        r_tilde = torch.diagonal(sol, dim1=-2, dim2=-1).sum(dim=-1).clamp(min=0.0, max=float(size))
        ctx.save_for_backward(x, chol)
        ctx.tau = float(tau)
        ctx.tall = tall
        ctx.out_dtype = x.dtype
        return r_tilde.to(dtype=x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, chol = ctx.saved_tensors
        tau = ctx.tau
        if torch.is_grad_enabled():
            out = _smooth_effective_rank_reference(x, tau)
            grad_x = torch.autograd.grad(out, x, grad_output, create_graph=True)[0]
            return grad_x, None
        xd = x.double()
        tau2 = tau * tau
        if ctx.tall:
            xt = xd.transpose(-1, -2)
            b = torch.cholesky_solve(xt, chol)
            c = torch.cholesky_solve(b, chol).transpose(-1, -2)
        else:
            b = torch.cholesky_solve(xd, chol)
            c = torch.cholesky_solve(b, chol)
        scale = (2.0 * tau2 * grad_output.double())[..., None, None]
        return (scale * c).to(dtype=ctx.out_dtype), None


def smooth_effective_rank(x: torch.Tensor, tau: float) -> torch.Tensor:
    """Differentiable SVD-free effective rank sum_i sigma_i^2 / (sigma_i^2 + tau^2).

    Accepts tensors of shape [..., m, n] on CUDA or CPU. Runs Gram + Cholesky in
    float64 to prevent float32 squaring cancellation and repeated-singular-value NaNs.
    """
    if x.ndim < 2 or not x.is_floating_point():
        raise ValueError('expected floating tensor with shape [..., m, n]')
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError('tau must be finite and positive')
    if x.shape[-2] == 0 or x.shape[-1] == 0:
        return x.new_zeros(x.shape[:-2])
    with torch.autocast(device_type=x.device.type, enabled=False):
        return _SmoothEffectiveRank.apply(x, float(tau))


def smooth_log2_rank(x: torch.Tensor, tau: float) -> torch.Tensor:
    """Smooth log2 effective rank matching log2(rank) >= 0 for nonzero matrices."""
    r = smooth_effective_rank(x, tau)
    r_floored = 1.0 + F.softplus(r - 1.0, beta=20.0)
    return torch.log2(r_floored)


def spectral_recommended_sites(
    num_motifs: int, d_out: int, target_rank_ratio: float = 0.5
) -> tuple[float, float, float]:
    """Compute asymmetric site placement (0, 1, L) for a 3-party residual [M, d_in, d_out]."""
    if num_motifs < 1 or d_out < 2 or not (0.0 < target_rank_ratio < 1.0):
        raise ValueError('invalid motif count, output dimension, or target_rank_ratio')
    gap_per_unit = math.log2(1.0 / (1.0 - target_rank_ratio))
    span = math.floor(math.log2(max(num_motifs, 2)) / gap_per_unit) + 1
    return (0.0, 1.0, float(1 + span))


@torch.no_grad()
def query_rank_inflation_scores(residual_3d: torch.Tensor, tau: float) -> torch.Tensor:
    """Per-query output-rank sensitivity s_q = sum_m ||tau (G_out + tau^2 I)^{-1} e_{m,q}||^2."""
    if residual_3d.ndim != 3:
        raise ValueError('expected 3-party tensor [M, Q, d_out]')
    m, q, d_out = residual_3d.shape
    if m == 0 or q == 0 or d_out == 0:
        return residual_3d.new_zeros((q,))
    with torch.autocast(device_type=residual_3d.device.type, enabled=False):
        unfold_out = residual_3d.permute(2, 0, 1).reshape(d_out, m * q).double()
        tau2 = float(tau) * float(tau)
        if d_out <= m * q:
            g = unfold_out @ unfold_out.T
            eye = torch.eye(d_out, device=unfold_out.device, dtype=torch.float64)
            chol = torch.linalg.cholesky(g + tau2 * eye)
            z = torch.cholesky_solve(unfold_out, chol)
        else:
            g = unfold_out.T @ unfold_out
            eye = torch.eye(m * q, device=unfold_out.device, dtype=torch.float64)
            chol = torch.linalg.cholesky(g + tau2 * eye)
            z = unfold_out @ torch.cholesky_solve(eye, chol)
        per_col = (float(tau) * z).square().sum(dim=0).reshape(m, q).sum(dim=0)
        return per_col.to(dtype=residual_3d.dtype)


def spectral_audit(
    residual_3d: torch.Tensor,
    *,
    taus: tuple[float, ...] = (0.35, 0.12, 0.04),
    sites: tuple[float, float, float] | None = None,
    softmin_temp: float = 0.05,
    target_rank_ratio: float = 0.5,
    return_query_attribution: bool = False,
) -> dict:
    """Spectral Auditor over the three centered star contractions at sites (0, 1, L)."""
    if residual_3d.ndim < 3 or not residual_3d.is_floating_point():
        raise ValueError('expected floating 3-party tensor [..., M, d_in, d_out]')
    if not taus or any((not math.isfinite(t) or t <= 0) for t in taus):
        raise ValueError('taus must be a nonempty sequence of positive numbers')
    batch_shape = residual_3d.shape[:-3]
    m, d_in, d_out = residual_3d.shape[-3:]
    if sites is None:
        sites = spectral_recommended_sites(m, d_out, target_rank_ratio=target_rank_ratio)
    x0, x1, x2 = sites
    witness_price = abs(x2 - x1) * math.log2(max(d_out, 2))
    quotient_floor = (
        abs(x1 - x0) * math.log2(max(m, 1))
        + abs(x2 - x1) * math.log2(max(d_out * (1.0 - target_rank_ratio), 1.0))
    )

    if m == 0 or d_in == 0 or d_out == 0:
        zero = residual_3d.sum() * 0.0
        result = dict(
            price=zero,
            fine_price=zero,
            mode_log_ranks=(zero, zero, zero),
            sites=sites,
            witness_price=witness_price,
            quotient_floor=quotient_floor,
        )
        if return_query_attribution:
            result['query_scores'] = residual_3d.new_zeros((*batch_shape, d_in))
        return result

    with torch.autocast(device_type=residual_3d.device.type, enabled=False):
        r = residual_3d.float()
        unfold_m = r.reshape(*batch_shape, m, d_in * d_out)
        unfold_in = r.movedim(-2, -3).reshape(*batch_shape, d_in, m * d_out)
        unfold_out = r.movedim(-1, -3).reshape(*batch_shape, d_out, m * d_in)

        scale_prices = []
        fine_lrs = None
        fine_price = None
        for tau in taus:
            lr_m = smooth_log2_rank(unfold_m, tau)
            lr_in = smooth_log2_rank(unfold_in, tau)
            lr_out = smooth_log2_rank(unfold_out, tau)
            path0 = abs(x1 - x0) * lr_in + abs(x2 - x0) * lr_out
            path1 = abs(x0 - x1) * lr_m + abs(x2 - x1) * lr_out
            path2 = abs(x0 - x2) * lr_m + abs(x1 - x2) * lr_in
            paths = torch.stack((path0, path1, path2), dim=-1)
            if softmin_temp is not None and softmin_temp > 0:
                p_t = -softmin_temp * torch.logsumexp(-paths / softmin_temp, dim=-1)
            else:
                p_t = paths.min(dim=-1).values
            scale_prices.append(p_t)
            fine_lrs = (lr_m, lr_in, lr_out)
            fine_price = p_t

        mean_price = torch.stack(scale_prices, dim=0).mean(dim=0)
        result = dict(
            price=mean_price,
            fine_price=fine_price,
            mode_log_ranks=fine_lrs,
            sites=sites,
            witness_price=witness_price,
            quotient_floor=quotient_floor,
        )
        if return_query_attribution:
            if residual_3d.ndim != 3:
                raise ValueError('query attribution requires unbatched [M, Q, d_out] residual')
            result['query_scores'] = query_rank_inflation_scores(r, taus[-1])
        return result


class SpectralHingeLoss(nn.Module):
    """Smooth leaky spectral hinge over the (0, 1, L) cuts of a 3-party residual tensor.

    Parameter-free: does not alter checkpoint state_dict shapes.
    """

    def __init__(
        self,
        *,
        taus: tuple[float, ...] = (0.35, 0.12, 0.04),
        sites: tuple[float, float, float] | None = None,
        target_rank_ratio: float = 0.5,
        margin: float = 0.5,
        hinge_beta: float = 6.0,
        safe_leak: float = 0.1,
        softmin_temp: float = 0.05,
    ):
        super().__init__()
        if not taus or any((not math.isfinite(t) or t <= 0) for t in taus):
            raise ValueError('taus must be positive finite floats')
        if not (0.0 < target_rank_ratio < 1.0):
            raise ValueError('target_rank_ratio must be in (0, 1)')
        if not (math.isfinite(margin) and margin >= 0.0):
            raise ValueError('margin must be finite and nonnegative')
        if not (math.isfinite(hinge_beta) and hinge_beta > 0.0):
            raise ValueError('hinge_beta must be finite and positive')
        if not (math.isfinite(safe_leak) and 0.0 <= safe_leak <= 1.0):
            raise ValueError('safe_leak must be in [0, 1]')
        self.taus = tuple(float(t) for t in taus)
        self.sites = None if sites is None else tuple(float(s) for s in sites)
        self.target_rank_ratio = float(target_rank_ratio)
        self.margin = float(margin)
        self.hinge_beta = float(hinge_beta)
        self.safe_leak = float(safe_leak)
        self.softmin_temp = float(softmin_temp)

    def forward(self, residual_3d: torch.Tensor, *, return_query_scores: bool = False) -> dict:
        with torch.autocast(device_type=residual_3d.device.type, enabled=False):
            audit = spectral_audit(
                residual_3d.float(),
                taus=self.taus,
                sites=self.sites,
                softmin_temp=self.softmin_temp,
                target_rank_ratio=self.target_rank_ratio,
                return_query_attribution=return_query_scores,
            )
            price = audit['price']
            fine_price = audit['fine_price']
            witness_price = audit['witness_price']
            quotient_floor = audit['quotient_floor']
            cutoff = witness_price - self.margin
            beta = self.hinge_beta
            upper = F.softplus(beta * (price - cutoff)) / beta
            tail = (
                (self.safe_leak / beta) * F.softplus(beta * (price - quotient_floor))
                if self.safe_leak > 0
                else price * 0.0
            )
            loss = upper + tail
            out = dict(
                loss=loss,
                price=price,
                fine_price=fine_price,
                witness_price=witness_price,
                cutoff=cutoff,
                quotient_floor=quotient_floor,
                violation=(fine_price - cutoff).detach(),
                mode_log_ranks=audit['mode_log_ranks'],
            )
            if return_query_scores:
                out['query_scores'] = audit['query_scores']
            return out


@torch.no_grad()
def profile_octree_spectral_rank(
    model,
    input_ids: torch.Tensor,
    *,
    max_queries: int = 512,
    taus: tuple[float, ...] = (0.35, 0.12, 0.04),
    mixed: bool = True,
) -> dict:
    """Read-only diagnostic profiler of an ORBNv2_LM's coarse-to-fine refinement spectrum.

    Measures for every layer l and every fine temporal level ell >= fine_start_level:
      - fine_rel_rms:       RMS(fine_scale * (y_f - y_c)) / (RMS(y_c) + 1e-8)
      - eff_rank_per_chart: RMS-normalized smooth effective rank r_tilde(R_{h,ell}) out of d_chart
      - svd_90_rank:        exact rank capturing 90% of squared energy in R_{h,ell} (mean over charts)
      - cross_chart_rank:   effective rank across the H charts (out of H; detects chart redundancy)
      - spectral_price:     3-party SpectralHingeLoss price & violation across levels
    """
    from .model import bernstein_3d_coarse

    was_training = model.training
    model.eval()
    if input_ids.ndim == 2:
        ids = input_ids[:1]
    else:
        ids = input_ids[None]
    n = ids.shape[1]
    num_levels = max(1, (n - 1).bit_length())
    n_pad = 1 << num_levels
    pad_n = n_pad - n

    hinge = SpectralHingeLoss(taus=taus)
    layer_reports = []

    try:
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed and ids.is_cuda):
            x = model.embedding(ids)  # (1, N, d_model)

        for l_idx, blk in enumerate(model.blocks):
            mx = blk.mixer
            h, dc = mx.n_charts, mx.d_chart
            fine_start = min(mx.fine_start_level, num_levels)

            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed and ids.is_cuda):
                h_in = blk.norm1(x)[0]  # (N, d_model)
                v = mx.v_proj(h_in).view(n, h, dc)
                work_dtype = v.dtype

            coords = mx.coord_proj(h_in).float().view(n, 2, h, 3)
            p_dep = 1e-4 + (1.0 - 2e-4) * torch.sigmoid(coords[:, 0])
            p_qry = 1e-4 + (1.0 - 2e-4) * torch.sigmoid(coords[:, 1])
            dep_mass = F.softplus(mx.mass_proj(h_in).float()) + 1e-3
            gates = torch.sigmoid(
                mx.level_gate_proj(h_in).float().view(n, h, mx.max_level_buckets) + mx.level_bias[None]
            )
            prior_c = F.softplus(mx.raw_prior_coarse.float()) + 1e-3
            prior_f = F.softplus(mx.raw_prior_fine.float()) + 1e-3
            fine_scale = mx.fine_residual_scale.float()

            phi_dep_c = bernstein_3d_coarse(p_dep)
            phi_qry_c = bernstein_3d_coarse(p_qry)
            phi_dep_f = mx._eval_fine_basis(p_dep)
            phi_qry_f = mx._eval_fine_basis(p_qry)

            vm = torch.cat((v.float() * dep_mass[..., None], dep_mass[..., None]), dim=-1)
            if pad_n > 0:
                vm_pad = F.pad(vm, (0, 0, 0, 0, 0, pad_n)).to(work_dtype)
                phi_dep_c_pad = F.pad(phi_dep_c, (0, 0, 0, 0, 0, pad_n)).to(work_dtype)
                phi_qry_c_pad = F.pad(phi_qry_c, (0, 0, 0, 0, 0, pad_n)).to(work_dtype)
                phi_dep_f_pad = F.pad(phi_dep_f, (0, 0, 0, 0, 0, pad_n)).to(work_dtype)
                phi_qry_f_pad = F.pad(phi_qry_f, (0, 0, 0, 0, 0, pad_n)).to(work_dtype)
            else:
                vm_pad = vm.to(work_dtype)
                phi_dep_c_pad = phi_dep_c.to(work_dtype)
                phi_qry_c_pad = phi_qry_c.to(work_dtype)
                phi_dep_f_pad = phi_dep_f.to(work_dtype)
                phi_qry_f_pad = phi_qry_f.to(work_dtype)

            k1 = n_pad // 2
            tree_c = torch.matmul(
                phi_dep_c_pad.view(k1, 2, h, 8).permute(0, 2, 3, 1),
                vm_pad.view(k1, 2, h, dc + 1).permute(0, 2, 1, 3),
            )
            bf = 1 << fine_start
            kf = n_pad // bf
            tree_f = torch.matmul(
                phi_dep_f_pad.view(kf, bf, h, 64).permute(0, 2, 3, 1),
                vm_pad.view(kf, bf, h, dc + 1).permute(0, 2, 1, 3),
            )

            # Query coord cross-chart diversity: cosine Gram across H charts over sampled tokens
            step = max(1, n // max_queries)
            sample_idx = torch.arange(0, n, step, device=ids.device)[:max_queries]

            level_stats = {}
            diff_samples = []
            for ell in range(1, num_levels):
                b_size = 1 << ell
                bucket = min(ell, mx.max_level_buckets - 1)
                if ell >= fine_start:
                    start = 2 * b_size - 1
                    if start < n:
                        y_c = mx._query_level_matmul(phi_qry_c_pad, tree_c, b_size, n, prior_c[:, bucket])
                        y_f = mx._query_level_matmul(phi_qry_f_pad, tree_f, b_size, n, prior_f[:, bucket])
                        diff = y_f - y_c  # (N, H, dc)
                        scaled_diff = diff * fine_scale[None, :, bucket:bucket + 1]
                        active_c = y_c[start:n]
                        active_d = scaled_diff[start:n]
                        active_g = gates[start:n, :, bucket]

                        rel_rms = (
                            active_d.square().mean().sqrt() / (active_c.square().mean().sqrt() + 1e-8)
                        ).item()
                        mean_gate = active_g.mean().item()
                        mean_fscale = fine_scale[:, bucket].abs().mean().item()

                        # Sample up to max_queries active queries for rank audit
                        n_act = n - start
                        q_step = max(1, n_act // max_queries)
                        q_idx = torch.arange(start, n, q_step, device=ids.device)[:max_queries]
                        r_q = diff[q_idx].permute(1, 0, 2).contiguous().float()  # (H, Q, dc)
                        q_cnt = r_q.shape[1]

                        if q_cnt >= 4:
                            # RMS-normalize per chart so average singular value is 1.0
                            c_rms = r_q.square().mean(dim=(-2, -1), keepdim=True).add(1e-8).sqrt()
                            r_norm = r_q / (c_rms * math.sqrt(float(q_cnt)))  # (H, Q, dc)
                            r_t12 = smooth_effective_rank(r_norm, 0.12).mean().item()
                            r_t04 = smooth_effective_rank(r_norm, 0.04).mean().item()
                            # Exact SVD energy-90% rank per chart
                            svals = torch.linalg.svdvals(r_norm)  # (H, min(Q, dc))
                            energy = svals.square()
                            cum = energy.cumsum(dim=-1) / energy.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                            svd90 = ((cum < 0.90).sum(dim=-1) + 1).float().mean().item()
                            svd95 = ((cum < 0.95).sum(dim=-1) + 1).float().mean().item()

                            # Cross-chart effective rank (out of H): flatten (Q*dc) per chart, unit-norm each chart
                            ch_mat = r_q.reshape(h, q_cnt * dc)
                            ch_mat = ch_mat / ch_mat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                            # Scale so average singular value across H charts is 1.0 (Frobenius^2 = H)
                            cross_rank = smooth_effective_rank(ch_mat, 0.12).item()
                            gram = ch_mat @ ch_mat.T
                            off_diag = (gram.abs().sum() - gram.diagonal().abs().sum()) / max(1, h * (h - 1))
                            level_stats[ell] = dict(
                                active_tokens=n_act,
                                rel_rms=round(rel_rms, 4),
                                mean_gate=round(mean_gate, 4),
                                mean_fine_scale=round(mean_fscale, 4),
                                eff_rank_t12=round(r_t12, 2),
                                eff_rank_t04=round(r_t04, 2),
                                svd90_rank=round(svd90, 2),
                                svd95_rank=round(svd95, 2),
                                cross_chart_rank=round(cross_rank, 2),
                                chart_mean_abs_cos=round(off_diag.item(), 4),
                            )
                        diff_samples.append(diff[sample_idx].permute(1, 0, 2).contiguous().float())  # (H, Q_s, dc)

                if ell + 1 < num_levels:
                    tree_c = tree_c[0::2] + tree_c[1::2]
                    if ell >= fine_start:
                        tree_f = tree_f[0::2] + tree_f[1::2]

            # 3-party SpectralHingeLoss on 4 canonical evenly spaced fine levels
            layer_price = None
            layer_viol = None
            layer_cutoff = None
            if len(diff_samples) >= 2:
                m_cnt = len(diff_samples)
                picks = [int(round(i * (m_cnt - 1) / 3.0)) for i in range(4)] if m_cnt >= 4 else list(range(m_cnt))
                r_3p = torch.stack([diff_samples[i] for i in picks], dim=1)  # (H, M, Q_s, dc)
                m_modes, q_s = r_3p.shape[1], r_3p.shape[2]
                c_rms = r_3p.square().mean(dim=(-3, -2, -1), keepdim=True).add(1e-8).sqrt()
                r_norm = r_3p / (c_rms * math.sqrt(float(m_modes * q_s)))
                au = hinge(r_norm)
                layer_price = round(au['price'].mean().item(), 3)
                layer_viol = round(au['violation'].mean().item(), 3)
                layer_cutoff = round(float(au['cutoff']), 3)

            # Advance hidden state to next layer using the exact fused block
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed and ids.is_cuda):
                x, _ = blk(x, single_doc_verified=True)

            layer_reports.append(dict(
                layer=l_idx,
                spectral_price=layer_price,
                spectral_cutoff=layer_cutoff,
                spectral_violation=layer_viol,
                levels=level_stats,
            ))
    finally:
        model.train(was_training)

    return dict(
        seq_len=n,
        n_layers=len(model.blocks),
        n_charts=model.blocks[0].mixer.n_charts,
        d_chart=model.blocks[0].mixer.d_chart,
        spatial_basis=model.blocks[0].mixer.spatial_basis,
        layers=layer_reports,
    )


@torch.no_grad()
def fit_fine_subspace_bases(
    model,
    calib_ids: list[torch.Tensor],
    *,
    ranks: int | list[int] | tuple[int, ...] = 16,
    max_queries_per_doc: int = 512,
    mixed: bool = True,
) -> list[torch.Tensor | None]:
    """Fit per-(layer, chart) orthonormal SVD bases U_{l,h} (H, d_chart, r_l) of R = y_f - y_c.

    Weighting R by each level's actual output contribution (gate * fine_scale) prioritizes
    the exact directions carrying next-token logit energy. Returns a list of length n_layers
    ready to pass directly to `prefill_orbn_v2(..., fine_proj_u=...)` or
    `ORBNv2CUDAGraphDecoder(..., fine_proj_u=...)`.
    """
    from .model import bernstein_3d_coarse

    was_training = model.training
    model.eval()
    n_layers = len(model.blocks)
    if isinstance(ranks, int):
        rank_list = [ranks] * n_layers
    else:
        if len(ranks) != n_layers:
            raise ValueError(f'ranks length ({len(ranks)}) must equal n_layers ({n_layers})')
        rank_list = list(ranks)

    h = model.blocks[0].mixer.n_charts
    dc = model.blocks[0].mixer.d_chart
    device = model.embedding.weight.device
    covs = [torch.zeros((h, dc, dc), device=device, dtype=torch.float64) for _ in range(n_layers)]

    try:
        for seq_ids in calib_ids:
            ids = seq_ids.to(device)
            if ids.ndim == 1:
                ids = ids[None]
            n = ids.shape[1]
            num_levels = max(1, (n - 1).bit_length())
            n_pad = 1 << num_levels
            pad_n = n_pad - n
            step = max(1, n // max_queries_per_doc)
            q_idx = torch.arange(0, n, step, device=device)[:max_queries_per_doc]

            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed and ids.is_cuda):
                x = model.embedding(ids)

            for l_idx, blk in enumerate(model.blocks):
                mx = blk.mixer
                fs = min(mx.fine_start_level, num_levels)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed and ids.is_cuda):
                    h_in = blk.norm1(x)[0]
                    v = mx.v_proj(h_in).view(n, h, dc)
                    work_dtype = v.dtype

                coords = mx.coord_proj(h_in).float().view(n, 2, h, 3)
                p_dep = 1e-4 + (1.0 - 2e-4) * torch.sigmoid(coords[:, 0])
                p_qry = 1e-4 + (1.0 - 2e-4) * torch.sigmoid(coords[:, 1])
                dep_mass = F.softplus(mx.mass_proj(h_in).float()) + 1e-3
                gates = torch.sigmoid(
                    mx.level_gate_proj(h_in).float().view(n, h, mx.max_level_buckets) + mx.level_bias[None]
                )
                prior_c = F.softplus(mx.raw_prior_coarse.float()) + 1e-3
                prior_f = F.softplus(mx.raw_prior_fine.float()) + 1e-3
                fine_scale = mx.fine_residual_scale.float()

                phi_dep_c = bernstein_3d_coarse(p_dep)
                phi_qry_c = bernstein_3d_coarse(p_qry)
                phi_dep_f = mx._eval_fine_basis(p_dep)
                phi_qry_f = mx._eval_fine_basis(p_qry)
                vm = torch.cat((v.float() * dep_mass[..., None], dep_mass[..., None]), dim=-1)

                vm_pad = (F.pad(vm, (0, 0, 0, 0, 0, pad_n)) if pad_n > 0 else vm).to(work_dtype)
                phi_dep_c_pad = (F.pad(phi_dep_c, (0, 0, 0, 0, 0, pad_n)) if pad_n > 0 else phi_dep_c).to(work_dtype)
                phi_qry_c_pad = (F.pad(phi_qry_c, (0, 0, 0, 0, 0, pad_n)) if pad_n > 0 else phi_qry_c).to(work_dtype)
                phi_dep_f_pad = (F.pad(phi_dep_f, (0, 0, 0, 0, 0, pad_n)) if pad_n > 0 else phi_dep_f).to(work_dtype)
                phi_qry_f_pad = (F.pad(phi_qry_f, (0, 0, 0, 0, 0, pad_n)) if pad_n > 0 else phi_qry_f).to(work_dtype)

                k1 = n_pad // 2
                tree_c = torch.matmul(
                    phi_dep_c_pad.view(k1, 2, h, 8).permute(0, 2, 3, 1),
                    vm_pad.view(k1, 2, h, dc + 1).permute(0, 2, 1, 3),
                )
                bf = 1 << fs
                kf = n_pad // bf
                tree_f = torch.matmul(
                    phi_dep_f_pad.view(kf, bf, h, 64).permute(0, 2, 3, 1),
                    vm_pad.view(kf, bf, h, dc + 1).permute(0, 2, 1, 3),
                )

                for ell in range(1, num_levels):
                    b_size = 1 << ell
                    bucket = min(ell, mx.max_level_buckets - 1)
                    if ell >= fs and (2 * b_size - 1) < n:
                        y_c = mx._query_level_matmul(phi_qry_c_pad, tree_c, b_size, n, prior_c[:, bucket])
                        y_f = mx._query_level_matmul(phi_qry_f_pad, tree_f, b_size, n, prior_f[:, bucket])
                        w_c = gates[:, :, bucket:bucket + 1] * fine_scale[None, :, bucket:bucket + 1]
                        diff_w = ((y_f - y_c) * w_c)[q_idx].permute(1, 0, 2).double()
                        covs[l_idx].add_(torch.matmul(diff_w.transpose(-1, -2), diff_w))
                    if ell + 1 < num_levels:
                        tree_c = tree_c[0::2] + tree_c[1::2]
                        if ell >= fs:
                            tree_f = tree_f[0::2] + tree_f[1::2]

                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed and ids.is_cuda):
                    x, _ = blk(x, single_doc_verified=True)
    finally:
        model.train(was_training)

    bases: list[torch.Tensor | None] = []
    for l_idx, r_l in enumerate(rank_list):
        if r_l >= dc:
            bases.append(None)
            continue
        if r_l < 1:
            raise ValueError(f'rank must be >= 1 (got {r_l} at layer {l_idx})')
        _, evecs = torch.linalg.eigh(covs[l_idx])  # ascending eigenvalues
        u_r = evecs.flip(-1)[:, :, :r_l].float().contiguous()  # (H, dc, r_l)
        bases.append(u_r)
    return bases
