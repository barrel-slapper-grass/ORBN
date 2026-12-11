"""Stage A: Golden 12L Anchor + Zero-Shot Residual-Subspace SVD Compression Audit.

Protocol:
  1. Anchor: save immutable Golden Checkpoint of the 64-dim 12L model & verify exact baseline metrics.
  2. Fit per-(layer, chart) orthonormal SVD bases U_{l,h} of R = y_fine - y_coarse on train calibration docs.
  3. Sweep compressed fine-tree ranks (preserving exact y_coarse & scalar mass normalization):
       y_ell = y_c + fine_scale * ((y_f @ U - y_c @ U) @ U.T)
     which is algebraically identical to storing a 64 x (r + 1) fine tree!
  4. Report held-out SVD_95 component precision error, exact val8K/val16K delta-NLL,
     and the RepoBench `cross_file_random` canary metric at every rank.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import torch
from torch.nn import functional as F

ROOT = Path.cwd()
V2_ROOT = ROOT / 'V2'
BENCH_DIR = V2_ROOT / 'benchmarks'
for p in (V2_ROOT, BENCH_DIR, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_code_long import build_identifier_token_mask
from orbn_v2 import ORBNv2Config, ORBNv2_LM, bernstein_3d_coarse
from production_data import PackedCorpus, make_dataloader
from run_codeparrot_spectral import evaluate_v2_long, evaluate_v2_repobench


@torch.no_grad()
def fit_residual_svd_bases(
    model: ORBNv2_LM,
    calib_batches: list[torch.Tensor],
    *,
    max_queries_per_batch: int = 512,
    mixed: bool = True,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[int]]:
    """Collect R = y_fine - y_coarse per (layer, chart) on calibration docs and compute exact SVD.

    Returns:
      - U_full: list[L] of (H, d_chart, d_chart) orthonormal right singular vectors (descending singular values)
      - S_full: list[L] of (H, d_chart) singular values
      - k95_layer: list[L] of max k95 (rank capturing 95% energy) across charts in each layer
    """
    was_training = model.training
    model.eval()
    n_layers = len(model.blocks)
    h = model.blocks[0].mixer.n_charts
    dc = model.blocks[0].mixer.d_chart
    device = model.embedding.weight.device

    # Accumulate covariance G_{l,h} = sum R^T R in float64 for exact, memory-tiny multi-doc SVD!
    covs = [torch.zeros((h, dc, dc), device=device, dtype=torch.float64) for _ in range(n_layers)]

    try:
        for ids in calib_batches:
            ids = ids.to(device)
            if ids.ndim == 1:
                ids = ids[None]
            n = ids.shape[1]
            num_levels = max(1, (n - 1).bit_length())
            n_pad = 1 << num_levels
            pad_n = n_pad - n
            step = max(1, n // max_queries_per_batch)
            q_idx = torch.arange(0, n, step, device=device)[:max_queries_per_batch]

            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed):
                x = model.embedding(ids)

            for l_idx, blk in enumerate(model.blocks):
                mx = blk.mixer
                fs = min(mx.fine_start_level, num_levels)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed):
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
                    if ell >= fs:
                        start = 2 * b_size - 1
                        if start < n:
                            y_c = mx._query_level_matmul(phi_qry_c_pad, tree_c, b_size, n, prior_c[:, bucket])
                            y_f = mx._query_level_matmul(phi_qry_f_pad, tree_f, b_size, n, prior_f[:, bucket])
                            # Weight by actual output contribution (gate * fine_scale) so SVD prioritizes
                            # the exact directions that carry next-token logit energy!
                            w_contrib = gates[:, :, bucket:bucket + 1] * fine_scale[None, :, bucket:bucket + 1]
                            diff_w = ((y_f - y_c) * w_contrib)[q_idx].permute(1, 0, 2).double()  # (H, Q, dc)
                            covs[l_idx].add_(torch.matmul(diff_w.transpose(-1, -2), diff_w))
                    if ell + 1 < num_levels:
                        tree_c = tree_c[0::2] + tree_c[1::2]
                        if ell >= fs:
                            tree_f = tree_f[0::2] + tree_f[1::2]

                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed):
                    x, _ = blk(x, single_doc_verified=True)
    finally:
        model.train(was_training)

    u_list, s_list, k95_list = [], [], []
    for l_idx in range(n_layers):
        # Symmetric eigendecomposition of G = R^T R -> exact right singular vectors!
        evals, evecs = torch.linalg.eigh(covs[l_idx])  # ascending
        evals = evals.flip(-1).clamp_min(0.0)
        evecs = evecs.flip(-1)  # (H, dc, dc), columns are descending singular vectors
        svals = evals.sqrt()
        cum = evals.cumsum(dim=-1) / evals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        k95 = int(((cum < 0.95).sum(dim=-1) + 1).max().item())
        u_list.append(evecs.float())
        s_list.append(svals.float())
        k95_list.append(k95)
    return u_list, s_list, k95_list


@torch.no_grad()
def measure_svd95_precision(
    model: ORBNv2_LM,
    val_ids: torch.Tensor,
    u_calib: list[torch.Tensor],
    ranks_per_layer: list[int],
    *,
    max_queries: int = 512,
    mixed: bool = True,
) -> dict:
    """Measure out-of-sample projection error on the validation doc's OWN SVD_95 subspace."""
    was_training = model.training
    model.eval()
    device = model.embedding.weight.device
    ids = val_ids.to(device)
    if ids.ndim == 1:
        ids = ids[None]
    n = ids.shape[1]
    h = model.blocks[0].mixer.n_charts
    dc = model.blocks[0].mixer.d_chart
    num_levels = max(1, (n - 1).bit_length())
    n_pad = 1 << num_levels
    pad_n = n_pad - n
    step = max(1, n // max_queries)
    q_idx = torch.arange(0, n, step, device=device)[:max_queries]

    per_layer_err = []
    per_layer_rel_total = []
    try:
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed):
            x = model.embedding(ids)
        for l_idx, blk in enumerate(model.blocks):
            mx = blk.mixer
            fs = min(mx.fine_start_level, num_levels)
            r_l = ranks_per_layer[l_idx]
            u_r = u_calib[l_idx][:, :, :r_l]  # (H, dc, r_l)
            proj = torch.matmul(u_r, u_r.transpose(-1, -2))  # (H, dc, dc)

            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed):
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

            cov_val = torch.zeros((h, dc, dc), device=device, dtype=torch.float64)
            cov_err = torch.zeros((h, dc, dc), device=device, dtype=torch.float64)
            for ell in range(1, num_levels):
                b_size = 1 << ell
                bucket = min(ell, mx.max_level_buckets - 1)
                if ell >= fs and (2 * b_size - 1) < n:
                    y_c = mx._query_level_matmul(phi_qry_c_pad, tree_c, b_size, n, prior_c[:, bucket])
                    y_f = mx._query_level_matmul(phi_qry_f_pad, tree_f, b_size, n, prior_f[:, bucket])
                    w_c = gates[:, :, bucket:bucket + 1] * fine_scale[None, :, bucket:bucket + 1]
                    r_true = ((y_f - y_c) * w_c)[q_idx].permute(1, 0, 2).float()  # (H, Q, dc)
                    r_comp = torch.matmul(r_true, proj)
                    err = (r_true - r_comp).double()
                    rt = r_true.double()
                    cov_val.add_(torch.matmul(rt.transpose(-1, -2), rt))
                    cov_err.add_(torch.matmul(err.transpose(-1, -2), err))
                if ell + 1 < num_levels:
                    tree_c = tree_c[0::2] + tree_c[1::2]
                    if ell >= fs:
                        tree_f = tree_f[0::2] + tree_f[1::2]

            # Project error onto the validation doc's OWN SVD_95 basis!
            evals, evecs = torch.linalg.eigh(cov_val)
            evals = evals.flip(-1).clamp_min(0.0)
            evecs = evecs.flip(-1)
            cum = evals.cumsum(dim=-1) / evals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            # Energy error inside SVD_95 subspace per chart:
            svd95_rel_errs = []
            for ch in range(h):
                k95 = int(((cum[ch] < 0.95).sum() + 1).item())
                u95 = evecs[ch, :, :k95]  # (dc, k95)
                e95 = torch.trace(u95.T @ cov_err[ch] @ u95).clamp_min(0.0).item()
                v95 = torch.trace(u95.T @ cov_val[ch] @ u95).clamp_min(1e-12).item()
                svd95_rel_errs.append(e95 / v95)
            tot_rel = (torch.diagonal(cov_err, dim1=-2, dim2=-1).sum() / torch.diagonal(cov_val, dim1=-2, dim2=-1).sum().clamp_min(1e-12)).item()
            per_layer_err.append(sum(svd95_rel_errs) / len(svd95_rel_errs))
            per_layer_rel_total.append(tot_rel)

            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed):
                x, _ = blk(x, single_doc_verified=True)
    finally:
        model.train(was_training)

    return dict(
        mean_svd95_energy_err=sum(per_layer_err) / len(per_layer_err),
        max_svd95_energy_err=max(per_layer_err),
        mean_total_energy_err=sum(per_layer_rel_total) / len(per_layer_rel_total),
        per_layer_svd95_err=[round(e, 6) for e in per_layer_err],
    )


class _CompressedMixerPatch:
    """Context manager applying exact rank-r residual subspace projection U U^T inside every mixer."""

    def __init__(self, model: ORBNv2_LM, u_calib: list[torch.Tensor], ranks_per_layer: list[int]):
        self.model = model
        self.u_calib = u_calib
        self.ranks = ranks_per_layer
        self._origs = []

    def __enter__(self):
        for l_idx, blk in enumerate(self.model.blocks):
            mx = blk.mixer
            r_l = self.ranks[l_idx]
            self._origs.append((mx, mx._forward_single_doc))
            if r_l >= mx.d_chart:
                continue
            u_r = self.u_calib[l_idx][:, :, :r_l].contiguous()  # (H, dc, r_l)

            def _make_fwd(mixer, u_sub):
                @torch.no_grad()
                def _fwd_comp(x: torch.Tensor, *, return_spectral_residual: bool = False, spectral_max_queries: int = 256):
                    n, d_model = x.shape
                    h, dc = mixer.n_charts, mixer.d_chart
                    r = u_sub.shape[-1]
                    if n <= 1:
                        return mixer.out_proj(x.new_zeros((n, d_model))), None
                    v = mixer.v_proj(x).view(n, h, dc)
                    work_dtype = v.dtype
                    coords = mixer.coord_proj(x).float().view(n, 2, h, 3)
                    p_dep = 1e-4 + (1.0 - 2e-4) * torch.sigmoid(coords[:, 0])
                    p_qry = 1e-4 + (1.0 - 2e-4) * torch.sigmoid(coords[:, 1])
                    dep_mass = F.softplus(mixer.mass_proj(x).float()) + 1e-3
                    gates = torch.sigmoid(
                        mixer.level_gate_proj(x).float().view(n, h, mixer.max_level_buckets) + mixer.level_bias[None]
                    )
                    phi_dep_c = bernstein_3d_coarse(p_dep)
                    phi_qry_c = bernstein_3d_coarse(p_qry)
                    num_levels = max(1, (n - 1).bit_length())
                    n_pad = 1 << num_levels
                    pad_n = n_pad - n
                    fs = min(mixer.fine_start_level, num_levels)

                    vm = torch.cat((v.float() * dep_mass[..., None], dep_mass[..., None]), dim=-1)
                    # Project values into rank-r subspace BEFORE depositing into the fine tree!
                    # (Exact compressed 64 x (r + 1) fine tree payload!)
                    v_r = torch.einsum('nhd,hdr->nhr', v.float(), u_sub)  # (N, H, r)
                    vm_r = torch.cat((v_r * dep_mass[..., None], dep_mass[..., None]), dim=-1)  # (N, H, r + 1)

                    vm_pad = (F.pad(vm, (0, 0, 0, 0, 0, pad_n)) if pad_n > 0 else vm).to(work_dtype)
                    vm_r_pad = (F.pad(vm_r, (0, 0, 0, 0, 0, pad_n)) if pad_n > 0 else vm_r).to(work_dtype)
                    phi_dep_c_pad = (F.pad(phi_dep_c, (0, 0, 0, 0, 0, pad_n)) if pad_n > 0 else phi_dep_c).to(work_dtype)
                    phi_qry_c_pad = (F.pad(phi_qry_c, (0, 0, 0, 0, 0, pad_n)) if pad_n > 0 else phi_qry_c).to(work_dtype)

                    prior_c = F.softplus(mixer.raw_prior_coarse.float()) + 1e-3
                    prior_f = F.softplus(mixer.raw_prior_fine.float()) + 1e-3
                    fine_scale = mixer.fine_residual_scale.float()
                    acc = torch.zeros((n, h, dc), device=x.device, dtype=torch.float32)

                    if num_levels >= 1:
                        y0_val = torch.zeros((n, h, dc), device=x.device, dtype=torch.float32)
                        y0_mass = torch.zeros((n, h, 1), device=x.device, dtype=torch.float32)
                        if n >= 2:
                            w1 = (phi_qry_c[1:] * phi_dep_c[:-1]).sum(dim=-1, keepdim=True)
                            y0_val[1:] = w1 * vm[:-1, :, :-1]
                            y0_mass[1:] = w1 * vm[:-1, :, -1:]
                        if n >= 3:
                            w2 = (phi_qry_c[2::2] * phi_dep_c[0:n - 2:2]).sum(dim=-1, keepdim=True)
                            y0_val[2::2] = y0_val[2::2] + w2 * vm[0:n - 2:2, :, :-1]
                            y0_mass[2::2] = y0_mass[2::2] + w2 * vm[0:n - 2:2, :, -1:]
                        y0 = y0_val / (y0_mass + prior_c[None, :, 0:1])
                        acc = acc + gates[:, :, 0:1] * y0

                    tree_c = None
                    if num_levels >= 2:
                        k1 = n_pad // 2
                        tree_c = torch.matmul(
                            phi_dep_c_pad.view(k1, 2, h, 8).permute(0, 2, 3, 1),
                            vm_pad.view(k1, 2, h, dc + 1).permute(0, 2, 1, 3),
                        )

                    tree_f = None
                    phi_qry_f_pad = None
                    if num_levels > fs:
                        phi_dep_f = mixer._eval_fine_basis(p_dep)
                        phi_qry_f = mixer._eval_fine_basis(p_qry)
                        phi_dep_f_pad = (F.pad(phi_dep_f, (0, 0, 0, 0, 0, pad_n)) if pad_n > 0 else phi_dep_f).to(work_dtype)
                        phi_qry_f_pad = (F.pad(phi_qry_f, (0, 0, 0, 0, 0, pad_n)) if pad_n > 0 else phi_qry_f).to(work_dtype)
                        bf = 1 << fs
                        kf = n_pad // bf
                        # Compressed fine tree: (Kf, H, 64, r + 1)!
                        tree_f = torch.matmul(
                            phi_dep_f_pad.view(kf, bf, h, 64).permute(0, 2, 3, 1),
                            vm_r_pad.view(kf, bf, h, r + 1).permute(0, 2, 1, 3),
                        )

                    for ell in range(1, num_levels):
                        b_size = 1 << ell
                        bucket = min(ell, mixer.max_level_buckets - 1)
                        y_c = mixer._query_level_matmul(phi_qry_c_pad, tree_c, b_size, n, prior_c[:, bucket])
                        if ell >= fs and tree_f is not None:
                            # Exact rank-r fine readout (N, H, r)
                            y_f_r = mixer._query_level_matmul(phi_qry_f_pad, tree_f, b_size, n, prior_f[:, bucket])
                            y_c_r = torch.einsum('nhd,hdr->nhr', y_c, u_sub)
                            diff_proj = torch.einsum('nhr,hdr->nhd', y_f_r - y_c_r, u_sub)
                            y_ell = y_c + fine_scale[None, :, bucket:bucket + 1] * diff_proj
                        else:
                            y_ell = y_c
                        acc = acc + gates[:, :, bucket:bucket + 1] * y_ell
                        if ell + 1 < num_levels:
                            tree_c = tree_c[0::2] + tree_c[1::2]
                            if ell >= fs and tree_f is not None:
                                tree_f = tree_f[0::2] + tree_f[1::2]

                    t_idx = torch.arange(1, n + 1, device=x.device, dtype=torch.float32)
                    active_levels = torch.floor(torch.log2(t_idx)).clamp_min(1.0)
                    out = mixer.out_proj((acc / active_levels.sqrt()[:, None, None]).reshape(n, d_model).to(x.dtype))
                    return out, None
                return _fwd_comp

            mx._forward_single_doc = _make_fwd(mx, u_r)
        return self

    def __exit__(self, exc_type, exc, tb):
        for mx, orig in self._origs:
            mx._forward_single_doc = orig


def compressed_cache_mb_12l(ranks_per_layer: list[int], *, h: int = 12, dc: int = 64, fs: int = 3, max_lv: int = 20, elem_bytes: int = 2) -> float:
    total_bytes = 0
    for r in ranks_per_layer:
        # coarse: max_lv * 4 * H * 8 * (dc + 1)
        total_bytes += max_lv * 4 * h * 8 * (dc + 1) * elem_bytes
        # fine: (max_lv - fs) * 4 * H * 64 * (r + 1)
        total_bytes += (max_lv - fs) * 4 * h * 64 * (r + 1) * elem_bytes
    return total_bytes / 1e6


def main() -> None:
    out_dir = V2_ROOT / 'output' / 'spectral_compress_12l'
    out_dir.mkdir(parents=True, exist_ok=True)
    src_ckpt = V2_ROOT / 'output/scale_12l_1000step/orbn_v2_12l_bspline/checkpoints/step_1000.pt'
    golden_ckpt = out_dir / 'golden_12l_64dim.pt'
    if not golden_ckpt.exists():
        shutil.copy2(src_ckpt, golden_ckpt)
        print(f'Saved immutable Golden Checkpoint -> {golden_ckpt}', flush=True)
    else:
        print(f'Using existing immutable Golden Checkpoint -> {golden_ckpt}', flush=True)

    device = torch.device('cuda:0')
    cfg = ORBNv2Config(
        vocab_size=50257, n_layers=12, d_model=768, n_charts=12, d_ff=2048,
        fine_start_level=3, spatial_basis='bspline', checkpoint_blocks=False,
    )
    model = ORBNv2_LM.from_config(cfg).to(device).eval()
    ckpt = torch.load(golden_ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'])

    data_dir = ROOT / 'data/codeparrot_8k16k'
    ident_mask = build_identifier_token_mask()
    val8_corpus = PackedCorpus(data_dir / 'valid.npy', seq_len=8192)
    val8_loader = make_dataloader(val8_corpus, batch_size=1, shuffle=False)
    val16_corpus = PackedCorpus(data_dir / 'valid_long.npy', seq_len=16384)
    val16_loader = make_dataloader(val16_corpus, batch_size=1, shuffle=False)
    repobench_path = data_dir / 'repobench_python_v1_1.json'

    # 1. Verify exact Anchor metrics on Golden Checkpoint
    anchor_8k = evaluate_v2_long(model, val8_loader, ident_mask, max_batches=16, ce_chunk_size=1024)
    anchor_16k = evaluate_v2_long(model, val16_loader, ident_mask, max_batches=10, ce_chunk_size=1024)
    anchor_rb = evaluate_v2_repobench(model, repobench_path, max_seq_len=8192, max_examples_per_split=48, ce_chunk_size=1024)
    print(
        f"\n[ANCHOR Golden 64-dim] val8K={anchor_8k['perplexity']:.3f} (NLL={anchor_8k['nll']:.5f}) | "
        f"val16K={anchor_16k['perplexity']:.3f} (NLL={anchor_16k['nll']:.5f}) | "
        f"RB-in={anchor_rb['in_file']['perplexity']:.2f} | RB-cf1={anchor_rb['cross_file_first']['perplexity']:.2f} | "
        f"CANARY RB-cfr={anchor_rb['cross_file_random']['perplexity']:.2f}",
        flush=True,
    )

    # 2. Fit SVD bases on 8 unseen-from-val train docs (64K tokens)
    train_corpus = PackedCorpus(data_dir / 'train.npy', seq_len=8192)
    calib_batches = [train_corpus[i][0] for i in range(8)]
    train_corpus.close()
    u_calib, _, k95_calib = fit_residual_svd_bases(model, calib_batches, max_queries_per_batch=512, mixed=True)
    print(f'Calibration max-across-charts k95 per layer: {k95_calib}', flush=True)

    val_probe_ids = val16_corpus[0][0][:8192]

    # 3. Sweep candidate compression schedules (zero-shot from Golden Checkpoint)
    schedules = {
        'r32_uniform': [32] * 12,
        'r24_uniform': [24] * 12,
        'r16_L0_32': [32] + [16] * 11,
        'r16_uniform': [16] * 12,
        'r12_L0_24': [24] + [12] * 11,
        'r8_L0_24': [24] + [8] * 11,
    }

    report = dict(
        golden_checkpoint=str(golden_ckpt),
        k95_calib_per_layer=k95_calib,
        anchor=dict(
            cache_mb_bf16=compressed_cache_mb_12l([64] * 12),
            val8k_nll=anchor_8k['nll'],
            val8k_ppl=anchor_8k['perplexity'],
            val16k_nll=anchor_16k['nll'],
            val16k_ppl=anchor_16k['perplexity'],
            rb_in=anchor_rb['in_file']['perplexity'],
            rb_cf1=anchor_rb['cross_file_first']['perplexity'],
            rb_cfr=anchor_rb['cross_file_random']['perplexity'],
        ),
        zero_shot_sweep={},
    )

    print('\n' + '=' * 124)
    print(
        f'{"Schedule":16s} | {"Cache(bf16)":>11s} | {"SVD95 Err":>10s} | '
        f'{"dNLL_8K":>9s} | {"val8K":>6s} | {"dNLL_16K":>9s} | {"val16K":>6s} | '
        f'{"RB-in":>6s} | {"RB-cf1":>6s} | {"CANARY cfr":>10s}'
    )
    print('-' * 124)
    print(
        f'{"ANCHOR (64d)":16s} | {compressed_cache_mb_12l([64]*12):8.1f} MB | {"0.000000":>10s} | '
        f'{"+0.00000":>9s} | {anchor_8k["perplexity"]:6.2f} | {"+0.00000":>9s} | {anchor_16k["perplexity"]:6.2f} | '
        f'{anchor_rb["in_file"]["perplexity"]:6.2f} | {anchor_rb["cross_file_first"]["perplexity"]:6.2f} | '
        f'{anchor_rb["cross_file_random"]["perplexity"]:10.2f}'
    )

    for name, ranks in schedules.items():
        prec = measure_svd95_precision(model, val_probe_ids, u_calib, ranks, max_queries=512, mixed=True)
        with _CompressedMixerPatch(model, u_calib, ranks):
            r8 = evaluate_v2_long(model, val8_loader, ident_mask, max_batches=16, ce_chunk_size=1024)
            r16 = evaluate_v2_long(model, val16_loader, ident_mask, max_batches=10, ce_chunk_size=1024)
            rb = evaluate_v2_repobench(model, repobench_path, max_seq_len=8192, max_examples_per_split=48, ce_chunk_size=1024)

        dn8 = r8['nll'] - anchor_8k['nll']
        dn16 = r16['nll'] - anchor_16k['nll']
        c_mb = compressed_cache_mb_12l(ranks)
        report['zero_shot_sweep'][name] = dict(
            ranks=ranks,
            cache_mb_bf16=round(c_mb, 2),
            cache_compression_x=round(compressed_cache_mb_12l([64] * 12) / c_mb, 2),
            precision=prec,
            val8k_nll=r8['nll'],
            val8k_ppl=r8['perplexity'],
            delta_nll_8k=dn8,
            val16k_nll=r16['nll'],
            val16k_ppl=r16['perplexity'],
            delta_nll_16k=dn16,
            rb_in=rb['in_file']['perplexity'],
            rb_cf1=rb['cross_file_first']['perplexity'],
            rb_cfr=rb['cross_file_random']['perplexity'],
            canary_delta_ppl=rb['cross_file_random']['perplexity'] - anchor_rb['cross_file_random']['perplexity'],
        )
        print(
            f'{name:16s} | {c_mb:8.1f} MB | {prec["mean_svd95_energy_err"]:10.6f} | '
            f'{dn8:+9.5f} | {r8["perplexity"]:6.2f} | {dn16:+9.5f} | {r16["perplexity"]:6.2f} | '
            f'{rb["in_file"]["perplexity"]:6.2f} | {rb["cross_file_first"]["perplexity"]:6.2f} | '
            f'{rb["cross_file_random"]["perplexity"]:10.2f}',
            flush=True,
        )
    print('=' * 124, flush=True)

    val8_corpus.close()
    val16_corpus.close()
    out_json = out_dir / 'stage_a_zero_shot_svd.json'
    out_json.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Saved Stage A zero-shot SVD audit -> {out_json}', flush=True)


if __name__ == '__main__':
    main()
