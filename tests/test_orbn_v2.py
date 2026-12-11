"""Rigorous unit tests for ORBN v2 (V2/orbn_v2.py).

Verifies:
  1. Bernstein 3D coarse (8) and fine (64) partition-of-unity & non-negativity.
  2. Exact disjoint Barnes-Hut causal partition of [0, t) for every t (power-of-2 & arbitrary N).
  3. Exact zero future leakage in forward perturbation AND backward gradients (including power-of-2 boundaries).
  4. Exact prefix / length invariance (8K vs 16K style: prefix outputs identical regardless of total N).
  5. Exact packed multi-document isolation + padding invariance.
  6. End-to-end CUDA FP32 & BF16 forward/backward with native SpectralHingeLoss & checkpointing.
"""
from __future__ import annotations

import sys
from pathlib import Path
import torch

V2_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = V2_ROOT.parent
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbn_v2 import (
    ORBNv2Config,
    ORBNv2_LM,
    OctreeRefinedBasisMixer,
    bernstein_3d_coarse,
    bernstein_3d_deg4,
    bernstein_3d_fine,
    bspline_3d_fine,
)
from orbn_v2.model import _barnes_hut_query_tree


def test_bernstein_partition_of_unity() -> None:
    torch.manual_seed(0)
    p = torch.rand(1024, 8, 3, dtype=torch.float64)
    c = bernstein_3d_coarse(p)
    f = bernstein_3d_fine(p)
    assert c.shape == (1024, 8, 8)
    assert f.shape == (1024, 8, 64)
    assert (c >= 0).all() and (f >= 0).all()
    assert torch.allclose(c.sum(dim=-1), torch.ones(1024, 8, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(f.sum(dim=-1), torch.ones(1024, 8, dtype=torch.float64), atol=1e-12)
    print('[PASS] test_bernstein_partition_of_unity')


def test_exact_disjoint_causal_partition() -> None:
    """Verify every token s < t is covered EXACTLY ONCE across all levels, and s >= t ZERO times."""
    for n in (1, 2, 3, 7, 8, 9, 15, 16, 37, 64, 100):
        num_levels = max(1, (n - 1).bit_length())
        n_pad = 1 << num_levels
        # Indicator vectors e_s for s = 0..n-1, zero for padded slots >= n.
        indicators = torch.zeros((n_pad, n), dtype=torch.float64)
        for s in range(n):
            indicators[s, s] = 1.0

        covered = torch.zeros((n, n), dtype=torch.float64)
        # Level 0 (B = 1):
        t0_qry = _barnes_hut_query_tree(indicators)  # (n_pad + 1, n)
        covered += t0_qry[1:1 + n]

        # Levels 1 .. num_levels - 1:
        tree = indicators
        for ell in range(1, num_levels):
            b_size = 1 << ell
            tree = tree[0::2] + tree[1::2]
            t_qry = _barnes_hut_query_tree(tree)  # (K + 1, n)
            # Repeat each query block b_size times and slice [1 : 1 + n]
            expanded = t_qry[:, None, :].expand(t_qry.shape[0], b_size, n).reshape(-1, n)[1:1 + n]
            # Verify strict well-separatedness at level ell: every covered s has distance >= 2^ell
            for t in range(n):
                nz = expanded[t].nonzero(as_tuple=False).squeeze(-1)
                if nz.numel():
                    max_s = int(nz.max().item())
                    assert t - max_s >= b_size, f'N={n} ell={ell} t={t} read too-close s={max_s}'
            covered += expanded

        expected = torch.tril(torch.ones((n, n), dtype=torch.float64), diagonal=-1)
        assert torch.equal(covered, expected), f'Partition mismatch for N={n}: max err={(covered - expected).abs().max().item()}'
    print('[PASS] test_exact_disjoint_causal_partition (N=1..100 incl. non-pow2 & well-separatedness)')


def test_causal_gradients_and_all_params() -> None:
    torch.manual_seed(1)
    device = torch.device('cuda:0')
    mixer = OctreeRefinedBasisMixer(d_model=64, n_charts=4, fine_start_level=3).to(device).eval()

    # Check exact zero future gradient at tricky boundaries: 0, 1, 7, 8, 9, 15, 16, 31, 32, 47.
    n = 48
    for t in (0, 1, 2, 7, 8, 9, 15, 16, 31, 32, 47):
        x = torch.randn(1, n, 64, device=device, dtype=torch.float32, requires_grad=True)
        y, _ = mixer(x)
        loss = y[0, t].square().sum()
        loss.backward()
        grad_future = x.grad[0, t + 1:].abs().max().item() if t + 1 < n else 0.0
        assert grad_future == 0.0, f'Future gradient leak at t={t}: {grad_future}'
        if t >= 1:
            # Earlier tokens must actually carry nonzero gradient!
            grad_past = x.grad[0, :t].abs().max().item()
            assert grad_past > 0.0, f'No past gradient at t={t}'

    # Verify EVERY trainable parameter receives a finite nonzero gradient (no dead Bernstein/coord paths!).
    mixer.zero_grad(set_to_none=True)
    x = torch.randn(1, 64, 64, device=device, dtype=torch.float32, requires_grad=True)
    y, spec = mixer(x, return_spectral_residual=True)
    assert spec is not None and spec.shape[0] == 3  # levels 3,4,5 for N=64
    (y.square().mean() + 0.1 * spec.square().mean()).backward()
    for name, p in mixer.named_parameters():
        assert p.grad is not None, f'Missing grad for {name}'
        assert torch.isfinite(p.grad).all(), f'Non-finite grad for {name}'
        assert p.grad.abs().max().item() > 0.0, f'Zero grad for {name}'
    print('[PASS] test_causal_gradients_and_all_params')


def test_exact_length_invariance() -> None:
    """Outputs on prefix [0..127] must match regardless of whether N=128, 256, or 513 (no time_scale!)."""
    torch.manual_seed(2)
    device = torch.device('cuda:0')
    model = ORBNv2_LM(vocab_size=256, n_layers=2, d_model=64, n_charts=4, d_ff=128, checkpoint_blocks=False).to(device).eval()
    ids_full = torch.randint(0, 256, (1, 513), device=device)
    with torch.no_grad():
        h_128 = model.forward_hidden(ids_full[:, :128], mixed=False)
        h_256 = model.forward_hidden(ids_full[:, :256], mixed=False)
        h_513 = model.forward_hidden(ids_full, mixed=False)
    diff_128_256 = (h_128 - h_256[:, :128]).abs().max().item()
    diff_128_513 = (h_128 - h_513[:, :128]).abs().max().item()
    diff_256_513 = (h_256 - h_513[:, :256]).abs().max().item()
    assert diff_128_256 < 1e-5, f'Length variance 128 vs 256: {diff_128_256}'
    assert diff_128_513 < 1e-5, f'Length variance 128 vs 513: {diff_128_513}'
    assert diff_256_513 < 1e-5, f'Length variance 256 vs 513: {diff_256_513}'
    print(f'[PASS] test_exact_length_invariance (max diff={max(diff_128_256, diff_128_513, diff_256_513):.2e})')


def test_packed_document_isolation() -> None:
    torch.manual_seed(3)
    device = torch.device('cuda:0')
    model = ORBNv2_LM(vocab_size=256, n_layers=2, d_model=64, n_charts=4, d_ff=128, checkpoint_blocks=False).to(device).eval()
    doc0 = torch.randint(0, 256, (1, 23), device=device)
    doc1 = torch.randint(0, 256, (1, 41), device=device)
    doc2 = torch.randint(0, 256, (1, 35), device=device)
    pad = torch.zeros((1, 11), dtype=torch.long, device=device)

    ids = torch.cat((doc0, doc1, doc2, pad), dim=1)
    mask = torch.cat((
        torch.ones((1, 23 + 41 + 35), dtype=torch.bool, device=device),
        torch.zeros((1, 11), dtype=torch.bool, device=device),
    ), dim=1)
    seq = torch.cat((
        torch.zeros((1, 23), dtype=torch.long, device=device),
        torch.ones((1, 41), dtype=torch.long, device=device),
        torch.full((1, 35), 2, dtype=torch.long, device=device),
        torch.full((1, 11), 2, dtype=torch.long, device=device),
    ), dim=1)

    with torch.no_grad():
        h_packed = model.forward_hidden(ids, attention_mask=mask, sequence_ids=seq, mixed=False)
        h0 = model.forward_hidden(doc0, mixed=False)
        h1 = model.forward_hidden(doc1, mixed=False)
        h2 = model.forward_hidden(doc2, mixed=False)

    d0 = (h_packed[:, :23] - h0).abs().max().item()
    d1 = (h_packed[:, 23:64] - h1).abs().max().item()
    d2 = (h_packed[:, 64:99] - h2).abs().max().item()
    assert max(d0, d1, d2) < 1e-5, f'Doc isolation failed: {d0}, {d1}, {d2}'

    # Mutate doc0 completely and verify doc1 & doc2 are strictly untouched.
    ids_mut = ids.clone()
    ids_mut[:, :23] = (ids_mut[:, :23] + 7) % 256
    with torch.no_grad():
        h_mut = model.forward_hidden(ids_mut, attention_mask=mask, sequence_ids=seq, mixed=False)
    assert (h_mut[:, 23:99] - h_packed[:, 23:99]).abs().max().item() == 0.0
    print(f'[PASS] test_packed_document_isolation (max diff={max(d0, d1, d2):.2e})')


def test_cuda_bf16_spectral_training_step() -> None:
    torch.manual_seed(4)
    device = torch.device('cuda:0')
    model = ORBNv2_LM(vocab_size=1024, n_layers=4, d_model=384, n_charts=8, d_ff=1024, checkpoint_blocks=True).to(device)
    ids = torch.randint(0, 1024, (1, 1024), device=device)
    mask = torch.ones_like(ids, dtype=torch.bool)
    seq = torch.zeros_like(ids, dtype=torch.long)

    for mixed in (False, True):
        model.zero_grad(set_to_none=True)
        loss, stats = model.chunked_nll(ids, mask, seq, mixed=mixed, ce_chunk_size=128, spectral_weight=0.05)
        assert torch.isfinite(loss), f'Non-finite loss (mixed={mixed})'
        assert stats['spectral_price'].item() > 0.0, 'Expected positive spectral price'
        loss.backward()
        grad_norm = sum(p.grad.float().square().sum().item() for p in model.parameters() if p.grad is not None) ** 0.5
        assert grad_norm > 0.0 and torch.isfinite(torch.tensor(grad_norm)), f'Bad grad norm: {grad_norm}'
    print(f'[PASS] test_cuda_bf16_spectral_training_step (price={stats["spectral_price"].item():.2f})')


def test_fused_vs_reference_parity() -> None:
    """Verify fused chart-major custom autograd matches reference forward & ALL gradients."""
    device = torch.device('cuda:0')
    for n in (1, 2, 3, 7, 8, 9, 17, 37, 64, 100, 128):
        torch.manual_seed(100 + n)
        ref = OctreeRefinedBasisMixer(d_model=64, n_charts=4, fine_start_level=3, use_fused=False).to(device)
        fused = OctreeRefinedBasisMixer(d_model=64, n_charts=4, fine_start_level=3, use_fused=True).to(device)
        fused.load_state_dict(ref.state_dict())

        x_ref = torch.randn(1, n, 64, device=device, dtype=torch.float32, requires_grad=True)
        x_fus = x_ref.detach().clone().requires_grad_(True)
        w = torch.randn(1, n, 64, device=device, dtype=torch.float32)

        y_ref, _ = ref(x_ref)
        y_fus, _ = fused(x_fus)
        fwd_diff = (y_ref - y_fus).abs().max().item()
        assert fwd_diff < 1e-5, f'N={n} forward mismatch: {fwd_diff}'

        (y_ref * w).sum().backward()
        (y_fus * w).sum().backward()

        if x_ref.grad is None:
            assert x_fus.grad is None
        else:
            dx_diff = (x_ref.grad - x_fus.grad).abs().max().item()
            assert dx_diff < 1e-4, f'N={n} dx mismatch: {dx_diff}'

        for (name, p_ref), (_, p_fus) in zip(ref.named_parameters(), fused.named_parameters()):
            g_ref = torch.zeros_like(p_ref) if p_ref.grad is None else p_ref.grad
            g_fus = torch.zeros_like(p_fus) if p_fus.grad is None else p_fus.grad
            g_diff = (g_ref - g_fus).abs().max().item()
            g_scale = max(1.0, g_ref.abs().max().item())
            assert g_diff / g_scale < 1e-4, f'N={n} param {name} grad mismatch: abs={g_diff:.2e} rel={g_diff/g_scale:.2e}'
    print('[PASS] test_fused_vs_reference_parity (N=1..128, exact fwd & ALL param grads)')


def test_bspline_and_3tier_dials_parity() -> None:
    """Verify compact B-spline properties and fused-vs-reference parity for 3-tier & B-spline."""
    torch.manual_seed(55)
    p = torch.rand(512, 4, 3, dtype=torch.float64)
    bs = bspline_3d_fine(p)
    d4 = bernstein_3d_deg4(p)
    assert bs.shape == (512, 4, 64) and d4.shape == (512, 4, 125)
    assert (bs >= 0).all() and (d4 >= 0).all()
    assert torch.allclose(bs.sum(dim=-1), torch.ones(512, 4, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(d4.sum(dim=-1), torch.ones(512, 4, dtype=torch.float64), atol=1e-12)
    # Compact support check: every point activates <= 27 of 64 B-spline cells!
    max_active = int((bs > 0).sum(dim=-1).max().item())
    assert max_active <= 27, f'Expected compact support <= 27, got {max_active}'

    # Fused vs reference forward & ALL parameter gradients for B-spline + 3-tier (8 -> 64 -> 125)
    device = torch.device('cuda:0')
    for cfg in (
        dict(spatial_basis='bspline', ultra_start_level=None, n_charts=8),
        dict(spatial_basis='bernstein', ultra_start_level=5, n_charts=4),
        dict(spatial_basis='bspline', ultra_start_level=5, n_charts=4),
    ):
        for n in (37, 64, 100, 128):
            torch.manual_seed(200 + n)
            ref = OctreeRefinedBasisMixer(d_model=64, fine_start_level=3, use_fused=False, **cfg).to(device)
            fus = OctreeRefinedBasisMixer(d_model=64, fine_start_level=3, use_fused=True, **cfg).to(device)
            fus.load_state_dict(ref.state_dict())

            x_r = torch.randn(1, n, 64, device=device, dtype=torch.float32, requires_grad=True)
            x_f = x_r.detach().clone().requires_grad_(True)
            w = torch.randn(1, n, 64, device=device, dtype=torch.float32)

            y_r, _ = ref(x_r)
            y_f, _ = fus(x_f)
            assert (y_r - y_f).abs().max().item() < 1e-5, f'{cfg} N={n} fwd mismatch'
            (y_r * w).sum().backward()
            (y_f * w).sum().backward()
            assert (x_r.grad - x_f.grad).abs().max().item() < 1e-4, f'{cfg} N={n} dx mismatch'
            for (name, pr), (_, pf) in zip(ref.named_parameters(), fus.named_parameters()):
                gr = torch.zeros_like(pr) if pr.grad is None else pr.grad
                gf = torch.zeros_like(pf) if pf.grad is None else pf.grad
                rel = (gr - gf).abs().max().item() / max(1.0, gr.abs().max().item())
                assert rel < 1e-4, f'{cfg} N={n} {name} grad mismatch: rel={rel:.2e}'
    print(f'[PASS] test_bspline_and_3tier_dials_parity (compact max_active={max_active}/64, exact fwd & ALL grads)')


def test_per_layer_adaptive_tiering() -> None:
    """Verify mixed-tier ORBNv2_LM (L0 3-tier 125 + L1..L3 2-tier) has exact causality,
    prefix/length invariance across the ultra_start boundary, and fused-vs-reference grad parity.
    """
    torch.manual_seed(77)
    device = torch.device('cuda:0')
    cfg_ref = ORBNv2Config(
        vocab_size=256, n_layers=4, d_model=64, n_charts=4, d_ff=128,
        fine_start_level=(3, 3, 4, 4),
        ultra_start_level=(5, None, None, None),
        spatial_basis='bspline', checkpoint_blocks=False, use_fused=False,
    )
    cfg_fus = ORBNv2Config(
        vocab_size=256, n_layers=4, d_model=64, n_charts=4, d_ff=128,
        fine_start_level=(3, 3, 4, 4),
        ultra_start_level=(5, None, None, None),
        spatial_basis='bspline', checkpoint_blocks=False, use_fused=True,
    )
    m_ref = ORBNv2_LM.from_config(cfg_ref).to(device)
    m_fus = ORBNv2_LM.from_config(cfg_fus).to(device)
    m_fus.load_state_dict(m_ref.state_dict())

    # Confirm only L0 has ultra parameters
    assert m_fus.blocks[0].mixer.ultra_start_level == 5
    assert hasattr(m_fus.blocks[0].mixer, 'ultra_residual_scale')
    for i in (1, 2, 3):
        assert m_fus.blocks[i].mixer.ultra_start_level is None
        assert not hasattr(m_fus.blocks[i].mixer, 'ultra_residual_scale')

    # 1. Exact causality + length invariance across ultra_start=5 boundary (N=64 vs N=140)
    ids_long = torch.randint(0, 256, (1, 140), device=device)
    ids_mut = ids_long.clone()
    ids_mut[:, 70:] = (ids_mut[:, 70:] + 13) % 256
    with torch.no_grad():
        h_short = m_fus.forward_hidden(ids_long[:, :64], mixed=False)
        h_long = m_fus.forward_hidden(ids_long, mixed=False)
        h_mut = m_fus.forward_hidden(ids_mut, mixed=False)
    inv_diff = (h_short - h_long[:, :64]).abs().max().item()
    leak_diff = (h_long[:, :70] - h_mut[:, :70]).abs().max().item()
    assert inv_diff < 1e-5, f'Adaptive tier length invariance error: {inv_diff:.2e}'
    assert leak_diff < 1e-5, f'Adaptive tier causal leak: {leak_diff:.2e}'

    # 2. Exact fused vs reference forward & ALL parameter gradients (including L0 ultra + L1..L3)
    h_r = m_ref.forward_hidden(ids_long, mixed=False)
    h_f = m_fus.forward_hidden(ids_long, mixed=False)
    fwd_diff = (h_r - h_f).abs().max().item()
    assert fwd_diff < 1e-5, f'Adaptive tier fwd mismatch: {fwd_diff:.2e}'
    w = torch.randn_like(h_r)
    (h_r * w).sum().backward()
    (h_f * w).sum().backward()
    for (name, pr), (_, pf) in zip(m_ref.named_parameters(), m_fus.named_parameters()):
        gr = torch.zeros_like(pr) if pr.grad is None else pr.grad
        gf = torch.zeros_like(pf) if pf.grad is None else pf.grad
        rel = (gr - gf).abs().max().item() / max(1.0, gr.abs().max().item())
        assert rel < 1e-4, f'Adaptive tier {name} grad mismatch: rel={rel:.2e}'
    assert m_fus.blocks[0].mixer.ultra_residual_scale.grad.abs().sum().item() > 0.0
    print(f'[PASS] test_per_layer_adaptive_tiering (len_inv={inv_diff:.2e}, leak={leak_diff:.2e}, fwd={fwd_diff:.2e}, ALL grads exact)')


if __name__ == '__main__':
    test_bernstein_partition_of_unity()
    test_exact_disjoint_causal_partition()
    test_causal_gradients_and_all_params()
    test_exact_length_invariance()
    test_packed_document_isolation()
    test_cuda_bf16_spectral_training_step()
    test_fused_vs_reference_parity()
    test_bspline_and_3tier_dials_parity()
    test_per_layer_adaptive_tiering()
    print('ALL 9 ORBN v2 TESTS PASSED!')
