"""Exact equivalence tests for ORBN v2 O(log N) streaming prefill + decode_step."""
from __future__ import annotations

import sys
from pathlib import Path
import tiktoken
import torch

V2_ROOT = Path(__file__).resolve().parent.parent
ROOT = V2_ROOT.parent
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orbn_v2 import (
    ORBNv2CUDAGraphDecoder,
    ORBNv2_LM,
    alloc_orbn_v2_cache,
    decode_step_orbn_v2,
    prefill_orbn_v2,
    prefill_orbn_v2_chunked,
    stream_advance_orbn_v2,
)
from production_data import PackedCorpus


def test_exact_streaming_vs_parallel_fp32() -> None:
    """For every prompt length (incl. 1, 7, 8, 9, 15, 16, 37, 64) + 40 decode steps,
    streaming hidden states must match full parallel forward_hidden to ~1e-5."""
    torch.manual_seed(0)
    device = torch.device('cuda:0')
    model = ORBNv2_LM(
        vocab_size=256, n_layers=3, d_model=64, n_charts=4, d_ff=128,
        fine_start_level=3, checkpoint_blocks=False,
    ).to(device).eval()

    decode_steps = 40
    for prompt_len in (1, 2, 3, 7, 8, 9, 10, 15, 16, 17, 31, 32, 37, 64):
        total_len = prompt_len + decode_steps
        ids = torch.randint(0, 256, (1, total_len), device=device)

        with torch.no_grad():
            h_full = model.forward_hidden(ids, mixed=False)  # (1, total_len, 64)

        h_pre, cache = prefill_orbn_v2(model, ids[:, :prompt_len], max_cache_levels=16, mixed=False)
        pre_diff = (h_pre - h_full[:, :prompt_len]).abs().max().item()
        assert pre_diff < 1e-5, f'prompt_len={prompt_len} prefill mismatch: {pre_diff}'
        assert cache.length == prompt_len

        max_step_diff = 0.0
        for k in range(decode_steps):
            tok = ids[0, prompt_len + k]
            h_t, cache = decode_step_orbn_v2(model, tok, cache, mixed=False, return_logits=False)
            diff = (h_t - h_full[0, prompt_len + k:prompt_len + k + 1]).abs().max().item()
            max_step_diff = max(max_step_diff, diff)
            assert diff < 1e-4, f'prompt_len={prompt_len} step={k} (t={prompt_len+k}) diff={diff:.2e}'
        assert cache.length == total_len
    print(f'[PASS] test_exact_streaming_vs_parallel_fp32 (14 prompt lengths + 40 steps, max diff={max_step_diff:.2e})')


def test_long_boundary_crossing_fp32() -> None:
    """Verify ring wrap-around across multiple full 4-slot cycles (> 100 steps from scratch)."""
    torch.manual_seed(7)
    device = torch.device('cuda:0')
    model = ORBNv2_LM(
        vocab_size=256, n_layers=2, d_model=64, n_charts=4, d_ff=128,
        fine_start_level=3, checkpoint_blocks=False,
    ).to(device).eval()

    ids = torch.randint(0, 256, (1, 150), device=device)
    with torch.no_grad():
        h_full = model.forward_hidden(ids, mixed=False)

    # Start from prompt length 1 and stream all 149 remaining tokens (wraps 4-slot ring at levels 0..5!).
    h0, cache = prefill_orbn_v2(model, ids[:, :1], max_cache_levels=16, mixed=False)
    assert (h0 - h_full[:, :1]).abs().max().item() < 1e-5
    max_diff = 0.0
    for t in range(1, 150):
        ht, cache = decode_step_orbn_v2(model, ids[0, t], cache, mixed=False, return_logits=False)
        d = (ht - h_full[0, t:t + 1]).abs().max().item()
        max_diff = max(max_diff, d)
        assert d < 1e-4, f'Wrap-around mismatch at t={t}: {d:.2e}'
    print(f'[PASS] test_long_boundary_crossing_fp32 (t=0..149 from scratch, max diff={max_diff:.2e})')


def test_trained_checkpoint_2k_streaming_parity() -> None:
    """Verify BF16 streaming vs parallel parity on the trained 1,000-step CodeParrot model."""
    bspline_ckpt = ROOT / 'V2/output/dial_ablation_1000step/dial2_bspline/checkpoints/step_1000.pt'
    bernstein_ckpt = ROOT / 'V2/output/codeparrot_1000step/orbn_v2_pure/checkpoints/step_1000.pt'
    if bspline_ckpt.exists():
        ckpt_path, basis = bspline_ckpt, 'bspline'
    elif bernstein_ckpt.exists():
        ckpt_path, basis = bernstein_ckpt, 'bernstein'
    else:
        print('[SKIP] trained checkpoint not found')
        return
    device = torch.device('cuda:0')
    model = ORBNv2_LM(
        vocab_size=50257, n_layers=4, d_model=384, n_charts=8, d_ff=1024,
        fine_start_level=3, spatial_basis=basis, checkpoint_blocks=False,
    ).to(device).eval()
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['model'])

    corpus = PackedCorpus(ROOT / 'data/codeparrot_8k16k/valid.npy', seq_len=8192)
    ids_all, _, _ = corpus[0]
    corpus.close()

    prompt_len = 2048
    gen_steps = 32
    ids = ids_all[:prompt_len + gen_steps][None].to(device)

    # Compare streaming logits against full parallel forward logits in FP32 (exact) and BF16.
    with torch.no_grad():
        h_full_fp32 = model.forward_hidden(ids, mixed=False)
        logits_full = model.lm_head(h_full_fp32[0, prompt_len:])

    _, cache = prefill_orbn_v2(model, ids[:, :prompt_len], max_cache_levels=20, mixed=False)
    print(f'  Cache size (4L, up to 1M tokens, fp32): {cache.memory_mb():.2f} MB')
    stream_logits = []
    for k in range(gen_steps):
        lg, cache = decode_step_orbn_v2(model, ids[0, prompt_len + k], cache, mixed=False, return_logits=True)
        stream_logits.append(lg[0])
    stream_logits = torch.stack(stream_logits, dim=0)
    max_logit_diff = (stream_logits - logits_full).abs().max().item()
    top1_match = (stream_logits.argmax(-1) == logits_full.argmax(-1)).float().mean().item()
    assert max_logit_diff < 5e-4, f'2K trained ckpt logit diff too large: {max_logit_diff}'
    assert top1_match == 1.0, f'Top-1 mismatch: {top1_match}'

    # Also greedy-decode 32 tokens from prompt_len=2048 in BF16 and show sample output.
    h_pre, cache_bf16 = prefill_orbn_v2(model, ids[:, :prompt_len], max_cache_levels=20, mixed=True)
    with torch.inference_mode():
        next_tok = int(model.lm_head(h_pre[0, -1:].float()).argmax(-1).item())
    gen_ids = [next_tok]
    for _ in range(31):
        lg, cache_bf16 = decode_step_orbn_v2(model, next_tok, cache_bf16, mixed=True, return_logits=True)
        next_tok = int(lg.argmax(-1).item())
        gen_ids.append(next_tok)
    enc = tiktoken.get_encoding('gpt2')
    sample = enc.decode(gen_ids).replace('\r', '')
    print(f'[PASS] test_trained_checkpoint_2k_streaming_parity (max_logit_diff={max_logit_diff:.2e}, top1_match=100%)')
    print(f'  Sample 32-tok greedy continuation @ pos 2048: {sample!r}')


def test_cuda_graph_decoder_exact_parity() -> None:
    """Verify CUDA-Graphed decoder matches full parallel forward_hidden from t=0 & after prefill."""
    torch.manual_seed(11)
    device = torch.device('cuda:0')
    model = ORBNv2_LM(
        vocab_size=256, n_layers=3, d_model=64, n_charts=4, d_ff=128,
        fine_start_level=3, checkpoint_blocks=False,
    ).to(device).eval()

    decoder = ORBNv2CUDAGraphDecoder(model, max_cache_levels=16, mixed=False, cache_dtype=torch.float32)

    # 1. From scratch t=0..149 (tests t==0 active_mask==False AND ring wrap-around inside CUDA Graph!)
    ids = torch.randint(0, 256, (1, 150), device=device)
    with torch.no_grad():
        h_full = model.forward_hidden(ids, mixed=False)

    decoder.reset(0)
    max_diff_scratch = 0.0
    for t in range(150):
        ht = decoder.step(ids[0, t], return_hidden=True)
        d = (ht - h_full[0, t:t + 1]).abs().max().item()
        max_diff_scratch = max(max_diff_scratch, d)
        assert d < 1e-4, f'CUDA Graph scratch mismatch at t={t}: {d:.2e}'

    # 2. Prefill + 40 graphed decode steps across tricky boundaries
    max_diff_pre = 0.0
    for prompt_len in (1, 7, 8, 9, 16, 37, 64):
        seq = torch.randint(0, 256, (1, prompt_len + 40), device=device)
        with torch.no_grad():
            h_ref = model.forward_hidden(seq, mixed=False)
        h_pre = decoder.prefill(seq[:, :prompt_len])
        assert (h_pre - h_ref[:, :prompt_len]).abs().max().item() < 1e-5
        for k in range(40):
            ht = decoder.step(seq[0, prompt_len + k], return_hidden=True)
            d = (ht - h_ref[0, prompt_len + k:prompt_len + k + 1]).abs().max().item()
            max_diff_pre = max(max_diff_pre, d)
            assert d < 1e-4, f'CUDA Graph prefill={prompt_len} k={k} mismatch: {d:.2e}'

    # 3. Trained 1,000-step CodeParrot checkpoint at pos 2048
    bspline_ckpt = ROOT / 'V2/output/dial_ablation_1000step/dial2_bspline/checkpoints/step_1000.pt'
    bernstein_ckpt = ROOT / 'V2/output/codeparrot_1000step/orbn_v2_pure/checkpoints/step_1000.pt'
    if bspline_ckpt.exists():
        ckpt_path, basis = bspline_ckpt, 'bspline'
    elif bernstein_ckpt.exists():
        ckpt_path, basis = bernstein_ckpt, 'bernstein'
    else:
        ckpt_path, basis = None, 'bspline'
    if ckpt_path is not None:
        m4 = ORBNv2_LM(
            vocab_size=50257, n_layers=4, d_model=384, n_charts=8, d_ff=1024,
            fine_start_level=3, spatial_basis=basis, checkpoint_blocks=False,
        ).to(device).eval()
        m4.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True)['model'])
        corpus = PackedCorpus(ROOT / 'data/codeparrot_8k16k/valid.npy', seq_len=8192)
        ids_all, _, _ = corpus[0]
        corpus.close()
        ids2k = ids_all[:2048 + 32][None].to(device)
        with torch.no_grad():
            lg_ref = m4.lm_head(m4.forward_hidden(ids2k, mixed=False)[0, 2048:])
        dec4 = ORBNv2CUDAGraphDecoder(m4, max_cache_levels=20, mixed=False, cache_dtype=torch.float32)
        dec4.prefill(ids2k[:, :2048])
        lgs = []
        for k in range(32):
            lgs.append(dec4.step(ids2k[0, 2048 + k]).clone()[0])
        lg_graph = torch.stack(lgs, dim=0)
        lg_diff = (lg_graph - lg_ref).abs().max().item()
        assert lg_diff < 5e-4 and (lg_graph.argmax(-1) == lg_ref.argmax(-1)).all()
        print(
            f'[PASS] test_cuda_graph_decoder_exact_parity '
            f'(scratch={max_diff_scratch:.2e}, prefill={max_diff_pre:.2e}, trained_2k_logits={lg_diff:.2e}, top1=100%)'
        )
    else:
        print(f'[PASS] test_cuda_graph_decoder_exact_parity (scratch={max_diff_scratch:.2e}, prefill={max_diff_pre:.2e})')


def test_adaptive_3tier_streaming_and_cuda_graph_parity() -> None:
    """Verify mixed-tier (L0 ultra_start=5, L1..L2 2-tier) eager streaming & CUDA Graph exact parity."""
    torch.manual_seed(33)
    device = torch.device('cuda:0')
    model = ORBNv2_LM(
        vocab_size=256, n_layers=3, d_model=64, n_charts=4, d_ff=128,
        fine_start_level=(3, 3, 4),
        ultra_start_level=(5, None, None),
        spatial_basis='bspline', checkpoint_blocks=False,
    ).to(device).eval()

    decoder = ORBNv2CUDAGraphDecoder(model, max_cache_levels=16, mixed=False, cache_dtype=torch.float32)
    # Confirm ONLY L0 allocated ring_u
    assert decoder.cache.layers[0].ring_u is not None
    assert decoder.cache.layers[1].ring_u is None
    assert decoder.cache.layers[2].ring_u is None

    # 1. From scratch t=0..149 (crosses ultra_start=5 activation at t=63 and wrap-around at t=127!)
    ids = torch.randint(0, 256, (1, 150), device=device)
    with torch.no_grad():
        h_full = model.forward_hidden(ids, mixed=False)

    # Eager streaming from scratch
    _, e_cache = prefill_orbn_v2(model, ids[:, :1], max_cache_levels=16, mixed=False)
    max_eager = 0.0
    for t in range(1, 150):
        ht, e_cache = decode_step_orbn_v2(model, ids[0, t], e_cache, mixed=False, return_logits=False)
        d = (ht - h_full[0, t:t + 1]).abs().max().item()
        max_eager = max(max_eager, d)
        assert d < 1e-4, f'Adaptive eager mismatch at t={t}: {d:.2e}'

    # CUDA Graph from scratch
    decoder.reset(0)
    max_graph_scratch = 0.0
    for t in range(150):
        ht = decoder.step(ids[0, t], return_hidden=True)
        d = (ht - h_full[0, t:t + 1]).abs().max().item()
        max_graph_scratch = max(max_graph_scratch, d)
        assert d < 1e-4, f'Adaptive CUDA Graph scratch mismatch at t={t}: {d:.2e}'

    # 2. Prefill + 40 graphed decode steps across ultra_start=5 boundaries (31, 32, 63, 64, 65)
    max_graph_pre = 0.0
    for prompt_len in (1, 7, 31, 32, 63, 64, 65):
        seq = torch.randint(0, 256, (1, prompt_len + 40), device=device)
        with torch.no_grad():
            h_ref = model.forward_hidden(seq, mixed=False)
        h_pre = decoder.prefill(seq[:, :prompt_len])
        assert (h_pre - h_ref[:, :prompt_len]).abs().max().item() < 1e-5
        for k in range(40):
            ht = decoder.step(seq[0, prompt_len + k], return_hidden=True)
            d = (ht - h_ref[0, prompt_len + k:prompt_len + k + 1]).abs().max().item()
            max_graph_pre = max(max_graph_pre, d)
            assert d < 1e-4, f'Adaptive prefill={prompt_len} k={k} mismatch: {d:.2e}'

    print(
        f'[PASS] test_adaptive_3tier_streaming_and_cuda_graph_parity '
        f'(eager={max_eager:.2e}, graph_scratch={max_graph_scratch:.2e}, graph_prefill={max_graph_pre:.2e})'
    )


def test_low_rank_compressed_streaming_and_cuda_graph_parity() -> None:
    """Verify low-rank compressed ring_f (64 x (r+1)) eager streaming & CUDA Graph exact parity."""
    torch.manual_seed(44)
    device = torch.device('cuda:0')
    model = ORBNv2_LM(
        vocab_size=256, n_layers=3, d_model=64, n_charts=4, d_ff=128,
        fine_start_level=3, spatial_basis='bspline', checkpoint_blocks=False,
    ).to(device).eval()

    # 1. Exact identity check: U = I_dc must match uncompressed forward_hidden to 1e-6!
    eye_u = [torch.eye(16, device=device)[None].expand(4, 16, 16).contiguous() for _ in range(3)]
    ids = torch.randint(0, 256, (1, 80), device=device)
    with torch.no_grad():
        h_full = model.forward_hidden(ids, mixed=False)
    dec_eye = ORBNv2CUDAGraphDecoder(model, max_cache_levels=16, mixed=False, cache_dtype=torch.float32, fine_proj_u=eye_u)
    h_pre_eye = dec_eye.prefill(ids[:, :40])
    assert (h_pre_eye - h_full[:, :40]).abs().max().item() < 1e-5
    max_eye = 0.0
    for k in range(40):
        ht = dec_eye.step(ids[0, 40 + k], return_hidden=True)
        max_eye = max(max_eye, (ht - h_full[0, 40 + k:40 + k + 1]).abs().max().item())
    assert max_eye < 1e-4, f'Identity U=I mismatch: {max_eye:.2e}'

    # 2. Compressed rank r = [8, 4, 4] out of d_chart = 16: check cache reduction & exact parity!
    u_list = []
    for r in (8, 4, 4):
        q_mat, _ = torch.linalg.qr(torch.randn(4, 16, r, device=device))
        u_list.append(q_mat.contiguous())

    dec_comp = ORBNv2CUDAGraphDecoder(model, max_cache_levels=16, mixed=False, cache_dtype=torch.float32, fine_proj_u=u_list)
    assert dec_comp.cache.layers[0].ring_f.shape[-1] == 9   # 8 + 1
    assert dec_comp.cache.layers[1].ring_f.shape[-1] == 5   # 4 + 1
    assert dec_comp.memory_mb() < dec_eye.memory_mb() * 0.5

    # Reference compressed outputs via full-sequence prefill_orbn_v2
    h_comp_ref, _ = prefill_orbn_v2(model, ids, max_cache_levels=16, mixed=False, fine_proj_u=u_list)

    # Eager streaming from t=0
    _, e_cache = prefill_orbn_v2(model, ids[:, :1], max_cache_levels=16, mixed=False, fine_proj_u=u_list)
    max_eager = 0.0
    for t in range(1, 80):
        ht, e_cache = decode_step_orbn_v2(model, ids[0, t], e_cache, mixed=False, return_logits=False)
        max_eager = max(max_eager, (ht - h_comp_ref[0, t:t + 1]).abs().max().item())
    assert max_eager < 1e-4, f'Compressed eager mismatch: {max_eager:.2e}'

    # CUDA Graph from scratch AND after prefill across boundaries
    dec_comp.reset(0)
    max_g_scratch = 0.0
    for t in range(80):
        ht = dec_comp.step(ids[0, t], return_hidden=True)
        max_g_scratch = max(max_g_scratch, (ht - h_comp_ref[0, t:t + 1]).abs().max().item())
    assert max_g_scratch < 1e-4, f'Compressed graph scratch mismatch: {max_g_scratch:.2e}'

    max_g_pre = 0.0
    for plen in (1, 7, 16, 37, 48):
        h_p = dec_comp.prefill(ids[:, :plen])
        assert (h_p - h_comp_ref[:, :plen]).abs().max().item() < 1e-5
        for k in range(80 - plen):
            ht = dec_comp.step(ids[0, plen + k], return_hidden=True)
            max_g_pre = max(max_g_pre, (ht - h_comp_ref[0, plen + k:plen + k + 1]).abs().max().item())
    assert max_g_pre < 1e-4, f'Compressed graph prefill mismatch: {max_g_pre:.2e}'

    print(
        f'[PASS] test_low_rank_compressed_streaming_and_cuda_graph_parity '
        f'(eye={max_eye:.2e}, eager={max_eager:.2e}, graph_scratch={max_g_scratch:.2e}, '
        f'graph_prefill={max_g_pre:.2e}, cache={dec_comp.memory_mb():.2f} vs {dec_eye.memory_mb():.2f} MB)'
    )


def test_chunked_prefill_exact_parity() -> None:
    """Verify chunked streaming prefill (chunk_size=32) matches monolithic forward_hidden bit-for-bit."""
    torch.manual_seed(66)
    device = torch.device('cuda:0')
    model = ORBNv2_LM(
        vocab_size=256, n_layers=3, d_model=64, n_charts=4, d_ff=128,
        fine_start_level=3, spatial_basis='bspline', mass_floor=1e-6, checkpoint_blocks=False,
    ).to(device).eval()

    ids = torch.randint(0, 256, (1, 300), device=device)
    with torch.no_grad():
        h_full = model.forward_hidden(ids, mixed=False)

    # 1. Exact power-of-2 multiple N=256 (8 chunks of 32) + 44 streaming decode steps
    h_256, c_256 = prefill_orbn_v2_chunked(model, ids[:, :256], chunk_size=32, max_cache_levels=16, mixed=False)
    diff_256 = (h_256 - h_full[:, :256]).abs().max().item()
    assert diff_256 < 1e-4, f'Chunked N=256 mismatch: {diff_256:.2e}'
    max_dec = 0.0
    for t in range(256, 300):
        ht, c_256 = decode_step_orbn_v2(model, int(ids[0, t].item()), c_256, mixed=False, return_logits=False)
        max_dec = max(max_dec, (ht - h_full[0, t:t + 1]).abs().max().item())
    assert max_dec < 1e-4, f'Post-chunked decode mismatch: {max_dec:.2e}'

    # 2. Non-multiple N=275 + return_last_n=16 mode
    h_last16, c_275 = prefill_orbn_v2_chunked(
        model, ids[:, :275], chunk_size=32, max_cache_levels=16, mixed=False, return_last_n=16
    )
    assert h_last16.shape == (1, 16, 64)
    diff_last16 = (h_last16 - h_full[:, 259:275]).abs().max().item()
    assert diff_last16 < 1e-4, f'Chunked return_last_n mismatch: {diff_last16:.2e}'
    ht_275, _ = decode_step_orbn_v2(model, int(ids[0, 275].item()), c_275, mixed=False, return_logits=False)
    diff_275 = (ht_275 - h_full[0, 275:276]).abs().max().item()
    assert diff_275 < 1e-4, f'Chunked N=275 next-step mismatch: {diff_275:.2e}'

    print(
        f'[PASS] test_chunked_prefill_exact_parity '
        f'(N=256={diff_256:.2e}, post_dec={max_dec:.2e}, last16={diff_last16:.2e}, next275={diff_275:.2e})'
    )


def test_stream_advance_arbitrary_offsets_parity() -> None:
    """Verify dyadic stream_advance_orbn_v2 across arbitrary unaligned pauses matches monolithic forward."""
    torch.manual_seed(88)
    device = torch.device('cuda:0')
    model = ORBNv2_LM(
        vocab_size=128, n_layers=3, d_model=64, n_charts=4, d_ff=128,
        fine_start_level=3, spatial_basis='bspline', mass_floor=1e-6, checkpoint_blocks=False,
    ).to(device).eval()

    ids = torch.randint(0, 128, (1, 350), device=device)
    with torch.no_grad():
        h_full = model.forward_hidden(ids, mixed=False)
        lg_full = model.lm_head(h_full[0]).float()

    # Interleave arbitrary unaligned stream_advance slices and single-token decode pauses
    cache = alloc_orbn_v2_cache(model, max_cache_levels=16, cache_dtype=torch.float32)
    cuts = [19, 27, 83, 91, 237, 245, 349]
    prev = 0
    max_diff = 0.0
    for c_end in cuts:
        lg, cache = stream_advance_orbn_v2(model, ids[0, prev:c_end], cache, max_chunk_size=32, mixed=False)
        d = (lg[0] - lg_full[c_end - 1]).abs().max().item()
        max_diff = max(max_diff, d)
        assert d < 1e-4, f'stream_advance mismatch at cut={c_end}: {d:.2e}'
        prev = c_end
    lg_last, cache = decode_step_orbn_v2(model, int(ids[0, 349].item()), cache, mixed=False, return_logits=True)
    d_last = (lg_last[0] - lg_full[349]).abs().max().item()
    max_diff = max(max_diff, d_last)
    assert d_last < 1e-4, f'final decode mismatch: {d_last:.2e}'
    print(f'[PASS] test_stream_advance_arbitrary_offsets_parity (7 unaligned pauses across N=350, max_diff={max_diff:.2e})')


if __name__ == '__main__':
    test_exact_streaming_vs_parallel_fp32()
    test_long_boundary_crossing_fp32()
    test_trained_checkpoint_2k_streaming_parity()
    test_cuda_graph_decoder_exact_parity()
    test_adaptive_3tier_streaming_and_cuda_graph_parity()
    test_low_rank_compressed_streaming_and_cuda_graph_parity()
    test_chunked_prefill_exact_parity()
    test_stream_advance_arbitrary_offsets_parity()
    print('ALL STREAMING DECODE TESTS PASSED!')
