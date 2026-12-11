"""Stage B: Late-Stage SpectralHingeLoss Cooldown on a Copy of the 12L Golden Checkpoint.

Loads the immutable Golden Checkpoint (never overwriting it), runs a 60-step low-LR
cooldown with per-chart SpectralHingeLoss (cycling 2 layers per step through all 12 layers
so 10 layers stay on the fast fused kernel), then re-fits SVD bases and re-runs the exact
Stage A Precision (SVD_95 error, delta-NLL) and Canary (cross_file_random) battery.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path.cwd()
V2_ROOT = ROOT / 'V2'
BENCH_DIR = V2_ROOT / 'benchmarks'
for p in (V2_ROOT, BENCH_DIR, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_code_long import build_identifier_token_mask
from orbn_v2 import ORBNv2Config, ORBNv2_LM
from orbn_v2.masking import prediction_mask
from production_data import PackedCorpus, make_dataloader
from run_codeparrot_spectral import evaluate_v2_long, evaluate_v2_repobench
from run_spectral_compression_12l import (
    _CompressedMixerPatch,
    compressed_cache_mb_12l,
    fit_residual_svd_bases,
    measure_svd95_precision,
)


def main() -> None:
    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)
    random.seed(123)
    np.random.seed(123)

    out_dir = V2_ROOT / 'output' / 'spectral_compress_12l'
    golden_ckpt = out_dir / 'golden_12l_64dim.pt'
    stage_a = json.loads((out_dir / 'stage_a_zero_shot_svd.json').read_text(encoding='utf-8'))
    anchor = stage_a['anchor']

    device = torch.device('cuda:0')
    cfg = ORBNv2Config(
        vocab_size=50257, n_layers=12, d_model=768, n_charts=12, d_ff=2048,
        fine_start_level=3, spatial_basis='bspline', checkpoint_blocks=True,
    )
    model = ORBNv2_LM.from_config(cfg).to(device)
    model.load_state_dict(torch.load(golden_ckpt, map_location='cpu', weights_only=False)['model'])

    data_dir = ROOT / 'data/codeparrot_8k16k'
    train_corpus = PackedCorpus(data_dir / 'train.npy', seq_len=8192)
    train_loader = make_dataloader(train_corpus, batch_size=1, shuffle=True, seed=99)
    val8_corpus = PackedCorpus(data_dir / 'valid.npy', seq_len=8192)
    val8_loader = make_dataloader(val8_corpus, batch_size=1, shuffle=False)
    val16_corpus = PackedCorpus(data_dir / 'valid_long.npy', seq_len=16384)
    val16_loader = make_dataloader(val16_corpus, batch_size=1, shuffle=False)
    repobench_path = data_dir / 'repobench_python_v1_1.json'
    ident_mask = build_identifier_token_mask()

    # Low-LR cooldown optimizer (same weight-decay exemptions)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        exempt = p.ndim < 2 or any(
            k in name for k in ('norm', 'embedding', 'bias', 'raw_prior', 'fine_residual_scale', 'ultra_residual_scale', 'level_bias')
        )
        (no_decay if exempt else decay).append(p)

    steps = 60
    base_lr = 5e-5
    spectral_weight = 0.05
    optimizer = torch.optim.AdamW(
        [{'params': decay, 'weight_decay': 0.1}, {'params': no_decay, 'weight_decay': 0.0}],
        lr=base_lr,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: 0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, steps))))
    )

    print(f'=== Stage B: {steps}-step SpectralHingeLoss Cooldown (lr={base_lr}, w_spec={spectral_weight}) ===', flush=True)
    model.train()
    t0 = time.perf_counter()
    step = 0
    history = []
    train_loader.sampler.set_epoch(1)

    for batch in train_loader:
        if step >= steps:
            break
        ids = batch[0].to(device, non_blocking=True)
        mask = batch[1].to(device, dtype=torch.bool, non_blocking=True)
        seq = batch[2].to(device, non_blocking=True)
        adjacent = prediction_mask(ids, mask, seq)
        if not bool(adjacent.any()):
            continue

        # Select 2 layers per step to return spectral residual (every layer hit 10x across 60 steps!)
        spec_layers = {(2 * step) % 12, (2 * step + 1) % 12}

        optimizer.zero_grad(set_to_none=True)
        all_valid = bool(mask.all().item())
        single_doc = bool((seq[:, :1] == seq).all().item())
        single_doc_verified = all_valid and single_doc

        residuals = []
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=True):
            x = model.embedding(ids)
            for l_idx, blk in enumerate(model.blocks):
                want_r = l_idx in spec_layers
                if want_r:
                    def _run_spec(h_in, b=blk):
                        y, sp = b(
                            h_in, attention_mask=mask, sequence_ids=seq,
                            return_spectral_residual=True, spectral_max_queries=192,
                            single_doc_verified=single_doc_verified,
                        )
                        return y, (y.new_zeros((0,)) if sp is None else sp)
                    x, sp = checkpoint(_run_spec, x, use_reentrant=False)
                    residuals.append((blk, sp if sp.numel() > 0 else None))
                else:
                    def _run_fast(h_in, b=blk):
                        y, _ = b(
                            h_in, attention_mask=mask, sequence_ids=seq,
                            return_spectral_residual=False,
                            single_doc_verified=single_doc_verified,
                        )
                        return y
                    x = checkpoint(_run_fast, x, use_reentrant=False)
            hidden = model.norm_f(x)

        positions = torch.arange(ids.numel(), device=device).reshape_as(ids)
        queries = positions[..., :-1][adjacent]
        targets = ids[..., 1:][adjacent]
        flat_h = hidden.reshape(-1, model.d_model)
        parts = []
        for s_i in range(0, len(queries), 1024):
            q = queries[s_i:s_i + 1024]
            t = targets[s_i:s_i + 1024]
            def _ce(h_s, t_s):
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=True):
                    return F.cross_entropy(model.lm_head(h_s).float(), t_s, reduction='mean')
            parts.append(checkpoint(_ce, flat_h[q], t, use_reentrant=False) * len(q))
        nll = torch.stack(parts).sum() / len(queries)

        s_losses, s_prices, s_viols = [], [], []
        for blk, res in residuals:
            if res is not None and res.ndim == 3 and res.shape[0] >= 2 and res.shape[1] >= 4:
                m_modes, q_cnt, _ = res.shape
                r_chart = res.float().view(m_modes, q_cnt, model.n_charts, model.d_model // model.n_charts)
                r_chart = r_chart.permute(2, 0, 1, 3).contiguous()
                c_rms = r_chart.square().mean(dim=(-3, -2, -1), keepdim=True).add(1e-8).sqrt()
                r_norm = r_chart / (c_rms * math.sqrt(float(m_modes * q_cnt)))
                au = blk.spectral_hinge(r_norm)
                s_losses.append(au['loss'].mean())
                s_prices.append(au['price'].detach().mean())
                s_viols.append(au['violation'].detach().mean())

        spec_loss = torch.stack(s_losses).mean() if s_losses else nll.new_zeros(())
        spec_price = torch.stack(s_prices).mean().item() if s_prices else 0.0
        spec_viol = torch.stack(s_viols).mean().item() if s_viols else 0.0
        loss = nll + spectral_weight * spec_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize()
        step += 1

        if step == 1 or step % 12 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            history.append(dict(step=step, nll=float(nll.item()), sloss=float(spec_loss.item()), price=spec_price, viol=spec_viol, t=elapsed))
            print(
                f'  [cooldown] step {step:2d}/{steps} | nll={nll.item():.4f} | '
                f'sloss={spec_loss.item():.3f} price={spec_price:.2f} viol={spec_viol:+.2f} | t={elapsed:.1f}s',
                flush=True,
            )

    # Save cooldown checkpoint separately (Golden Checkpoint remains untouched!)
    cool_ckpt = out_dir / 'cooldown_12l_64dim.pt'
    torch.save(dict(step=1000 + steps, model=model.state_dict(), history=history), cool_ckpt)
    model.eval()
    model.checkpoint_blocks = False

    # Evaluate uncompressed post-cooldown model first
    cool_8k = evaluate_v2_long(model, val8_loader, ident_mask, max_batches=16, ce_chunk_size=1024)
    cool_16k = evaluate_v2_long(model, val16_loader, ident_mask, max_batches=10, ce_chunk_size=1024)
    cool_rb = evaluate_v2_repobench(model, repobench_path, max_seq_len=8192, max_examples_per_split=48, ce_chunk_size=1024)
    print(
        f"\n[POST-COOLDOWN 64-dim] val8K={cool_8k['perplexity']:.3f} (dNLL vs Anchor={cool_8k['nll']-anchor['val8k_nll']:+.5f}) | "
        f"val16K={cool_16k['perplexity']:.3f} (dNLL={cool_16k['nll']-anchor['val16k_nll']:+.5f}) | "
        f"RB-in={cool_rb['in_file']['perplexity']:.2f} | RB-cf1={cool_rb['cross_file_first']['perplexity']:.2f} | "
        f"CANARY RB-cfr={cool_rb['cross_file_random']['perplexity']:.2f}",
        flush=True,
    )

    # Fit fresh SVD bases on the exact same 8 calibration docs
    calib_batches = [train_corpus[i][0] for i in range(8)]
    u_calib, _, k95_cool = fit_residual_svd_bases(model, calib_batches, max_queries_per_batch=512, mixed=True)
    print(f'Golden   k95 per layer: {stage_a["k95_calib_per_layer"]}', flush=True)
    print(f'Cooldown k95 per layer: {k95_cool}', flush=True)

    val_probe_ids = val16_corpus[0][0][:8192]
    schedules = {
        'r32_uniform': [32] * 12,
        'r16_L0_32': [32] + [16] * 11,
        'r16_uniform': [16] * 12,
        'r12_L0_24': [24] + [12] * 11,
        'r8_L0_24': [24] + [8] * 11,
    }

    report = dict(
        cooldown_checkpoint=str(cool_ckpt),
        k95_golden=stage_a['k95_calib_per_layer'],
        k95_cooldown=k95_cool,
        cooldown_history=history,
        post_cooldown_64d=dict(
            val8k_nll=cool_8k['nll'], val8k_ppl=cool_8k['perplexity'],
            val16k_nll=cool_16k['nll'], val16k_ppl=cool_16k['perplexity'],
            rb_in=cool_rb['in_file']['perplexity'],
            rb_cf1=cool_rb['cross_file_first']['perplexity'],
            rb_cfr=cool_rb['cross_file_random']['perplexity'],
        ),
        compressed_sweep={},
    )

    print('\n' + '=' * 128)
    print(
        f'{"Schedule (Cooldown)":20s} | {"Cache":>8s} | {"SVD95 Err (vs ZS)":>20s} | '
        f'{"dNLL_8K*":>9s} | {"val8K":>6s} | {"dNLL_16K*":>9s} | {"val16K":>6s} | '
        f'{"RB-in":>6s} | {"RB-cf1":>6s} | {"CANARY cfr":>10s}'
    )
    print('-' * 128)
    for name, ranks in schedules.items():
        prec = measure_svd95_precision(model, val_probe_ids, u_calib, ranks, max_queries=512, mixed=True)
        with _CompressedMixerPatch(model, u_calib, ranks):
            r8 = evaluate_v2_long(model, val8_loader, ident_mask, max_batches=16, ce_chunk_size=1024)
            r16 = evaluate_v2_long(model, val16_loader, ident_mask, max_batches=10, ce_chunk_size=1024)
            rb = evaluate_v2_repobench(model, repobench_path, max_seq_len=8192, max_examples_per_split=48, ce_chunk_size=1024)

        dn8_anc = r8['nll'] - anchor['val8k_nll']
        dn16_anc = r16['nll'] - anchor['val16k_nll']
        dn8_cool = r8['nll'] - cool_8k['nll']
        dn16_cool = r16['nll'] - cool_16k['nll']
        c_mb = compressed_cache_mb_12l(ranks)
        zs_err = stage_a['zero_shot_sweep'][name]['precision']['mean_svd95_energy_err']

        report['compressed_sweep'][name] = dict(
            ranks=ranks,
            cache_mb_bf16=round(c_mb, 2),
            precision=prec,
            zs_svd95_err=zs_err,
            val8k_nll=r8['nll'], val8k_ppl=r8['perplexity'],
            delta_nll_8k_vs_anchor=dn8_anc, delta_nll_8k_vs_cooldown=dn8_cool,
            val16k_nll=r16['nll'], val16k_ppl=r16['perplexity'],
            delta_nll_16k_vs_anchor=dn16_anc, delta_nll_16k_vs_cooldown=dn16_cool,
            rb_in=rb['in_file']['perplexity'],
            rb_cf1=rb['cross_file_first']['perplexity'],
            rb_cfr=rb['cross_file_random']['perplexity'],
        )
        print(
            f'{name:20s} | {c_mb:5.1f} MB | {prec["mean_svd95_energy_err"]:8.5f} (ZS {zs_err:.5f}) | '
            f'{dn8_anc:+9.5f} | {r8["perplexity"]:6.2f} | {dn16_anc:+9.5f} | {r16["perplexity"]:6.2f} | '
            f'{rb["in_file"]["perplexity"]:6.2f} | {rb["cross_file_first"]["perplexity"]:6.2f} | '
            f'{rb["cross_file_random"]["perplexity"]:10.2f}',
            flush=True,
        )
    print('=' * 128, flush=True)
    print('(*dNLL_8K* and dNLL_16K* are measured vs the untouched Golden 64-dim Anchor.)', flush=True)

    train_corpus.close()
    val8_corpus.close()
    val16_corpus.close()
    out_json = out_dir / 'stage_b_cooldown_svd.json'
    out_json.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Saved Stage B cooldown SVD audit -> {out_json}', flush=True)


if __name__ == '__main__':
    main()
