"""'Grade School -> Higher Education' Curriculum Verification on PG-19 256K Books:

Loads the trained `orbn_v2_1k.pt` checkpoint (104.86M tok @ 1K, 22.37 min, val_1K=93.68, val_256K=1,958),
cleanly expands `max_level_buckets` from 10 -> 18 (levels 10..17 softly gated at init),
and trains for just 25 optimizer steps x (4 distinct 256K books accumulated/step) = 26.21M tokens (~9.5 min).

Total curriculum GPU time (~32 min) is STILL LESS than training from scratch at 256K (~38 min compute / 47 min wall),
letting us directly test whether Grade School (1K) -> University (256K) crushes ALL THREE baselines!
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch

V2_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(__file__).resolve().parent
DATA_DIR = V2_ROOT.parent / 'data' / 'pg19_256k'
OUT_DIR = V2_ROOT / 'output' / 'pg19_256k_efficiency'
for p in (V2_ROOT, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from orbn_v2 import ORBNv2Config, ORBNv2_LM
from run_pg19_256k_efficiency import (
    VOCAB_SIZE,
    SingleBookWindowSampler,
    _build_fixed_val_slices,
    evaluate_horizon,
)


def expand_orbn_level_buckets(src_state: dict[str, torch.Tensor], dst_model: ORBNv2_LM, old_buckets: int = 10) -> None:
    """Copy all weights from a 10-bucket ORBN v2 checkpoint into an 18-bucket model cleanly."""
    dst_state = dst_model.state_dict()
    h = dst_model.n_charts
    new_buckets = dst_model.blocks[0].mixer.max_level_buckets

    for k, v_src in src_state.items():
        if k not in dst_state:
            raise KeyError(f'Unexpected key in source checkpoint: {k}')
        v_dst = dst_state[k]
        if v_src.shape == v_dst.shape:
            v_dst.copy_(v_src)
        elif k.endswith(('raw_prior_coarse', 'raw_prior_fine')):
            # (H, L): replicate trained far-field bucket (old_buckets - 1) into new levels
            v_dst[:, :old_buckets].copy_(v_src)
            v_dst[:, old_buckets:].copy_(v_src[:, old_buckets - 1:old_buckets])
        elif k.endswith('fine_residual_scale'):
            v_dst[:, :old_buckets].copy_(v_src)
            v_dst[:, old_buckets:].copy_(v_src[:, old_buckets - 1:old_buckets])
        elif k.endswith('level_bias'):
            # Keep levels 0..9 exact; softly gate newly unlocked levels 10..17 at sigmoid(-2.5) ~ 0.075
            v_dst[:, :old_buckets].copy_(v_src)
            v_dst[:, old_buckets:].fill_(-2.5)
        elif k.endswith('level_gate_proj.weight'):
            # (H * L, d_model)
            d_in = v_src.shape[1]
            w_src = v_src.view(h, old_buckets, d_in)
            w_dst = v_dst.view(h, new_buckets, d_in)
            w_dst[:, :old_buckets, :].copy_(w_src)
            w_dst[:, old_buckets:, :].copy_(w_src[:, old_buckets - 1:old_buckets, :] * 0.25)
        elif k.endswith('level_gate_proj.bias'):
            b_src = v_src.view(h, old_buckets)
            b_dst = v_dst.view(h, new_buckets)
            b_dst[:, :old_buckets].copy_(b_src)
            b_dst[:, old_buckets:].zero_()
        else:
            raise ValueError(f'Unhandled shape mismatch on {k}: src={tuple(v_src.shape)} vs dst={tuple(v_dst.shape)}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', default=str(OUT_DIR / 'orbn_v2_1k.pt'))
    parser.add_argument('--data-dir', default=str(DATA_DIR))
    parser.add_argument('--output-dir', default=str(OUT_DIR))
    parser.add_argument('--steps', type=int, default=25)
    parser.add_argument('--grad-accum', type=int, default=4)
    parser.add_argument('--eval-every', type=int, default=5)
    parser.add_argument('--lr', type=float, default=2.5e-4)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--seed', type=int, default=142)
    args = parser.parse_args()

    # Keep Windows awake while GPU trains
    if sys.platform == 'win32':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    torch.cuda.set_per_process_memory_fraction(0.92, device=0)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    tr_toks = np.load(data_dir / 'train.npy', mmap_mode='r')
    tr_bounds = np.load(data_dir / 'train_bounds.npy')
    va_toks = np.load(data_dir / 'valid.npy', mmap_mode='r')
    va_bounds = np.load(data_dir / 'valid_bounds.npy')

    # Exact same held-out validation slices as the 3-arm benchmark (4 full books on val_256k!)
    val_sets = {
        '1k': _build_fixed_val_slices(va_toks, va_bounds, 1024, 32, seed=1001),
        '16k': _build_fixed_val_slices(va_toks, va_bounds, 16384, 4, seed=1002),
        '64k': _build_fixed_val_slices(va_toks, va_bounds, 65536, 2, seed=1003),
        '256k': _build_fixed_val_slices(va_toks, va_bounds, 262144, min(4, len(va_bounds) - 1), seed=1004),
    }

    device = torch.device('cuda:0')
    model = ORBNv2_LM.from_config(ORBNv2Config(
        vocab_size=VOCAB_SIZE, n_layers=4, d_model=384, n_charts=8, d_ff=1024,
        fine_start_level=3, spatial_basis='bspline', max_level_buckets=18,
        checkpoint_blocks=True,
    )).to(device)

    src_state = torch.load(args.ckpt, map_location=device, weights_only=True)
    expand_orbn_level_buckets(src_state, model, old_buckets=10)
    del src_state

    seq_len = 262144
    tok_per_step = seq_len * args.grad_accum
    sampler = SingleBookWindowSampler(tr_toks, tr_bounds, seq_len=seq_len, seed=args.seed)

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        exempt = p.ndim < 2 or any(
            k in name for k in (
                'norm', 'embedding', 'bias',
                'raw_prior', 'fine_residual_scale', 'ultra_residual_scale', 'level_bias',
            )
        )
        (no_decay if exempt else decay).append(p)
    optimizer = torch.optim.AdamW(
        [{'params': decay, 'weight_decay': 0.1}, {'params': no_decay, 'weight_decay': 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=True,
    )

    def lr_lambda(s: int) -> float:
        if args.warmup > 0 and s < args.warmup:
            return float(s + 1) / float(args.warmup)
        prog = min(1.0, max(0.0, (s - args.warmup) / max(1, args.steps - args.warmup)))
        return 0.12 + 0.44 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(
        f'\n=== Curriculum Phase 2 ("Higher Education"): ORBN 1K -> 256K '
        f'(steps={args.steps}, accum={args.grad_accum} books/step = {tok_per_step/1e6:.2f}M tok/step, '
        f'total_ext={args.steps * tok_per_step / 1e6:.2f}M tok) ===',
        flush=True,
    )

    def _run_eval(step_idx: int, ext_sec: float) -> dict:
        e1 = evaluate_horizon(model, val_sets['1k'], ce_chunk_size=1024)
        e16 = evaluate_horizon(model, val_sets['16k'], ce_chunk_size=1024)
        e64 = evaluate_horizon(model, val_sets['64k'], ce_chunk_size=1024)
        e256 = evaluate_horizon(model, val_sets['256k'], ce_chunk_size=1024, compute_bins=True)
        b = e256['position_bins']
        pt = dict(
            ext_step=step_idx,
            ext_tokens=step_idx * tok_per_step,
            total_tokens=104_857_600 + step_idx * tok_per_step,
            ext_seconds=round(ext_sec, 2),
            ext_gpu_minutes=round(ext_sec / 60.0, 3),
            total_gpu_minutes=round(22.368 + ext_sec / 60.0, 3),
            val_1k=e1,
            val_16k=e16,
            val_64k=e64,
            val_256k=e256,
        )
        print(
            f'  >>> [orbn_1k->256k] EVAL @ ext s{step_idx:2d} (+{step_idx*tok_per_step/1e6:5.2f}M tok, '
            f'+{ext_sec/60.0:4.2f}m / tot {22.368 + ext_sec/60.0:5.2f}m): '
            f'1K={e1["ppl"]:6.2f} | 16K={e16["ppl"]:6.2f} | 64K={e64["ppl"]:6.2f} | 256K={e256["ppl"]:6.2f} | '
            f'bins(0-1K:{b["0-1K"]:.1f}, 4-16K:{b["4K-16K"]:.1f}, 16-64K:{b["16K-64K"]:.1f}, 64-256K:{b["64K-256K"]:.1f})',
            flush=True,
        )
        return pt

    eval_curve = [_run_eval(0, 0.0)]

    torch.cuda.reset_peak_memory_stats()
    ext_seconds = 0.0
    train_history = []
    model.train()

    for step in range(1, args.steps + 1):
        ts = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_nll = 0.0
        for _ in range(args.grad_accum):
            ids = sampler.sample_batch(1).to(device, non_blocking=True)
            loss, stats = model.chunked_nll(ids, mixed=True, ce_chunk_size=1024)
            (loss / args.grad_accum).backward()
            step_nll += float(stats['nll'].item()) / args.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize()
        ext_seconds += time.perf_counter() - ts

        cur_lr = optimizer.param_groups[0]['lr']
        tps = (step * tok_per_step) / max(ext_seconds, 1e-6)
        train_history.append(dict(
            ext_step=step,
            ext_tokens=step * tok_per_step,
            ext_seconds=round(ext_seconds, 2),
            tok_per_sec=round(tps, 1),
            nll=round(step_nll, 5),
            ppl=round(math.exp(min(step_nll, 20.0)), 3),
            lr=cur_lr,
        ))
        print(
            f'  [orbn_1k->256k] ext s{step:2d}/{args.steps} (+{step*tok_per_step/1e6:5.2f}M tok) | '
            f'train_ppl={math.exp(min(step_nll, 20.0)):6.2f} | lr={cur_lr:.2e} | '
            f't={ext_seconds:5.1f}s ({tps:6.0f} tok/s)',
            flush=True,
        )
        if (step % args.eval_every == 0) or step == args.steps:
            eval_curve.append(_run_eval(step, ext_seconds))

    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
    torch.save(model.state_dict(), out_dir / 'orbn_v2_curriculum_1k_to_256k.pt')
    result = dict(
        arm='orbn_v2_curriculum_1k_to_256k',
        base_ckpt=args.ckpt,
        base_tokens=104_857_600,
        base_gpu_minutes=22.368,
        ext_steps=args.steps,
        ext_grad_accum=args.grad_accum,
        ext_tokens=args.steps * tok_per_step,
        ext_seconds=round(ext_seconds, 2),
        ext_gpu_minutes=round(ext_seconds / 60.0, 3),
        total_tokens=104_857_600 + args.steps * tok_per_step,
        total_gpu_minutes=round(22.368 + ext_seconds / 60.0, 3),
        avg_ext_tok_per_sec=round((args.steps * tok_per_step) / max(ext_seconds, 1e-6), 1),
        peak_vram_gb=round(peak_vram_gb, 2),
        train_history=train_history,
        eval_curve=eval_curve,
    )
    out_json = out_dir / 'curriculum_1k_to_256k.json'
    out_json.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'\nSaved curriculum extension result -> {out_json}', flush=True)


if __name__ == '__main__':
    main()
