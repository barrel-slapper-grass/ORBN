"""3-Arm Long-Context Sample & GPU-Hour Efficiency Experiment on Genuine 256K+ PG-19 Books:
  Arm 1: ORBN v2 @ 256K  (4L, d=384, H=8, bspline, B=1 x 262,144 tok/step, ckpt=True)
  Arm 2: ORBN v2 @ 1K    (4L, d=384, H=8, bspline, 8 x 32 x 1,024 = 262,144 tok/step)
  Arm 3: ModernGPT @ 1K  (4L, d=384, h=8, RoPE 500k FlashAttn-2, 8 x 32 x 1,024 = 262,144 tok/step)

Strictly matched:
  - Identical 262,144 tokens per optimizer step across all 3 arms (400 steps = 104.86M tokens).
  - Identical underlying PG-19 >= 262,144-token single books (strictly single-book windows).
  - Identical AdamW (lr=6e-4 -> 6e-5 cosine, warmup=20, wd=0.1, grad_clip=1.0).
  - Tracks held-out validation PPL across 1K, 16K, 64K, and 256K (plus position bins)
    versus BOTH tokens seen (sample efficiency) AND GPU wall-clock seconds (compute efficiency).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

V2_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = V2_ROOT.parent / 'data' / 'pg19_256k'
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from orbn_v2 import ModernGPT_LM, ORBNv2Config, ORBNv2_LM


VOCAB_SIZE = 50257
POS_BINS = (
    ('0-1K', 0, 1024),
    ('1K-4K', 1024, 4096),
    ('4K-16K', 4096, 16384),
    ('16K-64K', 16384, 65536),
    ('64K-256K', 65536, 262143),
)


class SingleBookWindowSampler:
    """Samples strictly single-book contiguous windows of length `seq_len` from uint16 PG-19 corpus."""

    def __init__(self, tokens: np.ndarray, bounds: np.ndarray, seq_len: int, seed: int = 42):
        self.tokens = tokens
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)
        starts = bounds[:-1]
        ends = bounds[1:]
        lengths = ends - starts
        valid = lengths >= seq_len
        self.starts = starts[valid]
        self.max_offsets = (lengths[valid] - seq_len + 1)
        if len(self.starts) == 0:
            raise ValueError(f'No books long enough for seq_len={seq_len}')
        probs = self.max_offsets.astype(np.float64)
        self.probs = probs / probs.sum()

    def sample_batch(self, batch_size: int) -> torch.Tensor:
        book_idx = self.rng.choice(len(self.starts), size=batch_size, replace=True, p=self.probs)
        rows = []
        for bi in book_idx:
            off = int(self.rng.integers(0, int(self.max_offsets[bi])))
            s = int(self.starts[bi]) + off
            rows.append(self.tokens[s:s + self.seq_len].astype(np.int64))
        return torch.from_numpy(np.stack(rows, axis=0))


def _build_fixed_val_slices(
    tokens: np.ndarray,
    bounds: np.ndarray,
    seq_len: int,
    n_slices: int,
    seed: int,
) -> list[torch.Tensor]:
    rng = np.random.default_rng(seed)
    starts = bounds[:-1]
    ends = bounds[1:]
    lengths = ends - starts
    valid = np.where(lengths >= seq_len)[0]
    if len(valid) == 0:
        raise ValueError(f'No validation books >= {seq_len} tokens')
    slices = []
    for i in range(n_slices):
        bi = int(valid[i % len(valid)])
        max_off = int(lengths[bi]) - seq_len
        # For full-book 256K eval, always start at offset 0 (Chapter 1) on distinct books!
        off = 0 if seq_len >= 65536 else int(rng.integers(0, max_off + 1))
        s = int(starts[bi]) + off
        slices.append(torch.from_numpy(tokens[s:s + seq_len].astype(np.int64))[None])
    return slices


@torch.inference_mode()
def evaluate_horizon(
    model: torch.nn.Module,
    slices: list[torch.Tensor],
    *,
    ce_chunk_size: int = 1024,
    compute_bins: bool = False,
) -> dict:
    model.eval()
    device = model.embedding.weight.device
    tot_nll = 0.0
    tot_tok = 0
    bin_nll = {name: 0.0 for name, _, _ in POS_BINS}
    bin_cnt = {name: 0 for name, _, _ in POS_BINS}

    try:
        for sl in slices:
            ids = sl.to(device, non_blocking=True)
            hidden = model.forward_hidden(ids, mixed=True)  # (1, L, d)
            h_q = hidden[0, :-1]   # (L-1, d)
            t_q = ids[0, 1:]       # (L-1,)
            n_q = len(t_q)
            nll_vec = torch.empty((n_q,), device='cpu', dtype=torch.float32) if compute_bins else None
            for start in range(0, n_q, ce_chunk_size):
                end = min(n_q, start + ce_chunk_size)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=True):
                    logits = model.lm_head(h_q[start:end])
                per_tok = F.cross_entropy(logits.float(), t_q[start:end], reduction='none')
                tot_nll += float(per_tok.sum().item())
                tot_tok += (end - start)
                if nll_vec is not None:
                    nll_vec[start:end] = per_tok.cpu()
            if nll_vec is not None:
                for name, lo, hi in POS_BINS:
                    hi_c = min(hi, n_q)
                    if hi_c > lo:
                        bin_nll[name] += float(nll_vec[lo:hi_c].sum().item())
                        bin_cnt[name] += (hi_c - lo)
            del ids, hidden, h_q, t_q
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        model.train()
        return dict(ok=False, error='OOM')

    model.train()
    mean_nll = tot_nll / max(1, tot_tok)
    res = dict(
        ok=True,
        nll=round(mean_nll, 5),
        ppl=round(math.exp(min(mean_nll, 20.0)), 3),
        tokens=tot_tok,
    )
    if compute_bins:
        res['position_bins'] = {
            name: round(math.exp(min(bin_nll[name] / max(1, bin_cnt[name]), 20.0)), 3)
            for name, _, _ in POS_BINS if bin_cnt[name] > 0
        }
    return res


def run_arm(
    arm_name: str,
    model: torch.nn.Module,
    *,
    train_tokens: np.ndarray,
    train_bounds: np.ndarray,
    val_sets: dict[str, list[torch.Tensor]],
    val_256k_final: list[torch.Tensor],
    seq_len: int,
    micro_batch: int,
    grad_accum: int,
    steps: int,
    eval_every: int,
    lr: float,
    warmup: int,
    seed: int,
    ce_chunk_size: int,
    out_dir: Path,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tok_per_step = seq_len * micro_batch * grad_accum
    n_params = sum(p.numel() for p in model.parameters())
    n_non_emb = n_params - model.embedding.weight.numel()
    print(
        f'\n=== Arm: {arm_name} (params={n_params/1e6:.2f}M, non_emb={n_non_emb/1e6:.2f}M, '
        f'L={seq_len:,}, micro_B={micro_batch}, accum={grad_accum}, tok/step={tok_per_step:,}, steps={steps}) ===',
        flush=True,
    )

    sampler = SingleBookWindowSampler(train_tokens, train_bounds, seq_len=seq_len, seed=seed)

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
        lr=lr,
        betas=(0.9, 0.95),
        fused=True,
    )

    def lr_lambda(s: int) -> float:
        if warmup > 0 and s < warmup:
            return float(s + 1) / float(warmup)
        prog = min(1.0, max(0.0, (s - warmup) / max(1, steps - warmup)))
        return 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    device = torch.device('cuda:0')
    torch.cuda.reset_peak_memory_stats()
    train_seconds = 0.0
    train_history = []
    eval_curve = []
    model.train()

    for step in range(1, steps + 1):
        ts = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_nll = 0.0
        for _ in range(grad_accum):
            ids = sampler.sample_batch(micro_batch).to(device, non_blocking=True)
            loss, stats = model.chunked_nll(ids, mixed=True, ce_chunk_size=ce_chunk_size)
            (loss / grad_accum).backward()
            step_nll += float(stats['nll'].item()) / grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize()
        train_seconds += time.perf_counter() - ts

        if step == 1 or step % 25 == 0 or step == steps:
            tokens_seen = step * tok_per_step
            tps = tokens_seen / max(train_seconds, 1e-6)
            cur_lr = optimizer.param_groups[0]['lr']
            train_history.append(dict(
                step=step,
                tokens_seen=tokens_seen,
                train_seconds=round(train_seconds, 2),
                tok_per_sec=round(tps, 1),
                nll=round(step_nll, 5),
                ppl=round(math.exp(min(step_nll, 20.0)), 3),
                lr=cur_lr,
            ))
            print(
                f'  [{arm_name}] s{step:3d}/{steps} ({tokens_seen/1e6:6.2f}M tok) | '
                f'train_ppl={math.exp(min(step_nll, 20.0)):6.2f} | '
                f'lr={cur_lr:.2e} | t={train_seconds:6.1f}s ({tps:7.0f} tok/s)',
                flush=True,
            )

        if (eval_every > 0 and step % eval_every == 0) or step == steps:
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state_all()
            is_final = (step == steps)
            e1 = evaluate_horizon(model, val_sets['1k'], ce_chunk_size=ce_chunk_size)
            e16 = evaluate_horizon(model, val_sets['16k'], ce_chunk_size=ce_chunk_size)
            e64 = evaluate_horizon(model, val_sets['64k'], ce_chunk_size=ce_chunk_size)
            e256 = evaluate_horizon(
                model,
                val_256k_final if is_final else val_sets['256k'],
                ce_chunk_size=ce_chunk_size,
                compute_bins=True,
            )
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state_all(cuda_rng)

            pt = dict(
                step=step,
                tokens_seen=step * tok_per_step,
                train_seconds=round(train_seconds, 2),
                gpu_minutes=round(train_seconds / 60.0, 3),
                val_1k=e1,
                val_16k=e16,
                val_64k=e64,
                val_256k=e256,
            )
            eval_curve.append(pt)
            p256 = f'{e256["ppl"]:6.2f}' if e256.get('ok') else '   OOM'
            p64 = f'{e64["ppl"]:6.2f}' if e64.get('ok') else '   OOM'
            p16 = f'{e16["ppl"]:6.2f}' if e16.get('ok') else '   OOM'
            p1 = f'{e1["ppl"]:6.2f}' if e1.get('ok') else '   OOM'
            bins_str = ''
            if e256.get('ok') and 'position_bins' in e256:
                b = e256['position_bins']
                bins_str = f' | bins(0-1K:{b.get("0-1K",0):.1f}, 16-64K:{b.get("16K-64K",0):.1f}, 64-256K:{b.get("64K-256K",0):.1f})'
            print(
                f'  >>> [{arm_name}] EVAL @ s{step:3d} ({step*tok_per_step/1e6:6.2f}M tok, {train_seconds/60.0:5.2f} min): '
                f'1K={p1} | 16K={p16} | 64K={p64} | 256K={p256}{bins_str}',
                flush=True,
            )

    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
    torch.save(model.state_dict(), out_dir / f'{arm_name}.pt')
    return dict(
        arm=arm_name,
        params=n_params,
        non_emb_params=n_non_emb,
        seq_len=seq_len,
        tokens_per_step=tok_per_step,
        total_tokens=steps * tok_per_step,
        train_seconds=round(train_seconds, 2),
        train_gpu_minutes=round(train_seconds / 60.0, 3),
        avg_tok_per_sec=round((steps * tok_per_step) / max(train_seconds, 1e-6), 1),
        peak_vram_gb=round(peak_vram_gb, 2),
        train_history=train_history,
        eval_curve=eval_curve,
    )


def _interp_to_target(curve: list[dict], metric_key: str, target_ppl: float) -> tuple[float | None, float | None]:
    """Return (tokens_M, gpu_minutes) at which `curve` first reaches `<= target_ppl` via log-linear interp."""
    prev = None
    for pt in curve:
        m = pt.get(metric_key, {})
        if not m.get('ok'):
            continue
        ppl = m['ppl']
        tok_m = pt['tokens_seen'] / 1e6
        mins = pt['gpu_minutes']
        if ppl <= target_ppl:
            if prev is None:
                return tok_m, mins
            p_ppl, p_tok, p_min = prev
            if p_ppl <= ppl:
                return tok_m, mins
            frac = (math.log(p_ppl) - math.log(target_ppl)) / max(1e-9, math.log(p_ppl) - math.log(ppl))
            return p_tok + frac * (tok_m - p_tok), p_min + frac * (mins - p_min)
        prev = (ppl, tok_m, mins)
    return None, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default=str(DATA_DIR))
    parser.add_argument('--output-dir', default=str(V2_ROOT / 'output' / 'pg19_256k_efficiency'))
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--eval-every', type=int, default=50)
    parser.add_argument('--lr', type=float, default=6e-4)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.cuda.set_per_process_memory_fraction(0.92, device=0)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f'Loading PG-19 256K+ corpus from {data_dir}...', flush=True)
    tr_toks = np.load(data_dir / 'train.npy', mmap_mode='r')
    tr_bounds = np.load(data_dir / 'train_bounds.npy')
    va_toks = np.load(data_dir / 'valid.npy', mmap_mode='r')
    va_bounds = np.load(data_dir / 'valid_bounds.npy')
    print(
        f'  Train: {len(tr_toks)/1e6:.2f}M tok ({len(tr_bounds)-1} books) | '
        f'Valid: {len(va_toks)/1e6:.2f}M tok ({len(va_bounds)-1} books)',
        flush=True,
    )

    val_sets = {
        '1k': _build_fixed_val_slices(va_toks, va_bounds, 1024, 32, seed=1001),
        '16k': _build_fixed_val_slices(va_toks, va_bounds, 16384, 4, seed=1002),
        '64k': _build_fixed_val_slices(va_toks, va_bounds, 65536, 2, seed=1003),
        '256k': _build_fixed_val_slices(va_toks, va_bounds, 262144, 2, seed=1004),
    }
    n_val_books = len(va_bounds) - 1
    val_256k_final = _build_fixed_val_slices(va_toks, va_bounds, 262144, min(4, n_val_books), seed=1004)

    summary = dict(config=vars(args), arms={})

    # Arm 1: ORBN v2 @ 256K (B=1 x 262,144 tok/step)
    torch.manual_seed(args.seed)
    orbn_256k = ORBNv2_LM.from_config(ORBNv2Config(
        vocab_size=VOCAB_SIZE, n_layers=4, d_model=384, n_charts=8, d_ff=1024,
        fine_start_level=3, spatial_basis='bspline', max_level_buckets=18,
        checkpoint_blocks=True,
    )).to('cuda:0')
    summary['arms']['orbn_v2_256k'] = run_arm(
        'orbn_v2_256k', orbn_256k,
        train_tokens=tr_toks, train_bounds=tr_bounds,
        val_sets=val_sets, val_256k_final=val_256k_final,
        seq_len=262144, micro_batch=1, grad_accum=1,
        steps=args.steps, eval_every=args.eval_every,
        lr=args.lr, warmup=args.warmup, seed=args.seed,
        ce_chunk_size=1024, out_dir=out_dir,
    )
    del orbn_256k
    gc.collect()
    torch.cuda.empty_cache()

    # Arm 2: ORBN v2 @ 1K (8 x 32 x 1,024 = 262,144 tok/step)
    torch.manual_seed(args.seed)
    orbn_1k = ORBNv2_LM.from_config(ORBNv2Config(
        vocab_size=VOCAB_SIZE, n_layers=4, d_model=384, n_charts=8, d_ff=1024,
        fine_start_level=3, spatial_basis='bspline', max_level_buckets=10,
        checkpoint_blocks=False,
    )).to('cuda:0')
    summary['arms']['orbn_v2_1k'] = run_arm(
        'orbn_v2_1k', orbn_1k,
        train_tokens=tr_toks, train_bounds=tr_bounds,
        val_sets=val_sets, val_256k_final=val_256k_final,
        seq_len=1024, micro_batch=32, grad_accum=8,
        steps=args.steps, eval_every=args.eval_every,
        lr=args.lr, warmup=args.warmup, seed=args.seed,
        ce_chunk_size=1024, out_dir=out_dir,
    )
    del orbn_1k
    gc.collect()
    torch.cuda.empty_cache()

    # Arm 3: ModernGPT @ 1K (8 x 32 x 1,024 = 262,144 tok/step)
    torch.manual_seed(args.seed)
    gpt_1k = ModernGPT_LM(
        vocab_size=VOCAB_SIZE, n_layers=4, d_model=384, n_heads=8, d_ff=1024,
        rope_theta=500_000.0, checkpoint_blocks=False,
    ).to('cuda:0')
    summary['arms']['modern_gpt_1k'] = run_arm(
        'modern_gpt_1k', gpt_1k,
        train_tokens=tr_toks, train_bounds=tr_bounds,
        val_sets=val_sets, val_256k_final=val_256k_final,
        seq_len=1024, micro_batch=32, grad_accum=8,
        steps=args.steps, eval_every=args.eval_every,
        lr=args.lr, warmup=args.warmup, seed=args.seed,
        ce_chunk_size=1024, out_dir=out_dir,
    )
    del gpt_1k
    gc.collect()
    torch.cuda.empty_cache()

    # Compute Tokens-to-Target & GPU-Minutes-to-Target summary table
    crossover = {}
    for key in ('val_1k', 'val_16k', 'val_64k', 'val_256k'):
        # Pick reference target = final PPL of ORBN-1K (or best achievable across all 3 arms)
        finals = [
            summary['arms'][a]['eval_curve'][-1][key]['ppl']
            for a in ('orbn_v2_256k', 'orbn_v2_1k', 'modern_gpt_1k')
            if summary['arms'][a]['eval_curve'][-1][key].get('ok')
        ]
        if not finals:
            continue
        # Use median/worst-of-two finite finals so at least two arms cross the target
        target = sorted(finals)[min(1, len(finals) - 1)]
        row = dict(target_ppl=target)
        for a in ('orbn_v2_256k', 'orbn_v2_1k', 'modern_gpt_1k'):
            tm, gm = _interp_to_target(summary['arms'][a]['eval_curve'], key, target)
            row[a] = dict(
                tokens_m=None if tm is None else round(tm, 2),
                gpu_minutes=None if gm is None else round(gm, 2),
                final_ppl=summary['arms'][a]['eval_curve'][-1][key].get('ppl'),
            )
        crossover[key] = row
    summary['efficiency_crossover'] = crossover

    out_json = out_dir / 'summary.json'
    out_json.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'\n=== FINAL 3-ARM EFFICIENCY SUMMARY ===\n{json.dumps(crossover, indent=2)}', flush=True)
    print(f'\nSaved PG-19 256K efficiency experiment -> {out_json}', flush=True)


if __name__ == '__main__':
    main()
