"""1,000-step (8.2M tokens) strictly matched 8K -> 16K CodeParrot comparison:
ORBN v2 (6.19M non-emb, pure 4D Bernstein octree) vs ModernGPT (7.08M non-emb, SwiGLU+RMSNorm+RoPE FlashAttn-2).

Logs mid-training validation curves on both 8K (in-dist) and 16K (OOD extrapolation)
every 200 steps, plus full final audit (position bins, long-range identifier reuse,
RepoBench v1.1, and ORBN v2 mechanism ablations).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch

V2_ROOT = Path(__file__).resolve().parent.parent
ROOT = V2_ROOT.parent
BENCH_DIR = Path(__file__).resolve().parent
for p in (V2_ROOT, BENCH_DIR, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_code_long import build_identifier_token_mask
from orbn_v2 import ModernGPT_LM, ORBNv2_LM
from production_data import PackedCorpus, make_dataloader
from run_codeparrot_spectral import evaluate_v2_long, evaluate_v2_repobench, v2_ablation


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_arm(
    arm_name: str,
    model: torch.nn.Module,
    *,
    is_orbn_v2: bool,
    train_path: Path,
    valid_path: Path,
    valid_long_path: Path,
    repobench_path: Path,
    out_dir: Path,
    ident_mask: np.ndarray,
    steps: int,
    eval_every: int,
    seq_len: int,
    long_seq_len: int,
    lr: float,
    warmup: int,
    seed: int,
    ce_chunk_size: int,
    eval_batches_8k: int,
    eval_batches_16k: int,
    mid_eval_batches_8k: int,
    mid_eval_batches_16k: int,
    repobench_examples: int,
) -> dict:
    n_params = sum(p.numel() for p in model.parameters())
    n_non_emb = n_params - model.embedding.weight.numel()
    print(
        f'\n=== Arm: {arm_name} (params={n_params:,}, non_emb={n_non_emb:,}, steps={steps}, seq_len={seq_len}) ===',
        flush=True,
    )

    train_corpus = PackedCorpus(train_path, seq_len=seq_len)
    train_loader = make_dataloader(train_corpus, batch_size=1, shuffle=True, seed=seed)
    val8_corpus = PackedCorpus(valid_path, seq_len=seq_len)
    val8_loader = make_dataloader(val8_corpus, batch_size=1, shuffle=False)
    val16_corpus = PackedCorpus(valid_long_path, seq_len=long_seq_len)
    val16_loader = make_dataloader(val16_corpus, batch_size=1, shuffle=False)

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        exempt = p.ndim < 2 or any(
            k in name for k in ('norm', 'embedding', 'bias', 'raw_prior', 'fine_residual_scale', 'ultra_residual_scale', 'level_bias')
        )
        (no_decay if exempt else decay).append(p)
    optimizer = torch.optim.AdamW(
        [{'params': decay, 'weight_decay': 0.1}, {'params': no_decay, 'weight_decay': 0.0}],
        lr=lr,
    )

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        progress = min(1.0, max(0.0, (step - warmup) / max(1, steps - warmup)))
        return 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    train_time_only = 0.0
    model.train()
    step = 0
    epoch = 0
    train_history = []
    eval_curve = []
    window_nll = 0.0
    window_count = 0

    while step < steps:
        train_loader.sampler.set_epoch(epoch)
        for batch in train_loader:
            if step >= steps:
                break
            ts = time.perf_counter()
            ids = batch[0].to('cuda:0', non_blocking=True)
            mask = batch[1].to('cuda:0', dtype=torch.bool, non_blocking=True)
            seq = batch[2].to('cuda:0', non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss, stats = model.chunked_nll(ids, mask, seq, mixed=True, ce_chunk_size=ce_chunk_size)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            torch.cuda.synchronize()
            train_time_only += time.perf_counter() - ts

            step += 1
            nll = float(stats['nll'].item())
            window_nll += nll
            window_count += 1

            if step == 1 or step % 50 == 0 or step == steps:
                avg_nll = window_nll / max(window_count, 1)
                cur_lr = optimizer.param_groups[0]['lr']
                train_history.append(dict(
                    step=step,
                    tokens_seen=step * seq_len,
                    nll=nll,
                    avg_nll=avg_nll,
                    avg_ppl=math.exp(avg_nll) if avg_nll < 709 else float('inf'),
                    lr=cur_lr,
                    train_seconds=train_time_only,
                ))
                print(
                    f'  [{arm_name}] step {step:4d}/{steps} ({step*seq_len/1e6:.2f}M tok) '
                    f'avg_nll={avg_nll:.4f} avg_ppl={math.exp(avg_nll):.2f} lr={cur_lr:.2e} t={train_time_only:.1f}s',
                    flush=True,
                )
                window_nll = 0.0
                window_count = 0

            if eval_every > 0 and (step % eval_every == 0) and step < steps:
                # Mid-training eval (preserve RNG state cleanly!).
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state_all()
                r8 = evaluate_v2_long(model, val8_loader, ident_mask, max_batches=mid_eval_batches_8k, ce_chunk_size=ce_chunk_size)
                r16 = evaluate_v2_long(model, val16_loader, ident_mask, max_batches=mid_eval_batches_16k, ce_chunk_size=ce_chunk_size)
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state_all(cuda_rng)
                bin_16 = r16['position_bins'].get('8192-16384', {}).get('perplexity', float('nan'))
                point = dict(
                    step=step,
                    tokens_seen=step * seq_len,
                    val8k_ppl=r8['perplexity'],
                    val16k_ppl=r16['perplexity'],
                    bin_8k_16k_ppl=bin_16,
                    ident_reuse_8k_ppl=r8['identifier_reuse']['perplexity'],
                    ident_reuse_16k_ppl=r16['identifier_reuse']['perplexity'],
                )
                eval_curve.append(point)
                print(
                    f'  >>> [{arm_name}] EVAL @ step {step}: val8K={r8["perplexity"]:.2f} | '
                    f'val16K={r16["perplexity"]:.2f} | 8K-16K={bin_16:.2f} | '
                    f'ident8K={r8["identifier_reuse"]["perplexity"]:.0f} | ident16K={r16["identifier_reuse"]["perplexity"]:.0f}',
                    flush=True,
                )
        epoch += 1

    total_elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated() / 1e9

    ckpt_dir = out_dir / arm_name / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(dict(step=step, model=model.state_dict(), train_history=train_history, eval_curve=eval_curve), ckpt_dir / f'step_{step}.pt')

    # Full final audit on exact standard slices.
    res_8k = evaluate_v2_long(model, val8_loader, ident_mask, max_batches=eval_batches_8k, ce_chunk_size=ce_chunk_size)
    ablations = {}
    if is_orbn_v2:
        ab_batches = min(eval_batches_8k, 6)
        base_ab = res_8k if ab_batches == eval_batches_8k else evaluate_v2_long(
            model, val8_loader, ident_mask, max_batches=ab_batches, ce_chunk_size=ce_chunk_size
        )
        for mode in ('coarse_only', 'no_far_levels'):
            with v2_ablation(model, mode):
                r = evaluate_v2_long(model, val8_loader, ident_mask, max_batches=ab_batches, ce_chunk_size=ce_chunk_size)
            ablations[mode] = dict(nll=r['nll'], perplexity=r['perplexity'], delta_nll=r['nll'] - base_ab['nll'])
    res_16k = evaluate_v2_long(model, val16_loader, ident_mask, max_batches=eval_batches_16k, ce_chunk_size=ce_chunk_size)
    repobench = evaluate_v2_repobench(
        model, repobench_path, max_seq_len=seq_len, max_examples_per_split=repobench_examples, ce_chunk_size=ce_chunk_size
    ) if repobench_path.exists() else None

    bin_16 = res_16k['position_bins'].get('8192-16384', {}).get('perplexity', float('nan'))
    eval_curve.append(dict(
        step=step,
        tokens_seen=step * seq_len,
        val8k_ppl=res_8k['perplexity'],
        val16k_ppl=res_16k['perplexity'],
        bin_8k_16k_ppl=bin_16,
        ident_reuse_8k_ppl=res_8k['identifier_reuse']['perplexity'],
        ident_reuse_16k_ppl=res_16k['identifier_reuse']['perplexity'],
    ))

    train_corpus.close()
    val8_corpus.close()
    val16_corpus.close()

    print(
        f'  === FINAL [{arm_name}] @ step {step}: val8K={res_8k["perplexity"]:.2f} | '
        f'val16K={res_16k["perplexity"]:.2f} | 8K-16K={bin_16:.2f} | '
        f'ident8K={res_8k["identifier_reuse"]["perplexity"]:.0f} | ident16K={res_16k["identifier_reuse"]["perplexity"]:.0f} | '
        f'train_time={train_time_only:.1f}s | peak={peak_vram:.2f} GB ===',
        flush=True,
    )
    return dict(
        train=dict(
            train_seconds=train_time_only,
            total_elapsed_seconds=total_elapsed,
            tokens_per_sec=(steps * seq_len) / max(train_time_only, 1e-6),
            peak_vram_gb=peak_vram,
            total_params=n_params,
            non_emb_params=n_non_emb,
            history=train_history,
            eval_curve=eval_curve,
        ),
        audit=dict(
            valid_8k=res_8k,
            valid_16k=res_16k,
            repobench=repobench,
            ablations=ablations,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default=str(ROOT / 'data/codeparrot_8k16k'))
    parser.add_argument('--output-dir', default=str(ROOT / 'V2/output/codeparrot_1000step'))
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--eval-every', type=int, default=200)
    parser.add_argument('--seq-len', type=int, default=8192)
    parser.add_argument('--long-seq-len', type=int, default=16384)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--ce-chunk-size', type=int, default=256)
    parser.add_argument('--eval-batches-8k', type=int, default=16)
    parser.add_argument('--eval-batches-16k', type=int, default=10)
    parser.add_argument('--mid-eval-batches-8k', type=int, default=8)
    parser.add_argument('--mid-eval-batches-16k', type=int, default=6)
    parser.add_argument('--repobench-examples', type=int, default=48)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ident_mask = build_identifier_token_mask()

    summary = dict(config=vars(args), arms={})
    summary_path = out_dir / 'summary.json'

    # 1. ORBN v2 pure (4L, d=384, n_charts=8, SwiGLU 1024, RMSNorm, 6.19M non-emb)
    _seed_all(args.seed)
    orbn_v2 = ORBNv2_LM(
        vocab_size=50257, n_layers=4, d_model=384, n_charts=8, d_ff=1024,
        fine_start_level=3, checkpoint_blocks=True,
    ).to('cuda:0')
    summary['arms']['orbn_v2_pure'] = run_arm(
        'orbn_v2_pure', orbn_v2, is_orbn_v2=True,
        train_path=data_dir / 'train.npy',
        valid_path=data_dir / 'valid.npy',
        valid_long_path=data_dir / 'valid_long.npy',
        repobench_path=data_dir / 'repobench_python_v1_1.json',
        out_dir=out_dir, ident_mask=ident_mask,
        steps=args.steps, eval_every=args.eval_every,
        seq_len=args.seq_len, long_seq_len=args.long_seq_len,
        lr=args.lr, warmup=args.warmup, seed=args.seed,
        ce_chunk_size=args.ce_chunk_size,
        eval_batches_8k=args.eval_batches_8k, eval_batches_16k=args.eval_batches_16k,
        mid_eval_batches_8k=args.mid_eval_batches_8k, mid_eval_batches_16k=args.mid_eval_batches_16k,
        repobench_examples=args.repobench_examples,
    )
    del orbn_v2
    torch.cuda.empty_cache()
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')

    # 2. ModernGPT SwiGLU+RMSNorm+RoPE FlashAttn-2 (4L, d=384, h=6, SwiGLU 1024, RMSNorm, 7.08M non-emb)
    _seed_all(args.seed)
    modern_gpt = ModernGPT_LM(
        vocab_size=50257, n_layers=4, d_model=384, n_heads=6, d_ff=1024,
        rope_theta=500_000.0, checkpoint_blocks=True,
    ).to('cuda:0')
    summary['arms']['modern_gpt_swiglu'] = run_arm(
        'modern_gpt_swiglu', modern_gpt, is_orbn_v2=False,
        train_path=data_dir / 'train.npy',
        valid_path=data_dir / 'valid.npy',
        valid_long_path=data_dir / 'valid_long.npy',
        repobench_path=data_dir / 'repobench_python_v1_1.json',
        out_dir=out_dir, ident_mask=ident_mask,
        steps=args.steps, eval_every=args.eval_every,
        seq_len=args.seq_len, long_seq_len=args.long_seq_len,
        lr=args.lr, warmup=args.warmup, seed=args.seed,
        ce_chunk_size=args.ce_chunk_size,
        eval_batches_8k=args.eval_batches_8k, eval_batches_16k=args.eval_batches_16k,
        mid_eval_batches_8k=args.mid_eval_batches_8k, mid_eval_batches_16k=args.mid_eval_batches_16k,
        repobench_examples=args.repobench_examples,
    )
    del modern_gpt
    torch.cuda.empty_cache()
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'\nSaved 1000-step comparison summary -> {summary_path}', flush=True)


if __name__ == '__main__':
    main()
