"""1,000-step (8.19M tokens) controlled 8K -> 16K CodeParrot ablation of ORBN v2 geometric scaling dials.

Compares three ORBN-v2-specific geometric dials against the saved 1,000-step ORBN v2 baseline
(n_charts=8, d_chart=48, Bernstein degree 1->3, 2-tier 8->64) and ModernGPT (RoPE FlashAttn-2):

  1. dial1_charts16  : n_charts=16, d_chart=24 at fixed d_model=384 (2x independent 3D charts)
  2. dial2_bspline   : spatial_basis='bspline' (C^1 compact h-refined octree quadratic B-spline, <=27/64 active)
  3. dial3_3tier_125 : ultra_start_level=6 (3-tier spatial density matching 8 -> 64 -> 125 at coarse levels >= 6)

Exact same corpus, seed, batch order, LR schedule, and evaluation protocol as `run_codeparrot_1000step.py`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import torch

V2_ROOT = Path(__file__).resolve().parent.parent
ROOT = V2_ROOT.parent
BENCH_DIR = Path(__file__).resolve().parent
for p in (V2_ROOT, BENCH_DIR, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_code_long import build_identifier_token_mask
from orbn_v2 import ORBNv2Config, ORBNv2_LM
from run_codeparrot_1000step import _seed_all, run_arm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default=str(ROOT / 'data/codeparrot_8k16k'))
    parser.add_argument('--output-dir', default=str(ROOT / 'V2/output/dial_ablation_1000step'))
    parser.add_argument('--baseline-summary', default=str(ROOT / 'V2/output/codeparrot_1000step/summary.json'))
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--eval-every', type=int, default=200)
    parser.add_argument('--seq-len', type=int, default=8192)
    parser.add_argument('--long-seq-len', type=int, default=16384)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--ce-chunk-size', type=int, default=1024)
    parser.add_argument('--eval-batches-8k', type=int, default=16)
    parser.add_argument('--eval-batches-16k', type=int, default=10)
    parser.add_argument('--mid-eval-batches-8k', type=int, default=8)
    parser.add_argument('--mid-eval-batches-16k', type=int, default=6)
    parser.add_argument('--repobench-examples', type=int, default=48)
    parser.add_argument('--arms', nargs='+', default=['dial1_charts16', 'dial2_bspline', 'dial3_3tier_125'])
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / 'summary.json'

    ident_mask = build_identifier_token_mask()

    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        summary['config'] = vars(args)
    else:
        summary = dict(config=vars(args), arms={})

    arm_configs: dict[str, ORBNv2Config] = {
        'dial1_charts16': ORBNv2Config(
            vocab_size=50257, n_layers=4, d_model=384, n_charts=16, d_ff=1024,
            fine_start_level=3, spatial_basis='bernstein', ultra_start_level=None,
            checkpoint_blocks=False,
        ),
        'dial2_bspline': ORBNv2Config(
            vocab_size=50257, n_layers=4, d_model=384, n_charts=8, d_ff=1024,
            fine_start_level=3, spatial_basis='bspline', ultra_start_level=None,
            checkpoint_blocks=False,
        ),
        'dial3_3tier_125': ORBNv2Config(
            vocab_size=50257, n_layers=4, d_model=384, n_charts=8, d_ff=1024,
            fine_start_level=3, spatial_basis='bernstein', ultra_start_level=6,
            checkpoint_blocks=False,
        ),
        'dial4_L0_3tier_bspline': ORBNv2Config(
            vocab_size=50257, n_layers=4, d_model=384, n_charts=8, d_ff=1024,
            fine_start_level=3, spatial_basis='bspline', ultra_start_level=(6, None, None, None),
            checkpoint_blocks=False,
        ),
    }

    for arm_name in args.arms:
        if arm_name not in arm_configs:
            raise ValueError(f'Unknown arm: {arm_name}. Valid: {list(arm_configs)}')
        cfg = arm_configs[arm_name]
        _seed_all(args.seed)
        model = ORBNv2_LM.from_config(cfg).to('cuda:0')
        summary['arms'][arm_name] = run_arm(
            arm_name,
            model,
            is_orbn_v2=True,
            train_path=data_dir / 'train.npy',
            valid_path=data_dir / 'valid.npy',
            valid_long_path=data_dir / 'valid_long.npy',
            repobench_path=data_dir / 'repobench_python_v1_1.json',
            out_dir=out_dir,
            ident_mask=ident_mask,
            steps=args.steps,
            eval_every=args.eval_every,
            seq_len=args.seq_len,
            long_seq_len=args.long_seq_len,
            lr=args.lr,
            warmup=args.warmup,
            seed=args.seed,
            ce_chunk_size=args.ce_chunk_size,
            eval_batches_8k=args.eval_batches_8k,
            eval_batches_16k=args.eval_batches_16k,
            mid_eval_batches_8k=args.mid_eval_batches_8k,
            mid_eval_batches_16k=args.mid_eval_batches_16k,
            repobench_examples=args.repobench_examples,
        )
        del model
        torch.cuda.empty_cache()
        summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(f'Updated {summary_path} with {arm_name}', flush=True)

    # Print side-by-side comparison table including saved 1,000-step baselines if available.
    baseline_path = Path(args.baseline_summary)
    all_arms = {}
    if baseline_path.exists():
        base_data = json.loads(baseline_path.read_text(encoding='utf-8'))
        for k in ('orbn_v2_pure', 'modern_gpt_swiglu'):
            if k in base_data.get('arms', {}):
                all_arms[k] = base_data['arms'][k]
    for k, v in summary['arms'].items():
        all_arms[k] = v

    print('\n' + '=' * 116)
    print(
        f'{"Arm":20s} | {"NonEmb":>8s} | {"val8K":>6s} | {"val16K":>6s} | {"8K-16K":>6s} | '
        f'{"id8K":>6s} | {"id16K":>6s} | {"RB-in":>6s} | {"RB-cf1":>6s} | {"RB-cfr":>6s} | {"Time":>6s} | {"VRAM":>5s}'
    )
    print('-' * 116)
    for name, d in all_arms.items():
        tr = d['train']
        au = d['audit']
        v8 = au['valid_8k']['perplexity']
        v16 = au['valid_16k']['perplexity']
        b16 = au['valid_16k']['position_bins'].get('8192-16384', {}).get('perplexity', float('nan'))
        i8 = au['valid_8k']['identifier_reuse']['perplexity']
        i16 = au['valid_16k']['identifier_reuse']['perplexity']
        rb = au.get('repobench') or {}
        r_in = rb.get('in_file', {}).get('perplexity', float('nan'))
        r_cf1 = rb.get('cross_file_first', {}).get('perplexity', float('nan'))
        r_cfr = rb.get('cross_file_random', {}).get('perplexity', float('nan'))
        print(
            f'{name:20s} | {tr["non_emb_params"]/1e6:7.2f}M | {v8:6.2f} | {v16:6.2f} | {b16:6.2f} | '
            f'{i8:6.0f} | {i16:6.0f} | {r_in:6.2f} | {r_cf1:6.2f} | {r_cfr:6.2f} | '
            f'{tr["train_seconds"]:5.0f}s | {tr["peak_vram_gb"]:4.2f}G'
        )
    print('=' * 116, flush=True)


if __name__ == '__main__':
    main()
