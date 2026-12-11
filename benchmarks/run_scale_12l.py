"""1,000-step (8.19M tokens) GPT-2 Small scale (12L, d=768, d_ff=2048) 8K -> 16K CodeParrot comparison:
ORBN v2 (12L, d=768, H=12, d_chart=64, branchless fused B-spline, 73.35M non-emb / 111.95M total)
vs ModernGPT (12L, d=768, h=12, d_head=64, SwiGLU+RMSNorm+RoPE 500k FlashAttn-2, 84.95M non-emb / 123.55M total).

Exact same corpus, seed, batch order, LR schedule, and evaluation protocol as `run_codeparrot_1000step.py`
so both 4L -> 12L capacity scaling and ORBN v2 vs ModernGPT comparisons are strictly controlled.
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
from orbn_v2 import ModernGPT_LM, ORBNv2Config, ORBNv2_LM
from run_codeparrot_1000step import _seed_all, run_arm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default=str(ROOT / 'data/codeparrot_8k16k'))
    parser.add_argument('--output-dir', default=str(ROOT / 'V2/output/scale_12l_1000step'))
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
    parser.add_argument('--checkpoint-blocks', action='store_true')
    parser.add_argument('--arms', nargs='+', default=['orbn_v2_12l_bspline', 'modern_gpt_12l'])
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

    for arm_name in args.arms:
        _seed_all(args.seed)
        if arm_name == 'orbn_v2_12l_bspline':
            cfg = ORBNv2Config(
                vocab_size=50257,
                n_layers=12,
                d_model=768,
                n_charts=12,
                d_ff=2048,
                fine_start_level=3,
                spatial_basis='bspline',
                ultra_start_level=None,
                checkpoint_blocks=args.checkpoint_blocks,
            )
            model = ORBNv2_LM.from_config(cfg).to('cuda:0')
            is_orbn = True
        elif arm_name == 'modern_gpt_12l':
            model = ModernGPT_LM(
                vocab_size=50257,
                n_layers=12,
                d_model=768,
                n_heads=12,
                d_ff=2048,
                rope_theta=500_000.0,
                checkpoint_blocks=args.checkpoint_blocks,
            ).to('cuda:0')
            is_orbn = False
        else:
            raise ValueError(f'Unknown arm: {arm_name}')

        summary['arms'][arm_name] = run_arm(
            arm_name,
            model,
            is_orbn_v2=is_orbn,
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

    # Print side-by-side 4L vs 12L scaling summary
    rows: dict[str, dict] = {}
    p4_base = ROOT / 'V2/output/codeparrot_1000step/summary.json'
    p4_dial = ROOT / 'V2/output/dial_ablation_1000step/summary.json'
    if p4_base.exists():
        d4 = json.loads(p4_base.read_text(encoding='utf-8')).get('arms', {})
        if 'modern_gpt_swiglu' in d4:
            rows['4L modern_gpt'] = d4['modern_gpt_swiglu']
    if p4_dial.exists():
        dd = json.loads(p4_dial.read_text(encoding='utf-8')).get('arms', {})
        if 'dial2_bspline' in dd:
            rows['4L orbn_v2_bspline'] = dd['dial2_bspline']
    for k, v in summary['arms'].items():
        rows[k] = v

    print('\n' + '=' * 120)
    print(
        f'{"Arm":22s} | {"NonEmb":>8s} | {"val8K":>6s} | {"val16K":>6s} | {"8K-16K":>6s} | '
        f'{"id8K":>6s} | {"id16K":>6s} | {"RB-in":>6s} | {"RB-cf1":>6s} | {"RB-cfr":>6s} | {"Time":>6s} | {"VRAM":>6s}'
    )
    print('-' * 120)
    for name, d in rows.items():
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
            f'{name:22s} | {tr["non_emb_params"]/1e6:7.2f}M | {v8:6.2f} | {v16:6.2f} | {b16:6.2f} | '
            f'{i8:6.0f} | {i16:6.0f} | {r_in:6.2f} | {r_cf1:6.2f} | {r_cfr:6.2f} | '
            f'{tr["train_seconds"]:5.0f}s | {tr["peak_vram_gb"]:5.2f}G'
        )
    print('=' * 120, flush=True)


if __name__ == '__main__':
    main()
