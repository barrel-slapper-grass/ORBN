"""Matched 8K -> 16K CodeParrot-Clean benchmark for ORBN v2 vs ORBN v1 and CausalGPT SDPA.

Uses the exact same corpus (`data/codeparrot_8k16k`), seed (42), batch order, optimizer
hyperparameters (lr=3e-4, warmup=20, cosine to 10%, AdamW wd=0.1, 200 steps = 1.64M tokens),
and evaluation splits (valid 8K, valid_long 16K, identifier reuse, RepoBench v1.1) as
`run_codeparrot_8k16k_experiment.py`.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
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
ROOT = V2_ROOT.parent
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_code_long import (
    DEFAULT_LONG_BINS,
    REUSE_DISTANCE_BINS,
    build_identifier_token_mask,
    compute_long_range_reuse_distances,
    doc_local_positions_fast,
)
from orbn_v2 import ORBNv2_LM
from orbn_v2.masking import packed_sequence_groups, prediction_mask
from production_data import PackedCorpus, make_dataloader


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@contextmanager
def v2_ablation(model: ORBNv2_LM, mode: str):
    if mode == 'full':
        yield
        return
    backups = []
    with torch.no_grad():
        if mode == 'coarse_only':
            for blk in model.blocks:
                backups.append((blk.mixer.fine_residual_scale, blk.mixer.fine_residual_scale.clone()))
                blk.mixer.fine_residual_scale.zero_()
                if getattr(blk.mixer, 'ultra_residual_scale', None) is not None:
                    backups.append((blk.mixer.ultra_residual_scale, blk.mixer.ultra_residual_scale.clone()))
                    blk.mixer.ultra_residual_scale.zero_()
        elif mode == 'no_far_levels':
            for blk in model.blocks:
                backups.append((blk.mixer.level_bias, blk.mixer.level_bias.clone()))
                backups.append((blk.mixer.level_gate_proj.weight, blk.mixer.level_gate_proj.weight.clone()))
                backups.append((blk.mixer.level_gate_proj.bias, blk.mixer.level_gate_proj.bias.clone()))
                # Push gate logits for levels >= 3 to -30 so sigmoid -> 0 cleanly.
                blk.mixer.level_bias[:, 3:].fill_(-30.0)
                w = blk.mixer.level_gate_proj.weight.view(blk.mixer.n_charts, blk.mixer.max_level_buckets, -1)
                b = blk.mixer.level_gate_proj.bias.view(blk.mixer.n_charts, blk.mixer.max_level_buckets)
                w[:, 3:, :].zero_()
                b[:, 3:].zero_()
        else:
            raise ValueError(f'unknown v2 ablation: {mode}')
    try:
        yield
    finally:
        with torch.no_grad():
            for tensor, orig in backups:
                tensor.copy_(orig)


@torch.no_grad()
def _v2_per_token_nll(
    model: ORBNv2_LM,
    ids: torch.Tensor,
    mask: torch.Tensor,
    seq: torch.Tensor | None,
    queries: torch.Tensor,
    targets: torch.Tensor,
    *,
    mixed: bool = True,
    ce_chunk_size: int = 256,
) -> torch.Tensor:
    hidden = model.forward_hidden(ids, attention_mask=mask, sequence_ids=seq, mixed=mixed)
    flat_h = hidden.reshape(-1, model.d_model)
    out = []
    for start in range(0, len(queries), ce_chunk_size):
        q = queries[start:start + ce_chunk_size]
        t = targets[start:start + ce_chunk_size]
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed and ids.is_cuda):
            logits = model.lm_head(flat_h[q])
        out.append(F.cross_entropy(logits.float(), t, reduction='none'))
    return torch.cat(out)


@torch.no_grad()
def evaluate_v2_long(
    model: ORBNv2_LM,
    dataloader,
    ident_mask: np.ndarray,
    *,
    bins=DEFAULT_LONG_BINS,
    max_batches: int = 16,
    mixed: bool = True,
    ce_chunk_size: int = 256,
) -> dict:
    previous = model.training
    model.eval()
    total_nll = 0.0
    total_targets = 0
    bin_nll = [0.0] * len(bins)
    bin_counts = [0] * len(bins)
    reuse_nll = [0.0] * len(REUSE_DISTANCE_BINS)
    reuse_counts = [0] * len(REUSE_DISTANCE_BINS)
    reuse_all_nll = 0.0
    reuse_all_count = 0

    try:
        for i, batch in enumerate(dataloader):
            if max_batches is not None and i >= max_batches:
                break
            ids = batch[0].to('cuda:0')
            mask = batch[1].to('cuda:0', dtype=torch.bool)
            seq = batch[2].to('cuda:0') if len(batch) > 2 else None
            if ids.ndim == 1:
                ids, mask = ids[None], mask[None]
                if seq is not None:
                    seq = seq[None]
            adjacent = prediction_mask(ids, mask, seq)
            if not bool(adjacent.any()):
                continue
            doc_pos = doc_local_positions_fast(ids, mask, seq)
            groups = packed_sequence_groups(ids, seq)
            positions = torch.arange(ids.numel(), device=ids.device).reshape_as(ids)
            queries = positions[..., :-1][adjacent]
            targets = ids[..., 1:][adjacent]
            target_pos = doc_pos[..., 1:][adjacent]

            per_tok = _v2_per_token_nll(model, ids, mask, seq, queries, targets, mixed=mixed, ce_chunk_size=ce_chunk_size)
            total_nll += float(per_tok.sum().item())
            total_targets += len(targets)

            for b_idx, (lo, hi) in enumerate(bins):
                sel = (target_pos >= lo) & (target_pos < hi)
                cnt = int(sel.sum().item())
                if cnt:
                    bin_nll[b_idx] += float(per_tok[sel].sum().item())
                    bin_counts[b_idx] += cnt

            dist_full = compute_long_range_reuse_distances(
                ids.cpu().numpy(), mask.cpu().numpy(), groups.cpu().numpy(), ident_mask
            )
            adj_cpu = adjacent.cpu().numpy()
            target_dist = torch.from_numpy(dist_full[:, 1:][adj_cpu]).to(ids.device)
            any_reuse = target_dist >= REUSE_DISTANCE_BINS[0][0]
            rc = int(any_reuse.sum().item())
            if rc:
                reuse_all_nll += float(per_tok[any_reuse].sum().item())
                reuse_all_count += rc
                for r_idx, (lo, hi) in enumerate(REUSE_DISTANCE_BINS):
                    sel = (target_dist >= lo) & (target_dist < hi)
                    cnt = int(sel.sum().item())
                    if cnt:
                        reuse_nll[r_idx] += float(per_tok[sel].sum().item())
                        reuse_counts[r_idx] += cnt
    finally:
        model.train(previous)

    mean_nll = total_nll / total_targets
    bin_report = {
        f'{lo}-{hi}': dict(nll=s / c, perplexity=math.exp(s / c) if (s / c) < 709 else float('inf'), targets=c)
        for (lo, hi), s, c in zip(bins, bin_nll, bin_counts) if c
    }
    reuse_bins = {
        f'{lo}-{hi}': dict(nll=s / c, perplexity=math.exp(s / c) if (s / c) < 709 else float('inf'), targets=c)
        for (lo, hi), s, c in zip(REUSE_DISTANCE_BINS, reuse_nll, reuse_counts) if c
    }
    return dict(
        nll=mean_nll,
        perplexity=math.exp(mean_nll) if mean_nll < 709 else float('inf'),
        targets=total_targets,
        position_bins=bin_report,
        identifier_reuse=dict(
            nll=(reuse_all_nll / reuse_all_count) if reuse_all_count else None,
            perplexity=(math.exp(reuse_all_nll / reuse_all_count) if reuse_all_count else None),
            targets=reuse_all_count,
            distance_bins=reuse_bins,
        ),
    )


@torch.no_grad()
def evaluate_v2_repobench(
    model: ORBNv2_LM,
    repobench_json: Path,
    *,
    max_seq_len: int = 8192,
    max_examples_per_split: int = 48,
    mixed: bool = True,
    ce_chunk_size: int = 256,
) -> dict:
    data = json.loads(repobench_json.read_text(encoding='utf-8'))
    previous = model.training
    model.eval()
    results = {}
    try:
        for split_name, items in data.items():
            total_nll = 0.0
            total_toks = 0
            used = 0
            for item in items[:max_examples_per_split]:
                p_ids = item['prompt_ids']
                t_ids = item['target_ids']
                if not t_ids:
                    continue
                max_p = max_seq_len - len(t_ids)
                if max_p < 64:
                    continue
                if len(p_ids) > max_p:
                    p_ids = p_ids[-max_p:]
                full = p_ids + t_ids
                ids = torch.tensor(full, dtype=torch.long, device='cuda:0')[None]
                mask = torch.ones_like(ids, dtype=torch.bool)
                seq = torch.zeros_like(ids, dtype=torch.long)
                start_q = len(p_ids) - 1
                queries = torch.arange(start_q, len(full) - 1, device='cuda:0', dtype=torch.long)
                targets = ids[0, start_q + 1:]
                per_tok = _v2_per_token_nll(model, ids, mask, seq, queries, targets, mixed=mixed, ce_chunk_size=ce_chunk_size)
                total_nll += float(per_tok.sum().item())
                total_toks += len(targets)
                used += 1
            if total_toks:
                mn = total_nll / total_toks
                results[split_name] = dict(
                    examples=used,
                    target_tokens=total_toks,
                    nll=mn,
                    perplexity=math.exp(mn) if mn < 709 else float('inf'),
                )
    finally:
        model.train(previous)
    return results


def train_and_audit_arm(
    arm_name: str,
    train_path: Path,
    valid_path: Path,
    valid_long_path: Path,
    repobench_path: Path,
    out_dir: Path,
    ident_mask: np.ndarray,
    *,
    spectral_weight: float,
    steps: int,
    seq_len: int,
    long_seq_len: int,
    lr: float,
    warmup: int,
    seed: int,
    ce_chunk_size: int,
    eval_batches_8k: int,
    eval_batches_16k: int,
    repobench_examples: int,
) -> dict:
    print(f'\n=== Arm: {arm_name} (seq_len={seq_len}, steps={steps}, w_spec={spectral_weight}) ===', flush=True)
    _seed_all(seed)
    model = ORBNv2_LM(
        vocab_size=50257,
        n_layers=4,
        d_model=384,
        n_charts=8,
        d_ff=1024,
        fine_start_level=3,
        checkpoint_blocks=True,
    ).to('cuda:0')

    corpus = PackedCorpus(train_path, seq_len=seq_len)
    loader = make_dataloader(corpus, batch_size=1, shuffle=True, seed=seed)

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        exempt = p.ndim < 2 or any(k in name for k in ('norm', 'embedding', 'bias', 'raw_prior', 'fine_residual_scale', 'level_bias'))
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
    model.train()
    step = 0
    epoch = 0
    history = []
    while step < steps:
        loader.sampler.set_epoch(epoch)
        for batch in loader:
            if step >= steps:
                break
            ids = batch[0].to('cuda:0', non_blocking=True)
            mask = batch[1].to('cuda:0', dtype=torch.bool, non_blocking=True)
            seq = batch[2].to('cuda:0', non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss, stats = model.chunked_nll(
                ids, mask, seq, mixed=True, ce_chunk_size=ce_chunk_size, spectral_weight=spectral_weight
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            if step == 1 or step % 25 == 0 or step == steps:
                nll = float(stats['nll'].item())
                sp = float(stats['spectral_price'].item())
                sl = float(stats['spectral_loss'].item())
                sv = float(stats.get('spectral_violation', torch.tensor(0.0)).item())
                history.append(dict(
                    step=step, nll=nll, ppl=math.exp(nll) if nll < 709 else float('inf'),
                    spectral_price=sp, spectral_loss=sl, spectral_violation=sv,
                ))
                print(f'  [{arm_name}] step {step:3d}/{steps} nll={nll:.4f} ppl={math.exp(nll):.2f} price={sp:.2f} sloss={sl:.3f} viol={sv:+.2f}', flush=True)
        epoch += 1

    elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated() / 1e9
    corpus.close()

    ckpt_dir = out_dir / arm_name / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(dict(step=step, model=model.state_dict(), history=history), ckpt_dir / f'step_{step}.pt')

    # Full audit: valid 8K, ablations, valid_long 16K, RepoBench v1.1
    val8_corpus = PackedCorpus(valid_path, seq_len=seq_len)
    val8_loader = make_dataloader(val8_corpus, batch_size=1, shuffle=False)
    res_8k = evaluate_v2_long(model, val8_loader, ident_mask, max_batches=eval_batches_8k, ce_chunk_size=ce_chunk_size)
    ablations = {}
    for mode in ('coarse_only', 'no_far_levels'):
        with v2_ablation(model, mode):
            r = evaluate_v2_long(model, val8_loader, ident_mask, max_batches=min(eval_batches_8k, 6), ce_chunk_size=ce_chunk_size)
        ablations[mode] = dict(nll=r['nll'], perplexity=r['perplexity'], delta_nll=r['nll'] - res_8k['nll'])
    val8_corpus.close()

    val16_corpus = PackedCorpus(valid_long_path, seq_len=long_seq_len)
    val16_loader = make_dataloader(val16_corpus, batch_size=1, shuffle=False)
    res_16k = evaluate_v2_long(model, val16_loader, ident_mask, max_batches=eval_batches_16k, ce_chunk_size=ce_chunk_size)
    val16_corpus.close()

    repobench = evaluate_v2_repobench(
        model, repobench_path, max_seq_len=seq_len, max_examples_per_split=repobench_examples, ce_chunk_size=ce_chunk_size
    ) if repobench_path.exists() else None

    n_params = sum(p.numel() for p in model.parameters())
    n_non_emb = n_params - model.embedding.weight.numel()
    print(
        f'  [{arm_name}] val8K PPL={res_8k["perplexity"]:.2f} | val16K PPL={res_16k["perplexity"]:.2f} | '
        f'8K-16K bin={res_16k["position_bins"].get("8192-16384", {}).get("perplexity", float("nan")):.2f} | '
        f'time={elapsed:.1f}s | peak={peak_vram:.2f} GB',
        flush=True,
    )
    del model
    torch.cuda.empty_cache()

    return dict(
        train=dict(
            elapsed_seconds=elapsed,
            peak_vram_gb=peak_vram,
            total_params=n_params,
            non_emb_params=n_non_emb,
            final_train_nll=history[-1]['nll'],
            final_spectral_price=history[-1]['spectral_price'],
            history=history,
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
    parser.add_argument('--output-dir', default=str(ROOT / 'V2/output/codeparrot_8k16k'))
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--seq-len', type=int, default=8192)
    parser.add_argument('--long-seq-len', type=int, default=16384)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--ce-chunk-size', type=int, default=256)
    parser.add_argument('--eval-batches-8k', type=int, default=16)
    parser.add_argument('--eval-batches-16k', type=int, default=10)
    parser.add_argument('--repobench-examples', type=int, default=48)
    parser.add_argument('--arms', default='orbn_v2_pure:0.0,orbn_v2_spectral_005:0.05')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ident_mask = build_identifier_token_mask()

    summary_path = out_dir / 'summary.json'
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        summary['config'] = vars(args)
    else:
        summary = dict(config=vars(args), arms={})

    for spec in [s.strip() for s in args.arms.split(',') if s.strip()]:
        arm_name, w_str = spec.split(':')
        w_spec = float(w_str)
        summary['arms'][arm_name] = train_and_audit_arm(
            arm_name,
            data_dir / 'train.npy',
            data_dir / 'valid.npy',
            data_dir / 'valid_long.npy',
            data_dir / 'repobench_python_v1_1.json',
            out_dir,
            ident_mask,
            spectral_weight=w_spec,
            steps=args.steps,
            seq_len=args.seq_len,
            long_seq_len=args.long_seq_len,
            lr=args.lr,
            warmup=args.warmup,
            seed=args.seed,
            ce_chunk_size=args.ce_chunk_size,
            eval_batches_8k=args.eval_batches_8k,
            eval_batches_16k=args.eval_batches_16k,
            repobench_examples=args.repobench_examples,
        )
        summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')

    print(f'\nSaved ORBN v2 CodeParrot summary -> {summary_path}', flush=True)


if __name__ == '__main__':
    main()
