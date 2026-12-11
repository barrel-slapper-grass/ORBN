"""12L (d=768, H=12, d_ff=2048) Speed Benchmarks:
  1. 8K -> 128K forward+backward training crossover vs 12L ModernGPT (FlashAttn-2, ckpt=True).
  2. 8K -> 512K CUDA-Graphed O(log N) streaming decode vs 12L ModernGPT KV-cache.

Saves results to V2/output/scale_12l_speed.json.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
import torch

V2_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(__file__).resolve().parent
for p in (V2_ROOT, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmark_decode import bench_gpt_decode, bench_orbn_graph_decode
from orbn_v2 import ModernGPT_LM, ORBNv2CUDAGraphDecoder, ORBNv2Config, ORBNv2_LM


def bench_train_step(
    model_fn,
    seq_len: int,
    *,
    ce_chunk_size: int = 1024,
    warmup: int = 1,
    iters: int = 3,
) -> dict:
    device = torch.device('cuda:0')
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = None
    try:
        model = model_fn().to(device).train()
        ids = torch.randint(0, 50257, (1, seq_len), device=device)
        mask = torch.ones_like(ids, dtype=torch.bool)
        seq = torch.zeros_like(ids, dtype=torch.long)

        for _ in range(warmup):
            model.zero_grad(set_to_none=True)
            loss, _ = model.chunked_nll(ids, mask, seq, mixed=True, ce_chunk_size=ce_chunk_size)
            loss.backward()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        for _ in range(iters):
            model.zero_grad(set_to_none=True)
            loss, _ = model.chunked_nll(ids, mask, seq, mixed=True, ce_chunk_size=ce_chunk_size)
            loss.backward()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        vram_gb = torch.cuda.max_memory_allocated() / 1e9
        return dict(
            ok=True,
            ms=ms,
            tok_per_sec=(seq_len * 1000.0) / ms,
            peak_vram_gb=vram_gb,
        )
    except torch.OutOfMemoryError as e:
        return dict(ok=False, error=f'OOM: {e}')
    finally:
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    device = torch.device('cuda:0')
    # Prevent Windows WDDM silent paging to system RAM so true OOMs throw cleanly.
    torch.cuda.set_per_process_memory_fraction(0.92, device=0)
    out_path = V2_ROOT / 'output' / 'scale_12l_speed.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. 8K -> 128K Training Crossover (both models ckpt=True for apples-to-apples scaling)
    train_lengths = (8192, 16384, 32768, 65536, 98304, 131072)
    train_results: dict[str, dict] = {}
    print('=== 12L (d=768, H=12, d_ff=2048, bspline) Training Crossover (ckpt=True, BF16) ===', flush=True)
    print(
        f'{"SeqLen":>8s} | {"ORBN v2 12L (ms / tok/s / VRAM)":>34s} | '
        f'{"ModernGPT 12L (ms / tok/s / VRAM)":>34s} | {"Ratio (v2/GPT)":>14s}',
        flush=True,
    )
    print('-' * 100, flush=True)

    for seq_len in train_lengths:
        iters = 3 if seq_len <= 32768 else 2
        r_v2 = bench_train_step(
            lambda: ORBNv2_LM.from_config(ORBNv2Config(
                vocab_size=50257, n_layers=12, d_model=768, n_charts=12, d_ff=2048,
                fine_start_level=3, spatial_basis='bspline', checkpoint_blocks=True,
            )),
            seq_len,
            iters=iters,
        )
        r_gpt = bench_train_step(
            lambda: ModernGPT_LM(
                vocab_size=50257, n_layers=12, d_model=768, n_heads=12, d_ff=2048,
                rope_theta=500_000.0, checkpoint_blocks=True,
            ),
            seq_len,
            iters=iters,
        )
        train_results[str(seq_len)] = dict(orbn_v2_12l=r_v2, modern_gpt_12l=r_gpt)
        s_v2 = f'{r_v2["ms"]:7.1f} ms / {r_v2["tok_per_sec"]:6.0f} / {r_v2["peak_vram_gb"]:5.2f}G' if r_v2['ok'] else 'OOM'
        s_gpt = f'{r_gpt["ms"]:7.1f} ms / {r_gpt["tok_per_sec"]:6.0f} / {r_gpt["peak_vram_gb"]:5.2f}G' if r_gpt['ok'] else 'OOM'
        ratio = f'{r_v2["ms"] / r_gpt["ms"]:.2f}x' if (r_v2['ok'] and r_gpt['ok']) else 'N/A'
        print(f'{seq_len:8d} | {s_v2:>34s} | {s_gpt:>34s} | {ratio:>14s}', flush=True)

    # 2. 8K -> 512K CUDA-Graphed Streaming Decode vs 12L ModernGPT KV-cache
    decode_lengths = (8192, 32768, 65536, 131072, 262144, 524288)
    decode_results: dict[str, dict] = {}
    print('\n=== 12L (d=768, H=12, d_ff=2048, bspline) CUDA-Graphed Decode vs 12L ModernGPT KV ===', flush=True)
    print(
        f'{"Context":>8s} | {"ORBN 12L Graph fp32":>24s} | {"ORBN 12L Graph bf16":>24s} | '
        f'{"ModernGPT 12L KV (bf16)":>28s} | {"Speedup":>8s} | {"CacheX":>7s}',
        flush=True,
    )
    print('-' * 112, flush=True)

    orbn = ORBNv2_LM.from_config(ORBNv2Config(
        vocab_size=50257, n_layers=12, d_model=768, n_charts=12, d_ff=2048,
        fine_start_level=3, spatial_basis='bspline', checkpoint_blocks=False,
    )).to(device).eval()
    dec_fp32 = ORBNv2CUDAGraphDecoder(orbn, max_cache_levels=20, mixed=True, cache_dtype=torch.float32)
    dec_bf16 = ORBNv2CUDAGraphDecoder(orbn, max_cache_levels=20, mixed=True, cache_dtype=torch.bfloat16)

    v2_fp32_map = {}
    v2_bf16_map = {}
    for ctx in decode_lengths:
        v2_fp32_map[ctx] = bench_orbn_graph_decode(dec_fp32, ctx, steps=100, warmup=12)
        v2_bf16_map[ctx] = bench_orbn_graph_decode(dec_bf16, ctx, steps=100, warmup=12)

    del dec_fp32, dec_bf16, orbn
    torch.cuda.empty_cache()

    gpt = ModernGPT_LM(
        vocab_size=50257, n_layers=12, d_model=768, n_heads=12, d_ff=2048,
        rope_theta=500_000.0, checkpoint_blocks=False,
    ).to(device).eval()

    for ctx in decode_lengths:
        rf = v2_fp32_map[ctx]
        rb = v2_bf16_map[ctx]
        try:
            steps_g = 32 if ctx <= 131072 else 16
            rg = bench_gpt_decode(gpt, ctx, steps=steps_g, warmup=4)
            rg['ok'] = True
        except torch.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            # Compute theoretical active KV cache MB even on OOM
            theo_mb = (12 * 2 * 12 * 64 * 2 * ctx) / 1e6
            rg = dict(ok=False, error=f'OOM: {e}', cache_mb=theo_mb)

        decode_results[str(ctx)] = dict(
            orbn_v2_12l_graph_fp32=rf,
            orbn_v2_12l_graph_bf16=rb,
            modern_gpt_12l_kv=rg,
        )
        sf = f'{rf["ms_per_tok"]:5.2f}ms ({rf["tok_per_sec"]:5.0f}/s, {rf["cache_mb"]:5.1f}M)'
        sb = f'{rb["ms_per_tok"]:5.2f}ms ({rb["tok_per_sec"]:5.0f}/s, {rb["cache_mb"]:5.1f}M)'
        if rg['ok']:
            sg = f'{rg["ms_per_tok"]:6.2f}ms ({rg["tok_per_sec"]:5.0f}/s, {rg["cache_mb"]:6.0f}M)'
            sp = f'{rg["ms_per_tok"] / rb["ms_per_tok"]:6.1f}x'
        else:
            sg = f'OOM (KV alone = {rg["cache_mb"]/1e3:5.2f} GB)'
            sp = 'OOM'
        cx = f'{rg["cache_mb"] / rb["cache_mb"]:6.1f}x'
        print(f'{ctx:8d} | {sf:>24s} | {sb:>24s} | {sg:>28s} | {sp:>8s} | {cx:>7s}', flush=True)

    del gpt
    torch.cuda.empty_cache()

    report = dict(
        model_spec=dict(
            orbn_v2='12L, d=768, H=12 (d_chart=64), d_ff=2048, bspline (111.95M total / 73.35M non-emb)',
            modern_gpt='12L, d=768, h=12 (d_head=64), d_ff=2048, RoPE 500k FlashAttn-2 (123.55M total / 84.95M non-emb)',
        ),
        train_crossover_ckpt=train_results,
        decode_scaling=decode_results,
    )
    out_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'\nSaved 12L speed benchmark -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
