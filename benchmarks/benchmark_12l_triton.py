"""End-to-end 12L (112M, d=768, H=12, d_chart=64, ckpt=True) Training Crossover Benchmark:
  ORBN v2 (Fused Triton B-Spline) vs ORBN v2 (Pure PyTorch) vs ModernGPT (FlashAttn-2)
from 8K -> 131,072 (128K) and 262,144 (256K) tokens on RTX 4090 (24 GB).
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
import torch

V2_ROOT = Path(__file__).resolve().parent.parent
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from orbn_v2 import ModernGPT_LM, ORBNv2Config, ORBNv2_LM, triton_runtime_ready


def _bench_train_step(model: torch.nn.Module, seq_len: int, *, warmup: int = 1, iters: int = 3) -> dict:
    device = torch.device('cuda:0')
    ids = torch.randint(0, 50257, (1, seq_len), device=device, dtype=torch.long)
    model.train()
    try:
        for _ in range(warmup):
            model.zero_grad(set_to_none=True)
            loss, _ = model.chunked_nll(ids, mixed=True, ce_chunk_size=1024)
            loss.backward()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(iters):
            model.zero_grad(set_to_none=True)
            loss, _ = model.chunked_nll(ids, mixed=True, ce_chunk_size=1024)
            loss.backward()
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        return dict(ok=True, ms=round(dt_ms, 2), tok_per_sec=round(seq_len * 1000.0 / dt_ms, 1), peak_vram_gb=round(peak_gb, 2))
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return dict(ok=False, error='OOM')


def main() -> None:
    torch.cuda.set_per_process_memory_fraction(0.92, device=0)
    assert triton_runtime_ready(), 'Triton runtime not ready!'

    seq_lens = (8192, 16384, 32768, 65536, 98304, 131072, 196608, 262144)
    results = {str(n): {} for n in seq_lens}

    arms = [
        ('orbn_v2_12l_triton', lambda: ORBNv2_LM.from_config(ORBNv2Config(
            vocab_size=50257, n_layers=12, d_model=768, n_charts=12, d_ff=2048,
            fine_start_level=3, spatial_basis='bspline', max_level_buckets=18,
            checkpoint_blocks=True, use_fused=True, use_triton=True,
        )).cuda()),
        ('orbn_v2_12l_pytorch', lambda: ORBNv2_LM.from_config(ORBNv2Config(
            vocab_size=50257, n_layers=12, d_model=768, n_charts=12, d_ff=2048,
            fine_start_level=3, spatial_basis='bspline', max_level_buckets=18,
            checkpoint_blocks=True, use_fused=True, use_triton=False,
        )).cuda()),
        ('modern_gpt_12l_fa2', lambda: ModernGPT_LM(
            vocab_size=50257, n_layers=12, d_model=768, n_heads=12, d_ff=2048,
            rope_theta=500_000.0, checkpoint_blocks=True,
        ).cuda()),
    ]

    for arm_name, builder in arms:
        print(f'\n=== Benchmarking 12L Arm: {arm_name} ===', flush=True)
        model = builder()
        for n in seq_lens:
            iters = 3 if n <= 65536 else 2
            res = _bench_train_step(model, n, warmup=1, iters=iters)
            results[str(n)][arm_name] = res
            if res['ok']:
                print(f'  N={n:7d} | {res["ms"]:8.1f} ms | {res["tok_per_sec"]:7.0f} tok/s | {res["peak_vram_gb"]:5.2f} GB', flush=True)
            else:
                print(f'  N={n:7d} | {res["error"]}', flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    print('\n=== 12L End-to-End Training Crossover Summary (Triton vs PyTorch vs FlashAttn-2) ===', flush=True)
    print(f'{"SeqLen":>8s} | {"ORBN-Triton":>22s} | {"ORBN-PyTorch":>22s} | {"GPT-FA2":>22s} | {"Tri/PT":>6s} | {"GPT/Tri":>7s}', flush=True)
    print('-' * 102, flush=True)
    for n in seq_lens:
        r = results[str(n)]
        rt, rp, rg = r['orbn_v2_12l_triton'], r['orbn_v2_12l_pytorch'], r['modern_gpt_12l_fa2']
        st = f'{rt["tok_per_sec"]:6.0f} t/s ({rt["peak_vram_gb"]:4.1f}G)' if rt['ok'] else 'OOM'
        sp = f'{rp["tok_per_sec"]:6.0f} t/s ({rp["peak_vram_gb"]:4.1f}G)' if rp['ok'] else 'OOM'
        sg = f'{rg["tok_per_sec"]:6.0f} t/s ({rg["peak_vram_gb"]:4.1f}G)' if rg['ok'] else 'OOM'
        r_tp = f'{rp["ms"]/rt["ms"]:5.2f}x' if (rt['ok'] and rp['ok']) else '  n/a'
        r_gt = f'{rg["ms"]/rt["ms"]:6.2f}x' if (rt['ok'] and rg['ok']) else '   n/a'
        print(f'{n:8d} | {st:>22s} | {sp:>22s} | {sg:>22s} | {r_tp:>6s} | {r_gt:>7s}', flush=True)

    out_path = V2_ROOT / 'output' / 'scale_12l_triton_speed.json'
    out_path.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f'\nSaved 12L Triton speed crossover -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
