"""Benchmark ORBN v2 O(log N) streaming decode vs ModernGPT KV-cache decode across 1K -> 256K.

Measures end-to-end single-token decode latency (ms/tok, tok/s) including LM head logits,
and exact persistent cache memory (MB) from N = 1,024 up to N = 262,144 (256K) tokens.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
import torch
from torch.nn import functional as F

V2_ROOT = Path(__file__).resolve().parent.parent
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from orbn_v2 import (
    ModernGPT_LM,
    ORBNv2CUDAGraphDecoder,
    ORBNv2GenerationCache,
    ORBNv2_LM,
    decode_step_orbn_v2,
)
from orbn_v2.baselines import _apply_rope, _rope_cos_sin
from orbn_v2.streaming import _alloc_layer_cache


@dataclass
class GPTKVCache:
    k: list[torch.Tensor]  # each (1, n_heads, capacity, head_dim) bf16
    v: list[torch.Tensor]
    cos: torch.Tensor      # (1, 1, capacity, head_dim // 2)
    sin: torch.Tensor
    length: int

    def memory_mb(self) -> float:
        # Active KV cache memory for `length` tokens (not overallocated capacity).
        per_tok_bytes = sum(2 * k.shape[1] * k.shape[3] * k.element_size() for k in self.k)
        return (per_tok_bytes * self.length) / 1e6


def alloc_gpt_kv_cache(model: ModernGPT_LM, context_len: int, extra_steps: int = 128) -> GPTKVCache:
    device = model.embedding.weight.device
    cap = context_len + extra_steps
    hd = model.d_model // model.n_heads
    ks = [torch.randn((1, model.n_heads, cap, hd), device=device, dtype=torch.bfloat16) for _ in model.blocks]
    vs = [torch.randn((1, model.n_heads, cap, hd), device=device, dtype=torch.bfloat16) for _ in model.blocks]
    cos, sin = _rope_cos_sin(cap, hd, device, theta=model.rope_theta)
    return GPTKVCache(k=ks, v=vs, cos=cos, sin=sin, length=context_len)


@torch.inference_mode()
def decode_step_gpt(model: ModernGPT_LM, token_id: int, cache: GPTKVCache, *, mixed: bool = True) -> tuple[torch.Tensor, GPTKVCache]:
    device = model.embedding.weight.device
    t = cache.length
    tid = torch.tensor([[token_id]], device=device, dtype=torch.long)
    cos_t = cache.cos[:, :, t:t + 1, :]
    sin_t = cache.sin[:, :, t:t + 1, :]
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed):
        x = model.embedding(tid)  # (1, 1, d)
        for idx, blk in enumerate(model.blocks):
            h = blk.norm1(x)
            q, k, v = blk.qkv(h).chunk(3, dim=-1)
            q = q.view(1, 1, blk.n_heads, blk.head_dim).transpose(1, 2)
            k = k.view(1, 1, blk.n_heads, blk.head_dim).transpose(1, 2)
            v = v.view(1, 1, blk.n_heads, blk.head_dim).transpose(1, 2)
            q = _apply_rope(q, cos_t, sin_t)
            k = _apply_rope(k, cos_t, sin_t)
            cache.k[idx][:, :, t:t + 1, :] = k
            cache.v[idx][:, :, t:t + 1, :] = v
            k_ctx = cache.k[idx][:, :, :t + 1, :]
            v_ctx = cache.v[idx][:, :, :t + 1, :]
            attn = F.scaled_dot_product_attention(q, k_ctx, v_ctx, is_causal=False)
            attn = attn.transpose(1, 2).contiguous().view(1, 1, blk.d_model)
            x = x + blk.proj(attn)
            x = x + blk.ffn(blk.norm2(x))
        x = model.norm_f(x)
        logits = model.lm_head(x[0]).float()
    cache.length = t + 1
    return logits, cache


def bench_orbn_decode(model: ORBNv2_LM, context_len: int, *, cache_dtype: torch.dtype, steps: int = 64, warmup: int = 8) -> dict:
    device = model.embedding.weight.device
    layers = [_alloc_layer_cache(blk.mixer, device, max_cache_levels=20, cache_dtype=cache_dtype) for blk in model.blocks]
    for lc in layers:
        lc.length = context_len
    cache = ORBNv2GenerationCache(layers=layers, max_cache_levels=20)
    mem_mb = cache.memory_mb()

    for w in range(warmup):
        decode_step_orbn_v2(model, 42 + w, cache, mixed=True, return_logits=True)
    for lc in layers:
        lc.length = context_len
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(steps):
        decode_step_orbn_v2(model, 100 + s, cache, mixed=True, return_logits=True)
    torch.cuda.synchronize()
    ms_per_tok = (time.perf_counter() - t0) * 1000.0 / steps
    return dict(ms_per_tok=ms_per_tok, tok_per_sec=1000.0 / ms_per_tok, cache_mb=mem_mb)


def bench_gpt_decode(model: ModernGPT_LM, context_len: int, *, steps: int = 64, warmup: int = 8) -> dict:
    cache = alloc_gpt_kv_cache(model, context_len, extra_steps=steps + warmup + 4)
    mem_mb = cache.memory_mb()
    for w in range(warmup):
        decode_step_gpt(model, 42 + w, cache, mixed=True)
    cache.length = context_len
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(steps):
        decode_step_gpt(model, 100 + s, cache, mixed=True)
    torch.cuda.synchronize()
    ms_per_tok = (time.perf_counter() - t0) * 1000.0 / steps
    del cache
    torch.cuda.empty_cache()
    return dict(ms_per_tok=ms_per_tok, tok_per_sec=1000.0 / ms_per_tok, cache_mb=mem_mb)


def bench_orbn_graph_decode(decoder: ORBNv2CUDAGraphDecoder, context_len: int, *, steps: int = 128, warmup: int = 16) -> dict:
    mem_mb = decoder.memory_mb()
    decoder.reset(context_len)
    tok_buf = torch.tensor([42], device=decoder.device, dtype=torch.long)
    for _ in range(warmup):
        decoder.step_greedy(tok_buf)
    decoder.reset(context_len)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    tok = tok_buf
    for _ in range(steps):
        tok = decoder.step_greedy(tok)
    torch.cuda.synchronize()
    ms_per_tok = (time.perf_counter() - t0) * 1000.0 / steps
    return dict(ms_per_tok=ms_per_tok, tok_per_sec=1000.0 / ms_per_tok, cache_mb=mem_mb)


def main() -> None:
    device = torch.device('cuda:0')
    orbn = ORBNv2_LM(vocab_size=50257, n_layers=4, d_model=384, n_charts=8, d_ff=1024, checkpoint_blocks=False).to(device).eval()
    gpt = ModernGPT_LM(vocab_size=50257, n_layers=4, d_model=384, n_heads=6, d_ff=1024, checkpoint_blocks=False).to(device).eval()

    dec_bf16 = ORBNv2CUDAGraphDecoder(orbn, max_cache_levels=20, mixed=True, cache_dtype=torch.bfloat16)
    dec_fp32 = ORBNv2CUDAGraphDecoder(orbn, max_cache_levels=20, mixed=True, cache_dtype=torch.float32)

    lengths = (1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288)
    report = {
        'lengths': list(lengths),
        'orbn_v2_eager_bf16': {},
        'orbn_v2_graph_fp32': {},
        'orbn_v2_graph_bf16': {},
        'modern_gpt_kv': {},
    }

    print(
        'Context | ORBN v2 Eager (ms/tok) | ORBN v2 GRAPH fp32 (ms/tok | tok/s) | '
        'ORBN v2 GRAPH bf16 (ms/tok | tok/s | Cache) | ModernGPT KV (ms/tok | tok/s | Cache) | Graph Speedup',
        flush=True,
    )
    print('-' * 165, flush=True)
    for n in lengths:
        k = str(n)
        re = bench_orbn_decode(orbn, n, cache_dtype=torch.bfloat16, steps=32, warmup=4)
        rg32 = bench_orbn_graph_decode(dec_fp32, n)
        rg16 = bench_orbn_graph_decode(dec_bf16, n)
        try:
            rg = bench_gpt_decode(gpt, n)
        except Exception as exc:
            rg = dict(error=str(exc))
        report['orbn_v2_eager_bf16'][k] = re
        report['orbn_v2_graph_fp32'][k] = rg32
        report['orbn_v2_graph_bf16'][k] = rg16
        report['modern_gpt_kv'][k] = rg

        if 'error' in rg:
            g_str = f'ERR: {rg["error"][:24]}'
            sp_str = '   N/A'
        else:
            g_str = f'{rg["ms_per_tok"]:5.2f} ms | {rg["tok_per_sec"]:6.0f} | {rg["cache_mb"]:6.1f} MB'
            sp_str = f'{rg["ms_per_tok"] / rg16["ms_per_tok"]:6.2f}x'
        print(
            f'{n:7d} | {re["ms_per_tok"]:6.2f} ms              | '
            f'{rg32["ms_per_tok"]:5.2f} ms | {rg32["tok_per_sec"]:6.0f} tok/s       | '
            f'{rg16["ms_per_tok"]:5.2f} ms | {rg16["tok_per_sec"]:6.0f} | {rg16["cache_mb"]:5.1f} MB    | '
            f'{g_str:37s} | {sp_str}',
            flush=True,
        )

    out_path = V2_ROOT / 'output/decode_benchmark.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'\nSaved -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
