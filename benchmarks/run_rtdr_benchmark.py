"""Recursive Trace & Dependency Resolution (RTDR v3): Unified (var, S_j) Key-Value Grammar
+ Log-Space Exponential Deposit Mass (`mass_mode='exp'`) from 4K -> 1,048,576 (1M) Tokens.

Unified Trace Grammar (`vocab_size = 128`):
  Every WRITE in the entire language uses the identical 3-gram `(var, S_j, val)`.
  Every READ in the entire language uses the identical 3-gram `(var, S_j, :) -> val`.

  - Foundation (index 0, 25 tokens):
      INIT  (var_0 S0 h0) (var_0 S1 h1) ... (var_0 S7 h7)
  - Fetch-then-ALU Transform (84 tokens, interleaved across up to 1M noise + distractors):
      UPDATE dst src op  (src S_j : h_j  op c_j => dst S_j v_j)_{j=0..7}
      where h_j = src[S_j] (retrieved across up to 1M tokens) and v_j = op(h_j, c_j), op in {XOR, ADD}.
  - Final Query (end of stream, 35 tokens):
      QUERY var_final ANS  (var_final S0 : h0) ... (var_final S7 : h7)

Evaluation (ZERO CHEATING — True Autoregressive Recursive Resolution):
  - At every `UPDATE` and `QUERY`, neither `h_j` nor `v_j` is shown to the model!
  - At `src S_j :`, the model autoregressively fetches `h_hat_j` from the live stream;
    at `h_hat_j op c_j => dst S_j`, it computes `v_hat_j = op(h_hat_j, c_j)` and feeds `v_hat_j` forward!
  - Zero-shot length extrapolation: 4K -> 16K -> 64K -> 256K -> 512K -> 1,048,576 (1M)
  - Zero-shot hop-depth extrapolation: K in {0, 1, 2, 4, 8}.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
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
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from orbn_v2 import (
    ModernGPT_LM,
    ORBNv2CUDAGraphDecoder,
    ORBNv2Config,
    ORBNv2_LM,
    prefill_mixer_chunk,
)
from orbn_v2.baselines import _apply_rope, _rope_cos_sin


VOCAB_SIZE = 128
HEX_OFFSET = 0      # 0..15
SLOT_OFFSET = 16    # 16..23  : S0..S7
VAR_OFFSET = 24     # 24..39  : var_0 .. var_15
TOK_INIT = 40
TOK_UPDATE = 41
TOK_XOR = 42
TOK_ADD = 43
TOK_QUERY = 44
TOK_ANS = 45
TOK_COLON = 46      # :  (follows `var S_j`, predicts fetched value h_j)
TOK_ARROW = 47      # => (precedes `dst S_j v_j` write)
NOISE_LO = 48
NOISE_HI = 128      # 80 distinct noise tokens

INIT_LEN = 1 + 8 * 3          # 25
UPDATE_LEN = 4 + 8 * 10       # 84
QUERY_LEN = 3 + 8 * 4         # 35


def _make_init_stmt(var_id: int, nibbles: list[int]) -> list[int]:
    # 25 tokens: INIT (var_id S_j h_j)_{j=0..7}
    out = [TOK_INIT]
    for j, h in enumerate(nibbles):
        out.extend([VAR_OFFSET + var_id, SLOT_OFFSET + j, HEX_OFFSET + h])
    return out


def _make_update_fetch_alu_stmt(
    dst_id: int, src_id: int, op_tok: int, mask: list[int], src_vals: list[int], out_vals: list[int]
) -> list[int]:
    # 84 tokens: UPDATE dst src op (src S_j : h_j op c_j => dst S_j v_j)_{j=0..7}
    out = [TOK_UPDATE, VAR_OFFSET + dst_id, VAR_OFFSET + src_id, op_tok]
    for j in range(8):
        out.extend([
            VAR_OFFSET + src_id, SLOT_OFFSET + j, TOK_COLON, HEX_OFFSET + src_vals[j],
            op_tok, HEX_OFFSET + mask[j], TOK_ARROW,
            VAR_OFFSET + dst_id, SLOT_OFFSET + j, HEX_OFFSET + out_vals[j],
        ])
    return out


def _make_query_stmt(var_id: int, vals: list[int]) -> list[int]:
    # 35 tokens: QUERY var_id ANS (var_id S_j : h_j)_{j=0..7}
    out = [TOK_QUERY, VAR_OFFSET + var_id, TOK_ANS]
    for j, h in enumerate(vals):
        out.extend([VAR_OFFSET + var_id, SLOT_OFFSET + j, TOK_COLON, HEX_OFFSET + h])
    return out


def _apply_op(src_vals: list[int], op_tok: int, mask: list[int]) -> list[int]:
    if op_tok == TOK_XOR:
        return [a ^ b for a, b in zip(src_vals, mask)]
    return [(a + b) & 0xF for a, b in zip(src_vals, mask)]


def generate_rtdr_trace(
    seq_len: int,
    num_hops: int,
    rng: np.random.Generator,
    *,
    num_distractors: int = 1,
) -> tuple[torch.Tensor, list[int], list[dict]]:
    """Generate one unified RTDR v3 trace of length `seq_len` with `num_hops` hops."""
    arr = rng.integers(NOISE_LO, NOISE_HI, size=seq_len, dtype=np.int64)

    n_chain_unique = min(12, num_hops + 1)
    n_dist_vars = min(16 - n_chain_unique, num_distractors * 2)
    perm = rng.choice(16, size=n_chain_unique + n_dist_vars, replace=False).tolist()
    chain_pool = perm[:n_chain_unique]
    dist_vars = perm[n_chain_unique:]
    chain_vars = [chain_pool[i % n_chain_unique] for i in range(num_hops + 1)]

    # 1. Foundation at Index 0
    seed_vals = rng.integers(0, 16, size=8).tolist()
    init_stmt = _make_init_stmt(chain_vars[0], seed_vals)
    arr[0:INIT_LEN] = init_stmt

    # 2. Active chain UPDATE statements + distractors
    cur_vals = list(seed_vals)
    active_items = []
    for k in range(num_hops):
        op_tok = TOK_XOR if int(rng.integers(0, 2)) == 0 else TOK_ADD
        mask = rng.integers(0, 16, size=8).tolist()
        next_vals = _apply_op(cur_vals, op_tok, mask)
        dst_id, src_id = chain_vars[k + 1], chain_vars[k]
        stmt = _make_update_fetch_alu_stmt(dst_id, src_id, op_tok, mask, cur_vals, next_vals)
        active_items.append(dict(
            stmt=stmt, is_update=True, dst_id=dst_id, src_id=src_id, op_tok=op_tok,
            mask=mask, src_vals=list(cur_vals), out_vals=next_vals,
        ))
        cur_vals = next_vals

    dist_items = []
    for d_i in range(0, len(dist_vars) - 1, 2):
        d_seed = rng.integers(0, 16, size=8).tolist()
        dist_items.append(dict(stmt=_make_init_stmt(dist_vars[d_i], d_seed), is_update=False))
        d_op = TOK_XOR if int(rng.integers(0, 2)) == 0 else TOK_ADD
        d_mask = rng.integers(0, 16, size=8).tolist()
        d_out = _apply_op(d_seed, d_op, d_mask)
        dist_items.append(dict(
            stmt=_make_update_fetch_alu_stmt(dist_vars[d_i + 1], dist_vars[d_i], d_op, d_mask, d_seed, d_out),
            is_update=True, dst_id=dist_vars[d_i + 1], src_id=dist_vars[d_i], op_tok=d_op,
            mask=d_mask, src_vals=d_seed, out_vals=d_out,
        ))

    usable_lo = INIT_LEN + 3
    usable_hi = seq_len - QUERY_LEN - 8
    n_events = len(active_items) + len(dist_items)
    while n_events > 0 and (usable_hi - usable_lo) < n_events * (UPDATE_LEN + 2) and dist_items:
        dist_items = dist_items[:-2]
        n_events = len(active_items) + len(dist_items)

    events: list[dict] = []
    if n_events > 0:
        span = (usable_hi - usable_lo) // n_events
        anchors = []
        for idx in range(n_events):
            lo = usable_lo + idx * span
            hi = lo + max(0, span - UPDATE_LEN - 1)
            anchors.append(int(rng.integers(lo, hi + 1)))

        active_slots = sorted(rng.choice(n_events, size=len(active_items), replace=False).tolist())
        dist_slots = sorted(i for i in range(n_events) if i not in set(active_slots))
        for slot_i, item in zip(active_slots, active_items):
            pos = anchors[slot_i]
            arr[pos:pos + len(item['stmt'])] = item['stmt']
            if item['is_update']:
                events.append(dict(
                    kind='update', pos=pos, dst_id=item['dst_id'], src_id=item['src_id'],
                    op_tok=item['op_tok'], mask=item['mask'],
                    src_vals=item['src_vals'], out_vals=item['out_vals'],
                ))
        for slot_i, item in zip(dist_slots, dist_items):
            pos = anchors[slot_i]
            arr[pos:pos + len(item['stmt'])] = item['stmt']
            if item['is_update']:
                events.append(dict(
                    kind='update', pos=pos, dst_id=item['dst_id'], src_id=item['src_id'],
                    op_tok=item['op_tok'], mask=item['mask'],
                    src_vals=item['src_vals'], out_vals=item['out_vals'],
                ))

    # 3. Final QUERY
    q_start = seq_len - QUERY_LEN
    arr[q_start:seq_len] = _make_query_stmt(chain_vars[-1], cur_vals)
    events.append(dict(kind='query', pos=q_start, var_id=chain_vars[-1], out_vals=cur_vals))
    events.sort(key=lambda e: e['pos'])

    return torch.from_numpy(arr), cur_vals, events


@torch.inference_mode()
def inspect_orbn_mass_profile(model: ORBNv2_LM, seq_len: int = 4096) -> dict:
    """Measure learned deposit-mass separation between key-value writes vs noise tokens."""
    model.eval()
    rng = np.random.default_rng(777)
    ids_1d, _, _ = generate_rtdr_trace(seq_len, 2, rng, num_distractors=1)
    ids = ids_1d[None].to(model.embedding.weight.device)
    is_noise = (ids_1d >= NOISE_LO).to(ids.device)
    is_hex = (ids_1d < 16).to(ids.device)
    layer_stats = []
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=True):
        x = model.embedding(ids)
        for l_idx, blk in enumerate(model.blocks):
            xn = blk.norm1(x)
            m = blk.mixer._eval_dep_mass(blk.mixer.mass_proj(xn))[0]  # (N, H)
            noise_med = float(m[is_noise].median().item())
            hex_p95 = float(m[is_hex].quantile(0.95).item())
            m_max = float(m.max().item())
            m_min = float(m.min().item())
            layer_stats.append(dict(
                layer=l_idx, noise_med=round(noise_med, 6), hex_p95=round(hex_p95, 2),
                min=round(m_min, 6), max=round(m_max, 2),
                snr_ratio=round(hex_p95 / max(noise_med, 1e-12), 1),
            ))
            mix_out, _ = blk.mixer(xn, single_doc_verified=True)
            x = x + mix_out
            x = x + blk.ffn(blk.norm2(x))
    return dict(seq_len=seq_len, layers=layer_stats)


def train_rtdr_model(
    arm_name: str,
    model: torch.nn.Module,
    *,
    stages: tuple[tuple[int, int, int, int, int, float], ...] = (
        # (seq_len, batch_size, steps, max_hops, num_distractors, mass_reg_weight)
        (384, 16, 1200, 1, 1, 0.005),  # Stage 1: distractor active from step 1 -> true (var, S_j) routing!
        (512, 16, 800, 3, 1, 0.005),   # Stage 2: K=0..3 recursive chaining at FULL peak LR
        (1024, 8, 500, 3, 2, 0.008),   # Stage 3: 1K noise rejection + log-mass sparsity
        (4096, 4, 500, 3, 2, 0.010),   # Stage 4: 4K long-range precision + exponential SNR push
    ),
    lr: float = 4e-4,
    warmup: int = 100,
    mass_reg_warmup_start: int = 400,
    mass_reg_warmup_end: int = 1200,
    use_mass_reg: bool = False,
    seed: int = 42,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    device = torch.device('cuda:0')
    total_steps = sum(st[2] for st in stages)
    plateau_end = stages[0][2] + stages[1][2]  # hold full peak LR through Stages 1 & 2!
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f'\n=== Training RTDR v4 Arm: {arm_name} (params={n_params/1e6:.2f}M, stages={len(stages)}, '
        f'total_steps={total_steps}, mass_reg={use_mass_reg}) ===',
        flush=True,
    )

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        exempt = p.ndim < 2 or any(
            k in name for k in (
                'norm', 'embedding', 'bias', 'mass_proj',
                'raw_prior', 'fine_residual_scale', 'ultra_residual_scale', 'level_bias',
            )
        )
        (no_decay if exempt else decay).append(p)
    optimizer = torch.optim.AdamW(
        [{'params': decay, 'weight_decay': 0.05}, {'params': no_decay, 'weight_decay': 0.0}],
        lr=lr,
    )

    def lr_lambda(s: int) -> float:
        if warmup > 0 and s < warmup:
            return float(s + 1) / float(warmup)
        if s < plateau_end:
            return 1.0
        prog = min(1.0, max(0.0, (s - plateau_end) / max(1, total_steps - plateau_end)))
        return 0.15 + 0.425 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if use_mass_reg and hasattr(model, 'set_mass_reg_tracking'):
        model.set_mass_reg_tracking(True)

    model.train()
    t0 = time.perf_counter()
    global_step = 0
    history = []

    for st_idx, (seq_len, batch_size, st_steps, max_hops, n_dist, st_mreg_w) in enumerate(stages, start=1):
        hop_choices = list(range(max_hops + 1))
        print(
            f'  -- Stage {st_idx}/{len(stages)}: L={seq_len}, B={batch_size}, steps={st_steps}, '
            f'K=0..{max_hops}, dist={n_dist}, mreg_w={st_mreg_w if use_mass_reg else 0.0} --',
            flush=True,
        )

        for loc_step in range(1, st_steps + 1):
            global_step += 1
            seqs = []
            q_flat, t_flat, k_flat = [], [], []  # k_flat: 0=FETCH, 1=ALU, 2=QRY

            for b_i in range(batch_size):
                k_h = hop_choices[(global_step * batch_size + b_i) % len(hop_choices)]
                s_ids, _, events = generate_rtdr_trace(seq_len, k_h, rng, num_distractors=n_dist)
                seqs.append(s_ids)
                off = b_i * seq_len
                for ev in events:
                    pos = ev['pos']
                    if ev['kind'] == 'update':
                        for j in range(8):
                            b = pos + 4 + 10 * j
                            # b + 2 is TOK_COLON (after `src S_j`) -> predicts src_vals[j]
                            q_flat.append(off + b + 2); t_flat.append(ev['src_vals'][j]); k_flat.append(0)
                            # b + 8 is S_j (after `h_j op c_j => dst`) -> predicts out_vals[j]
                            q_flat.append(off + b + 8); t_flat.append(ev['out_vals'][j]); k_flat.append(1)
                    else:
                        for j in range(8):
                            # pos + 3 + 4*j + 2 is TOK_COLON (after `var_final S_j`) -> predicts out_vals[j]
                            q_flat.append(off + pos + 3 + 4 * j + 2); t_flat.append(ev['out_vals'][j]); k_flat.append(2)

            ids = torch.stack(seqs, dim=0).to(device, non_blocking=True)
            qt = torch.tensor(q_flat, device=device, dtype=torch.long)
            tt = torch.tensor(t_flat, device=device, dtype=torch.long)
            kt = torch.tensor(k_flat, device=device, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)
            hidden = model.forward_hidden(ids, mixed=True).reshape(-1, model.d_model)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=True):
                logits = model.lm_head(hidden[qt]).float()
            ce_loss = F.cross_entropy(logits, tt)

            mreg_val = 0.0
            lam = 0.0
            if use_mass_reg and hasattr(model, 'pop_mass_sparsity_loss'):
                mass_reg = model.pop_mass_sparsity_loss()
                mreg_val = float(mass_reg.detach().item())
                if global_step <= mass_reg_warmup_start:
                    lam = 0.0
                elif global_step < mass_reg_warmup_end:
                    frac = float(global_step - mass_reg_warmup_start) / float(max(1, mass_reg_warmup_end - mass_reg_warmup_start))
                    lam = st_mreg_w * frac
                else:
                    lam = st_mreg_w
                loss = ce_loss + lam * mass_reg
            else:
                loss = ce_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            if loc_step == 1 or loc_step % 200 == 0 or loc_step == st_steps:
                torch.cuda.synchronize()
                preds = logits.argmax(dim=-1)
                fa = (preds[kt == 0] == tt[kt == 0]).float().mean().item() * 100.0 if (kt == 0).any() else 100.0
                aa = (preds[kt == 1] == tt[kt == 1]).float().mean().item() * 100.0 if (kt == 1).any() else 100.0
                qa = (preds[kt == 2] == tt[kt == 2]).float().mean().item() * 100.0
                el = time.perf_counter() - t0
                history.append(dict(
                    step=global_step, seq_len=seq_len, ce_loss=float(ce_loss.item()),
                    mreg=mreg_val, lam=lam, fetch=fa, alu=aa, qry=qa, t=el,
                ))
                mreg_str = f' mreg={mreg_val:4.2f}(w={lam:.4f})' if use_mass_reg else ''
                print(
                    f'  [{arm_name}] s{global_step:4d}/{total_steps} (L={seq_len:4d}) | ce={ce_loss.item():.4f}{mreg_str} | '
                    f'FETCH={fa:5.1f}% ALU={aa:5.1f}% QRY={qa:5.1f}% | lr={optimizer.param_groups[0]["lr"]:.2e} | t={el:.1f}s',
                    flush=True,
                )

    if use_mass_reg and hasattr(model, 'set_mass_reg_tracking'):
        model.set_mass_reg_tracking(False)
    torch.cuda.synchronize()
    return dict(train_seconds=time.perf_counter() - t0, params=n_params, history=history)


# --- Ultra-fast CUDA-Graphed + Dyadic-Chunked Stream Advancer for ORBN v2 ---
@torch.inference_mode()
def _advance_orbn_graphed(
    decoder: ORBNv2CUDAGraphDecoder,
    token_ids: torch.Tensor,
    *,
    max_chunk_size: int = 32768,
) -> torch.Tensor:
    """Advance ORBNv2CUDAGraphDecoder across arbitrary token slice using dyadic chunks + CUDA Graph steps."""
    ids = token_ids[0] if token_ids.ndim == 2 else token_ids
    total = len(ids)
    model = decoder.model
    cache = decoder.cache
    device = decoder.device
    min_chunk = max(1 << blk.mixer.fine_start_level for blk in model.blocks)

    pos = 0
    last_logits = None
    while pos < total:
        t = decoder._length
        rem = total - pos
        max_align = max_chunk_size if t == 0 else min(max_chunk_size, t & -t)
        c_max = min(rem, max_align)
        c = 1 << (c_max.bit_length() - 1) if c_max >= min_chunk else 0

        if c >= min_chunk:
            for lc in cache.layers:
                lc.length = t
            chunk_ids = ids[pos:pos + c].to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=decoder.mixed):
                x = model.embedding(chunk_ids)
                for blk, lc in zip(model.blocks, cache.layers):
                    mix_out = prefill_mixer_chunk(blk.mixer, blk.norm1(x), lc)
                    x = x + mix_out
                    x = x + blk.ffn(blk.norm2(x))
                if pos + c == total:
                    last_h = model.norm_f(x[-1:])
                    last_logits = model.lm_head(last_h).float()
            new_t = t + c
            decoder._step_buf.fill_(new_t)
            decoder._length = new_t
            pos += c
        else:
            last_logits = decoder.step(int(ids[pos].item()))
            pos += 1
    return last_logits


# --- Exact Chunked Streaming KV-Cache Helper for ModernGPT ---
@dataclass
class _GPTStreamCache:
    k: list[torch.Tensor]
    v: list[torch.Tensor]
    cos: torch.Tensor
    sin: torch.Tensor
    length: int


@torch.inference_mode()
def _alloc_gpt_stream_cache(model: ModernGPT_LM, capacity: int, *, dtype: torch.dtype = torch.bfloat16) -> _GPTStreamCache:
    device = model.embedding.weight.device
    hd = model.d_model // model.n_heads
    ks = [torch.empty((1, model.n_heads, capacity, hd), device=device, dtype=dtype) for _ in model.blocks]
    vs = [torch.empty((1, model.n_heads, capacity, hd), device=device, dtype=dtype) for _ in model.blocks]
    cos, sin = _rope_cos_sin(capacity, hd, device, theta=model.rope_theta)
    return _GPTStreamCache(k=ks, v=vs, cos=cos, sin=sin, length=0)


@torch.inference_mode()
def _stream_advance_gpt(
    model: ModernGPT_LM,
    token_ids: torch.Tensor,
    cache: _GPTStreamCache,
    *,
    max_chunk_size: int = 2048,
    mixed: bool = True,
) -> torch.Tensor:
    ids = token_ids[0] if token_ids.ndim == 2 else token_ids
    total = len(ids)
    device = model.embedding.weight.device
    pos = 0
    last_h = None

    while pos < total:
        c = min(max_chunk_size, total - pos)
        t0 = cache.length
        t1 = t0 + c
        chunk = ids[pos:pos + c][None].to(device, non_blocking=True)
        cos_c = cache.cos[:, :, t0:t1, :]
        sin_c = cache.sin[:, :, t0:t1, :]

        attn_mask = None
        use_is_causal = (t0 == 0 and c > 1)
        if t0 > 0 and c > 1:
            q_pos = torch.arange(t0, t1, device=device)[:, None]
            k_pos = torch.arange(0, t1, device=device)[None, :]
            attn_mask = (k_pos <= q_pos)[None, None, :, :]

        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed):
            x = model.embedding(chunk)
            for idx, blk in enumerate(model.blocks):
                h = blk.norm1(x)
                q, k, v = blk.qkv(h).chunk(3, dim=-1)
                q = q.view(1, c, blk.n_heads, blk.head_dim).transpose(1, 2)
                k = k.view(1, c, blk.n_heads, blk.head_dim).transpose(1, 2)
                v = v.view(1, c, blk.n_heads, blk.head_dim).transpose(1, 2)
                q = _apply_rope(q, cos_c, sin_c)
                k = _apply_rope(k, cos_c, sin_c)
                cache.k[idx][:, :, t0:t1, :] = k
                cache.v[idx][:, :, t0:t1, :] = v
                k_ctx = cache.k[idx][:, :, :t1, :]
                v_ctx = cache.v[idx][:, :, :t1, :]
                attn = F.scaled_dot_product_attention(q, k_ctx, v_ctx, attn_mask=attn_mask, is_causal=use_is_causal)
                attn = attn.transpose(1, 2).contiguous().view(1, c, blk.d_model)
                x = x + blk.proj(attn)
                x = x + blk.ffn(blk.norm2(x))
            if pos + c == total:
                last_h = model.norm_f(x[:, -1:, :])[0]
        cache.length = t1
        pos += c

    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed):
        return model.lm_head(last_h).float()


@torch.inference_mode()
def _run_autoregressive_fetch_alu_trace(
    model: torch.nn.Module,
    ids_1d: torch.Tensor,
    events: list[dict],
    *,
    is_orbn_v2: bool,
    orbn_dec: ORBNv2CUDAGraphDecoder | None = None,
) -> tuple[list[int], float, float, float]:
    """TRUE ZERO-CHEATING recursive evaluation: model generates every h_j AND every v_j itself!

    Returns: (final_8_nibbles, fetch_acc_pct, alu_acc_pct, elapsed_ms)
    """
    t_start = time.perf_counter()
    seq_len = len(ids_1d)
    cursor = 0
    fetch_hits = fetch_tot = 0
    alu_hits = alu_tot = 0
    final_preds: list[int] = []

    if is_orbn_v2:
        assert orbn_dec is not None
        orbn_dec.reset(0)
        for ev in events:
            pos = ev['pos']
            if ev['kind'] == 'update':
                _advance_orbn_graphed(orbn_dec, ids_1d[cursor:pos + 4])
                src_tok = VAR_OFFSET + ev['src_id']
                dst_tok = VAR_OFFSET + ev['dst_id']
                op_tok = ev['op_tok']
                for j in range(8):
                    # Feed `src S_j :` -> predict h_hat_j!
                    orbn_dec.step(src_tok)
                    orbn_dec.step(SLOT_OFFSET + j)
                    lg_h = orbn_dec.step(TOK_COLON)
                    h_hat = int(lg_h[0, :16].argmax().item())
                    fetch_hits += int(h_hat == ev['src_vals'][j])
                    fetch_tot += 1
                    # Feed `h_hat op c_j => dst S_j` -> predict v_hat_j!
                    orbn_dec.step(HEX_OFFSET + h_hat)
                    orbn_dec.step(op_tok)
                    orbn_dec.step(HEX_OFFSET + ev['mask'][j])
                    orbn_dec.step(TOK_ARROW)
                    orbn_dec.step(dst_tok)
                    lg_v = orbn_dec.step(SLOT_OFFSET + j)
                    v_hat = int(lg_v[0, :16].argmax().item())
                    alu_hits += int(v_hat == ev['out_vals'][j])
                    alu_tot += 1
                    # Feed model's OWN v_hat into live stream for future hops!
                    orbn_dec.step(HEX_OFFSET + v_hat)
                cursor = pos + UPDATE_LEN
            else:
                _advance_orbn_graphed(orbn_dec, ids_1d[cursor:pos + 3])
                v_tok = VAR_OFFSET + ev['var_id']
                preds = []
                for j in range(8):
                    orbn_dec.step(v_tok)
                    orbn_dec.step(SLOT_OFFSET + j)
                    lg = orbn_dec.step(TOK_COLON)
                    p = int(lg[0, :16].argmax().item())
                    preds.append(p)
                    orbn_dec.step(HEX_OFFSET + p)
                final_preds = preds
                cursor = pos + QUERY_LEN
    else:
        cache = _alloc_gpt_stream_cache(model, capacity=seq_len + 4)
        for ev in events:
            pos = ev['pos']
            if ev['kind'] == 'update':
                _stream_advance_gpt(model, ids_1d[cursor:pos + 4], cache, max_chunk_size=2048, mixed=True)
                src_tok = VAR_OFFSET + ev['src_id']
                dst_tok = VAR_OFFSET + ev['dst_id']
                op_tok = ev['op_tok']
                for j in range(8):
                    pref = torch.tensor([src_tok, SLOT_OFFSET + j, TOK_COLON], dtype=torch.long)
                    lg_h = _stream_advance_gpt(model, pref, cache, max_chunk_size=4, mixed=True)
                    h_hat = int(lg_h[0, :16].argmax().item())
                    fetch_hits += int(h_hat == ev['src_vals'][j])
                    fetch_tot += 1
                    alu_seq = torch.tensor(
                        [HEX_OFFSET + h_hat, op_tok, HEX_OFFSET + ev['mask'][j], TOK_ARROW, dst_tok, SLOT_OFFSET + j],
                        dtype=torch.long,
                    )
                    lg_v = _stream_advance_gpt(model, alu_seq, cache, max_chunk_size=8, mixed=True)
                    v_hat = int(lg_v[0, :16].argmax().item())
                    alu_hits += int(v_hat == ev['out_vals'][j])
                    alu_tot += 1
                    _stream_advance_gpt(model, torch.tensor([HEX_OFFSET + v_hat], dtype=torch.long), cache, max_chunk_size=1, mixed=True)
                cursor = pos + UPDATE_LEN
            else:
                _stream_advance_gpt(model, ids_1d[cursor:pos + 3], cache, max_chunk_size=2048, mixed=True)
                v_tok = VAR_OFFSET + ev['var_id']
                preds = []
                for j in range(8):
                    q_seq = torch.tensor([v_tok, SLOT_OFFSET + j, TOK_COLON], dtype=torch.long)
                    lg = _stream_advance_gpt(model, q_seq, cache, max_chunk_size=4, mixed=True)
                    p = int(lg[0, :16].argmax().item())
                    preds.append(p)
                    _stream_advance_gpt(model, torch.tensor([HEX_OFFSET + p], dtype=torch.long), cache, max_chunk_size=1, mixed=True)
                final_preds = preds
                cursor = pos + QUERY_LEN
        del cache

    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    fetch_acc = (100.0 * fetch_hits / fetch_tot) if fetch_tot > 0 else 100.0
    alu_acc = (100.0 * alu_hits / alu_tot) if alu_tot > 0 else 100.0
    return final_preds, fetch_acc, alu_acc, elapsed_ms


@torch.inference_mode()
def evaluate_rtdr_recursive(
    arm_name: str,
    model: torch.nn.Module,
    *,
    is_orbn_v2: bool,
    eval_lengths: tuple[int, ...],
    hops_list: tuple[int, ...] = (0, 1, 2, 4, 8),
    trials_short: int = 4,
    trials_long: int = 2,
    max_trace_seconds: float = 45.0,
) -> dict:
    model.eval()
    orbn_dec = (
        ORBNv2CUDAGraphDecoder(model, max_cache_levels=20, mixed=True, cache_dtype=torch.float32)
        if is_orbn_v2 else None
    )
    results = {}
    print(f'\n--- Zero-Cheating Autoregressive Recursive RTDR v3 Eval: {arm_name} ---', flush=True)
    print(
        f'{"SeqLen":>9s} | {"K=0 Ex(Nb)":>11s} | {"K=1 Ex(Nb)":>11s} | {"K=2 Ex(Nb)":>11s} | '
        f'{"K=4 Ex(Nb)":>11s} | {"K=8 Ex(Nb)":>11s} | {"Fet/ALU":>9s} | {"Lat(ms)":>8s} | {"Tok/s":>8s} | {"VRAM":>6s}',
        flush=True,
    )
    print('-' * 128, flush=True)

    too_slow = False
    for seq_len in eval_lengths:
        if too_slow:
            results[str(seq_len)] = dict(ok=False, error='SKIPPED_TOO_SLOW')
            print(f'{seq_len:9d} | {"SKIP(SLOW)":>11s}', flush=True)
            continue

        n_trials = trials_short if seq_len <= 16384 else trials_long
        per_hop = {}
        latencies = []
        all_fetch = []
        all_alu = []
        peak_vram = 0.0
        oom_hit = False
        rng = np.random.default_rng(20_000 + seq_len)

        for k_h in hops_list:
            exact_hits = 0
            nibble_hits = 0
            total_nibbles = 0
            for _ in range(n_trials):
                ids_1d, target_nibs, events = generate_rtdr_trace(seq_len, k_h, rng, num_distractors=1)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                try:
                    preds, f_acc, a_acc, dt_ms = _run_autoregressive_fetch_alu_trace(
                        model, ids_1d, events, is_orbn_v2=is_orbn_v2, orbn_dec=orbn_dec
                    )
                    peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / 1e9)
                    latencies.append(dt_ms)
                    if k_h > 0:
                        all_fetch.append(f_acc)
                        all_alu.append(a_acc)
                    matches = sum(int(p == t) for p, t in zip(preds, target_nibs))
                    nibble_hits += matches
                    total_nibbles += 8
                    if matches == 8:
                        exact_hits += 1
                    if dt_ms > max_trace_seconds * 1000.0:
                        too_slow = True
                except torch.OutOfMemoryError:
                    oom_hit = True
                    torch.cuda.empty_cache()
                    break
            if oom_hit:
                break
            per_hop[str(k_h)] = dict(
                exact_pct=round(100.0 * exact_hits / n_trials, 1),
                nibble_pct=round(100.0 * nibble_hits / max(1, total_nibbles), 1),
                trials=n_trials,
            )

        if oom_hit:
            results[str(seq_len)] = dict(ok=False, error='OOM')
            print(f'{seq_len:9d} | {"OOM":>11s} | {"OOM":>11s} | {"OOM":>11s} | {"OOM":>11s} | {"OOM":>11s} | {"OOM":>9s} | {"OOM":>8s} | {"OOM":>8s} | {"OOM":>6s}', flush=True)
            continue

        avg_ms = sum(latencies) / max(1, len(latencies))
        tps = (seq_len * 1000.0) / max(avg_ms, 1e-6)
        mf = sum(all_fetch) / max(1, len(all_fetch))
        ma = sum(all_alu) / max(1, len(all_alu))
        results[str(seq_len)] = dict(
            ok=True,
            per_hop=per_hop,
            fetch_acc_pct=round(mf, 1),
            alu_acc_pct=round(ma, 1),
            avg_latency_ms=round(avg_ms, 2),
            tok_per_sec=round(tps, 1),
            peak_vram_gb=round(peak_vram, 2),
            ms_per_hop_k8=round(avg_ms / 9.0, 2),
        )
        cols = [f'{per_hop[str(k)]["exact_pct"]:4.0f}%({per_hop[str(k)]["nibble_pct"]:4.0f}%)' for k in hops_list]
        print(
            f'{seq_len:9d} | {cols[0]:>11s} | {cols[1]:>11s} | {cols[2]:>11s} | {cols[3]:>11s} | {cols[4]:>11s} | '
            f'{mf:3.0f}%/{ma:3.0f}% | {avg_ms:8.1f} | {tps:8.0f} | {peak_vram:5.2f}G',
            flush=True,
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default=str(V2_ROOT / 'output' / 'rtdr_v4_sparse_exp_1m'))
    parser.add_argument('--lr', type=float, default=4e-4)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.cuda.set_per_process_memory_fraction(0.92, device=0)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_lengths = (4096, 16384, 65536, 262144, 524288, 1048576)

    summary = dict(config=vars(args), eval_lengths=list(eval_lengths), arms={})

    # 1. ORBN v2 (6L, d=384, H=8, d_chart=48, bspline, mass_mode='exp' + gentle log-mass sparsity)
    torch.manual_seed(args.seed)
    orbn = ORBNv2_LM.from_config(ORBNv2Config(
        vocab_size=VOCAB_SIZE, n_layers=6, d_model=384, n_charts=8, d_ff=1024,
        fine_start_level=3, spatial_basis='bspline', mass_mode='exp',
        max_level_buckets=12, checkpoint_blocks=False,
    )).to('cuda:0')
    tr_orbn = train_rtdr_model('orbn_v2_6l_sparse_exp', orbn, lr=args.lr, use_mass_reg=True, seed=args.seed)
    torch.save(orbn.state_dict(), out_dir / 'orbn_v2_6l_rtdr_v4.pt')
    mass_profile = inspect_orbn_mass_profile(orbn, seq_len=4096)
    print('\n  Learned Deposit-Mass Separation @ 4K (hex_p95 vs noise_med):', flush=True)
    for st in mass_profile['layers']:
        print(
            f'    L{st["layer"]:02d}: noise_med={st["noise_med"]:.6f}  hex_p95={st["hex_p95"]:8.2f}  '
            f'range=[{st["min"]:.6f}, {st["max"]:8.2f}]  SNR={st["snr_ratio"]:12.1f}x',
            flush=True,
        )
    ev_orbn = evaluate_rtdr_recursive('orbn_v2_6l_sparse_exp', orbn, is_orbn_v2=True, eval_lengths=eval_lengths)
    summary['arms']['orbn_v2_6l_sparse_exp'] = dict(train=tr_orbn, mass_profile=mass_profile, eval=ev_orbn)
    del orbn
    gc.collect()
    torch.cuda.empty_cache()

    # 2. ModernGPT (6L, d=384, h=8, d_head=48, SwiGLU+RMSNorm+RoPE 10M FlashAttn-2)
    torch.manual_seed(args.seed)
    gpt = ModernGPT_LM(
        vocab_size=VOCAB_SIZE, n_layers=6, d_model=384, n_heads=8, d_ff=1024,
        rope_theta=10_000_000.0, checkpoint_blocks=False,
    ).to('cuda:0')
    tr_gpt = train_rtdr_model('modern_gpt_6l_rope10m', gpt, lr=args.lr, use_mass_reg=False, seed=args.seed)
    torch.save(gpt.state_dict(), out_dir / 'modern_gpt_6l_rtdr_v4.pt')
    ev_gpt = evaluate_rtdr_recursive('modern_gpt_6l_rope10m', gpt, is_orbn_v2=False, eval_lengths=eval_lengths)
    summary['arms']['modern_gpt_6l_rope10m'] = dict(train=tr_gpt, eval=ev_gpt)
    del gpt
    gc.collect()
    torch.cuda.empty_cache()

    out_json = out_dir / 'summary.json'
    out_json.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'\nSaved RTDR v4 Fixed-Curriculum + Log-Mass Sparsity 4K -> 1M benchmark -> {out_json}', flush=True)


if __name__ == '__main__':
    main()
