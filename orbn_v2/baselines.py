"""Self-contained Llama-style SwiGLU + RMSNorm + RoPE FlashAttention-2 GPT baseline."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .masking import packed_sequence_groups, prediction_mask
from .model import RMSNorm, SwiGLUFFN


def _rope_cos_sin(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    *,
    theta: float = 500_000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    orig_dtype = x.dtype
    y1 = x1.float() * cos - x2.float() * sin
    y2 = x1.float() * sin + x2.float() * cos
    return torch.cat((y1, y2), dim=-1).to(orig_dtype)


class ModernGPTBlock(nn.Module):
    def __init__(self, d_model: int = 384, n_heads: int = 6, d_ff: int = 1024):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError('d_model must be divisible by n_heads')
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, s, d)
        x = x + self.proj(attn)
        x = x + self.ffn(self.norm2(x))
        return x


class ModernGPT_LM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 50257,
        *,
        n_layers: int = 4,
        d_model: int = 384,
        n_heads: int = 6,
        d_ff: int = 1024,
        rope_theta: float = 500_000.0,
        checkpoint_blocks: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.rope_theta = rope_theta
        self.checkpoint_blocks = checkpoint_blocks

        self.embedding = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embedding.weight, std=d_model ** -0.5)
        self.blocks = nn.ModuleList([ModernGPTBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

        scale = (2.0 * n_layers) ** -0.5
        with torch.no_grad():
            for blk in self.blocks:
                blk.proj.weight.mul_(scale)
                blk.ffn.w3.weight.mul_(scale)

    def _forward_single_segment(self, seg_ids: torch.Tensor, *, mixed: bool = True) -> torch.Tensor:
        s = seg_ids.shape[1]
        cos, sin = _rope_cos_sin(s, self.d_model // self.n_heads, seg_ids.device, theta=self.rope_theta)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed and seg_ids.is_cuda):
            x = self.embedding(seg_ids)
            for blk in self.blocks:
                if self.checkpoint_blocks and self.training and torch.is_grad_enabled():
                    x = checkpoint(blk, x, cos, sin, use_reentrant=False)
                else:
                    x = blk(x, cos, sin)
            x = self.norm_f(x)
        return x

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        sequence_ids: torch.Tensor | None = None,
        *,
        mixed: bool = True,
    ) -> torch.Tensor:
        if input_ids.ndim == 1:
            input_ids = input_ids[None]
            if attention_mask is not None:
                attention_mask = attention_mask[None]
            if sequence_ids is not None:
                sequence_ids = sequence_ids[None]
        b, s = input_ids.shape
        all_valid = attention_mask is None or bool(attention_mask.all().item())
        single_doc = sequence_ids is None or bool((sequence_ids[:, :1] == sequence_ids).all().item())
        if all_valid and single_doc:
            return self._forward_single_segment(input_ids, mixed=mixed)

        mask = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        groups = packed_sequence_groups(input_ids, sequence_ids)
        out_rows = []
        for row in range(b):
            row_ids, row_mask, row_grp = input_ids[row], mask[row], groups[row]
            change = torch.ones(s, device=input_ids.device, dtype=torch.bool)
            if s > 1:
                change[1:] = (row_grp[1:] != row_grp[:-1]) | (row_mask[1:] != row_mask[:-1])
            starts = change.nonzero(as_tuple=False).squeeze(-1).tolist()
            starts.append(s)
            segs = []
            for a, c in zip(starts[:-1], starts[1:]):
                if bool(row_mask[a].item()):
                    segs.append(self._forward_single_segment(row_ids[a:c][None], mixed=mixed)[0])
                else:
                    dt = torch.bfloat16 if (mixed and input_ids.is_cuda) else torch.float32
                    segs.append(torch.zeros((c - a, self.d_model), device=input_ids.device, dtype=dt))
            out_rows.append(torch.cat(segs, dim=0))
        return torch.stack(out_rows, dim=0)

    def chunked_nll(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        sequence_ids: torch.Tensor | None = None,
        *,
        mixed: bool = True,
        ce_chunk_size: int = 256,
    ) -> tuple[torch.Tensor, dict]:
        if input_ids.ndim == 1:
            input_ids = input_ids[None]
            if attention_mask is not None:
                attention_mask = attention_mask[None]
            if sequence_ids is not None:
                sequence_ids = sequence_ids[None]
        mask = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        adjacent = prediction_mask(input_ids, mask, sequence_ids)
        positions = torch.arange(input_ids.numel(), device=input_ids.device).reshape_as(input_ids)
        queries = positions[..., :-1][adjacent]
        targets = input_ids[..., 1:][adjacent]
        if not len(queries):
            raise ValueError('batch has no valid next-token targets')
        hidden = self.forward_hidden(input_ids, attention_mask=mask, sequence_ids=sequence_ids, mixed=mixed)
        flat_h = hidden.reshape(-1, self.d_model)
        parts = []
        for start in range(0, len(queries), ce_chunk_size):
            q = queries[start:start + ce_chunk_size]
            t = targets[start:start + ce_chunk_size]

            def _ce(h_slice, t_slice):
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed and h_slice.is_cuda):
                    logits = self.lm_head(h_slice)
                return F.cross_entropy(logits.float(), t_slice, reduction='mean')

            val = (
                checkpoint(_ce, flat_h[q], t, use_reentrant=False)
                if (self.training and torch.is_grad_enabled())
                else _ce(flat_h[q], t)
            )
            parts.append(val * len(q))
        nll = torch.stack(parts).sum() / len(queries)
        return nll, dict(loss=nll.detach(), nll=nll.detach(), targets=len(queries))
