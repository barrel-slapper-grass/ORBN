"""Self-contained sequence-packing and causal next-token masking helpers."""
from __future__ import annotations

import torch


def _normalize_mask(ids: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
    if attention_mask is None:
        return torch.ones_like(ids, dtype=torch.bool)
    if attention_mask.shape != ids.shape:
        raise ValueError('attention_mask must match input_ids shape')
    return attention_mask.to(device=ids.device, dtype=torch.bool)


def packed_sequence_groups(ids: torch.Tensor, sequence_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Assign globally unique nonnegative document IDs across batch rows and packed segments."""
    rows = (
        torch.zeros_like(ids)
        if ids.ndim == 1
        else torch.arange(len(ids), device=ids.device, dtype=torch.long)[:, None].expand_as(ids)
    )
    if sequence_ids is None:
        return rows
    if sequence_ids.shape != ids.shape or sequence_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError('sequence_ids must be an integer tensor matching input_ids')
    seq = sequence_ids.to(device=ids.device, dtype=torch.long)
    _, inverse = torch.unique(torch.stack((rows.reshape(-1), seq.reshape(-1)), dim=-1), dim=0, return_inverse=True)
    return inverse.reshape_as(ids)


def prediction_mask(
    ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    sequence_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Boolean mask of valid adjacent next-token prediction pairs within the same document."""
    mask = _normalize_mask(ids, attention_mask)
    groups = packed_sequence_groups(ids, sequence_ids)
    return mask[..., :-1] & mask[..., 1:] & (groups[..., :-1] == groups[..., 1:])
