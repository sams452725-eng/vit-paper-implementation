"""Attention Rollout (Abnar & Zuidema, 2020) for ViT interpretability."""
from __future__ import annotations

import torch


def attention_rollout(attentions: list[torch.Tensor], discard_ratio: float = 0.0) -> torch.Tensor:
    """Aggregate attention across layers.

    Args:
        attentions: list of (B, H, N, N) tensors.
        discard_ratio: fraction of lowest attention values to zero out.

    Returns:
        (B, N-1) relevance of each patch for the [CLS] token.
    """
    b, _, n, _ = attentions[0].shape
    result = torch.eye(n, device=attentions[0].device).unsqueeze(0).repeat(b, 1, 1)
    for attn in attentions:
        fused = attn.mean(dim=1)  # head-average
        if discard_ratio > 0:
            flat = fused.view(b, -1)
            k = int(flat.shape[-1] * discard_ratio)
            if k > 0:
                idx = flat.topk(k, dim=-1, largest=False).indices
                flat.scatter_(1, idx, 0.0)
        fused = fused + torch.eye(n, device=fused.device)  # residual connection
        fused = fused / fused.sum(dim=-1, keepdim=True)
        result = fused @ result
    mask = result[:, 0, 1:]
    return mask / mask.amax(dim=-1, keepdim=True).clamp_min(1e-8)
