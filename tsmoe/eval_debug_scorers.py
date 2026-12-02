"""Eval-only fast scoring paths for full-test wall-clock experiments (#bandung speed).

``mean_pool_dot``: masked mean of history P-embeddings (no Transformer / cross-attn)
× candidate POI embeddings.

``user_poi_dot``: learned user embedding · POI embedding per candidate
(requires ``user_id_emb=on``).
"""
from __future__ import annotations

import torch

from .counts import user_id_of

DEBUG_MODES = frozenset({"mean_pool_dot", "user_poi_dot"})


def debug_scorer_active(cfg) -> bool:
    mode = str(getattr(cfg, "eval_debug_scorer", "off") or "off").lower()
    return mode in DEBUG_MODES


def user_row_tokens(data, sample_indices, user_vocab: dict[str, int], device) -> torch.Tensor:
    """Map batch sample indices → ``user_emb`` token ids (UNK=1, known=row+2)."""
    rows = []
    for i in sample_indices.tolist():
        uid = user_id_of(data, int(i))
        row = user_vocab.get(uid)
        rows.append(0 if row is None else int(row) + 2)
    return torch.tensor(rows, dtype=torch.long, device=device)


@torch.inference_mode()
def history_mean_pool(model, history, valid, count_ctx=None) -> torch.Tensor:
    """Compress history to [B,D] without self-attention (masked mean of P projections)."""
    projected = model._project_history(history, count_ctx)
    x = projected["P"]
    mask = valid.unsqueeze(-1).to(dtype=x.dtype)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return (x * mask).sum(dim=1) / denom


@torch.inference_mode()
def _dot_scores_poi(model, query: torch.Tensor, rows: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """query [B,D] · POI emb rows [B,M] → [B,M]."""
    safe = rows.masked_fill(~mask, -1) + 2
    cand = model.projections["P"](safe)
    return (query.unsqueeze(1) * cand).sum(-1)


@torch.inference_mode()
def score_chunk_debug(
    model,
    history,
    valid,
    rows: torch.Tensor,
    mask: torch.Tensor,
    *,
    mode: str,
    user_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    mode = str(mode).lower()
    if mode == "mean_pool_dot":
        q = history_mean_pool(model, history, valid, count_ctx=None)
        return _dot_scores_poi(model, q, rows, mask)
    if mode == "user_poi_dot":
        if user_tokens is None:
            raise ValueError("user_poi_dot requires user_tokens")
        if getattr(model, "n_users", 0) < 1:
            raise ValueError("user_poi_dot requires user_id_emb=on (n_users>0)")
        u = model.user_emb(user_tokens)
        return _dot_scores_poi(model, u, rows, mask)
    raise ValueError(f"unknown eval_debug_scorer: {mode}")


@torch.inference_mode()
def score_pools_debug(
    model,
    history,
    valid,
    pools,
    chunk: int,
    *,
    mode: str,
    data,
    batch_indices: torch.Tensor,
    user_vocab: dict[str, int] | None,
    score_temperature: float = 1.0,
):
    """Same contract as ``score_pools`` but skips SURD / MoE scoring."""
    width = max(int(pool.numel()) for pool in pools)
    device = valid.device
    rows = torch.zeros(len(pools), width, dtype=torch.long, device=device)
    mask = torch.zeros(len(pools), width, dtype=torch.bool, device=device)
    for i, pool in enumerate(pools):
        n = int(pool.numel())
        rows[i, :n] = pool.to(device)
        mask[i, :n] = True
    user_tok = None
    if mode == "user_poi_dot":
        if not user_vocab:
            raise ValueError("user_vocab required for user_poi_dot")
        user_tok = user_row_tokens(data, batch_indices, user_vocab, device)
    temp = float(score_temperature or 1.0)
    parts = []
    for start in range(0, width, chunk):
        from .engine import check_interrupt

        check_interrupt()
        end = min(width, start + chunk)
        sl = slice(start, end)
        chunk_rows, chunk_mask = rows[:, sl], mask[:, sl]
        part = score_chunk_debug(
            model, history, valid, chunk_rows, chunk_mask,
            mode=mode, user_tokens=user_tok,
        ).cpu()
        if abs(temp - 1.0) > 1e-12:
            part = part / temp
        part = part.masked_fill(~chunk_mask.cpu(), float("-inf"))
        parts.append(part)
    scores = torch.cat(parts, 1)
    return scores, rows.cpu(), mask.cpu()