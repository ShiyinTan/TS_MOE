"""Fast scoring paths for full-test wall-clock / large-city structure options.

``mean_pool_dot``: masked mean of history P-embeddings (no Transformer / cross-attn)
× candidate POI embeddings.

``user_poi_dot``: learned user embedding · POI embedding per candidate
(requires ``user_id_emb=on``).

Used as:
- ``ModelConfig.score_path`` — train + eval (Acc meaningful for that architecture)
- ``ModelConfig.eval_debug_scorer`` — eval-only override (wall-clock benches)
"""
from __future__ import annotations

import torch

from .counts import user_id_of

FAST_SCORE_MODES = frozenset({"mean_pool_dot", "user_poi_dot"})
# Back-compat alias used by older call sites / docs.
DEBUG_MODES = FAST_SCORE_MODES


def debug_scorer_active(cfg) -> bool:
    """True when evaluate should use a fast scorer (score_path or eval_debug)."""
    return resolve_fast_score_mode(cfg) is not None


def resolve_fast_score_mode(cfg) -> str | None:
    """Prefer eval_debug_scorer override; else score_path when not moe/off."""
    debug = str(getattr(cfg, "eval_debug_scorer", "off") or "off").lower()
    if debug in FAST_SCORE_MODES:
        return debug
    path = str(getattr(cfg, "score_path", "moe") or "moe").lower()
    if path in FAST_SCORE_MODES:
        return path
    return None


def user_row_tokens(data, sample_indices, user_vocab: dict[str, int], device) -> torch.Tensor:
    """Map batch sample indices → ``user_emb`` token ids (UNK=1, known=row+2)."""
    rows = []
    for i in sample_indices.tolist():
        uid = user_id_of(data, int(i))
        row = user_vocab.get(uid)
        rows.append(0 if row is None else int(row) + 2)
    return torch.tensor(rows, dtype=torch.long, device=device)


def history_mean_pool(model, history, valid, count_ctx=None) -> torch.Tensor:
    """Compress history to [B,D] without self-attention (masked mean of P projections)."""
    projected = model._project_history(history, count_ctx)
    x = projected["P"]
    mask = valid.unsqueeze(-1).to(dtype=x.dtype)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return (x * mask).sum(dim=1) / denom


def _dot_scores_poi(model, query: torch.Tensor, rows: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """query [B,D] · POI emb rows [B,M] → [B,M]."""
    safe = rows.masked_fill(~mask, -1) + 2
    cand = model.projections["P"](safe)
    return (query.unsqueeze(1) * cand).sum(-1)


def score_fast(
    model,
    history,
    valid,
    rows: torch.Tensor,
    mask: torch.Tensor,
    *,
    mode: str,
    user_tokens: torch.Tensor | None = None,
    query: torch.Tensor | None = None,
) -> torch.Tensor:
    """Trainable fast score (no ``inference_mode``). Optional precomputed ``query``."""
    mode = str(mode).lower()
    if mode == "mean_pool_dot":
        q = history_mean_pool(model, history, valid, count_ctx=None) if query is None else query
        return _dot_scores_poi(model, q, rows, mask)
    if mode == "user_poi_dot":
        if query is not None:
            q = query
        else:
            if user_tokens is None:
                raise ValueError("user_poi_dot requires user_tokens")
            if getattr(model, "n_users", 0) < 1:
                raise ValueError("user_poi_dot requires user_id_emb=on (n_users>0)")
            q = model.user_emb(user_tokens)
        return _dot_scores_poi(model, q, rows, mask)
    raise ValueError(f"unknown fast score mode: {mode}")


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
    query: torch.Tensor | None = None,
) -> torch.Tensor:
    """Eval-only wrapper (kept for tests / benches)."""
    return score_fast(
        model, history, valid, rows, mask,
        mode=mode, user_tokens=user_tokens, query=query,
    )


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
    """Same contract as ``score_pools`` but skips SURD / MoE scoring.

    Query (mean-pool or user emb) is computed **once** per batch; candidates
    stay on-device until the final CPU handoff (matches ``score_pools``).
    """
    width = max(int(pool.numel()) for pool in pools)
    device = valid.device
    rows = torch.zeros(len(pools), width, dtype=torch.long, device=device)
    mask = torch.zeros(len(pools), width, dtype=torch.bool, device=device)
    for i, pool in enumerate(pools):
        n = int(pool.numel())
        rows[i, :n] = pool.to(device)
        mask[i, :n] = True
    user_tok = None
    query = None
    mode = str(mode).lower()
    if mode == "user_poi_dot":
        if not user_vocab:
            raise ValueError("user_vocab required for user_poi_dot")
        user_tok = user_row_tokens(data, batch_indices, user_vocab, device)
        if getattr(model, "n_users", 0) < 1:
            raise ValueError("user_poi_dot requires user_id_emb=on (n_users>0)")
        query = model.user_emb(user_tok)
    elif mode == "mean_pool_dot":
        query = history_mean_pool(model, history, valid, count_ctx=None)
    temp = float(score_temperature or 1.0)
    parts = []
    for start in range(0, width, chunk):
        from .engine import check_interrupt

        check_interrupt()
        end = min(width, start + chunk)
        sl = slice(start, end)
        chunk_rows, chunk_mask = rows[:, sl], mask[:, sl]
        part = score_fast(
            model, history, valid, chunk_rows, chunk_mask,
            mode=mode, user_tokens=user_tok, query=query,
        )
        if abs(temp - 1.0) > 1e-12:
            part = part / temp
        part = part.masked_fill(~chunk_mask, float("-inf"))
        parts.append(part)
    scores = torch.cat(parts, 1)
    return scores.cpu(), rows.cpu(), mask.cpu()
