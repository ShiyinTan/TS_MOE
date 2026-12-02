#!/usr/bin/env python3
"""Cheap CPU micro-bench: score_pools + mean_pool_dot (no city cache / no GPU).

Safe under STOP. Relative timings only.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tsmoe.data import L_DIM, T_DIM  # noqa: E402
from tsmoe.eval_debug_scorers import score_pools_debug  # noqa: E402
from tsmoe.engine import score_pools  # noqa: E402
from tsmoe.model import ModelConfig, TSMoE  # noqa: E402


class _StubTable:
    def __init__(self, n_pois: int, device: torch.device):
        self.routing_prior = torch.zeros(n_pois, 26, device=device)
        self.routing_prior[:, 0] = 1.0
        self.confidence = torch.ones(n_pois, device=device)
        self.target_count = torch.ones(n_pois, dtype=torch.long, device=device)
        self.global_prior = self.routing_prior[0].clone()

    def __call__(self, rows: torch.Tensor):
        safe = rows.clamp_min(0)
        unknown = rows < 0
        prior = self.routing_prior[safe]
        conf = self.confidence[safe]
        prior = torch.where(unknown[..., None], self.global_prior, prior)
        conf = torch.where(unknown, torch.zeros_like(conf), conf)
        return prior, conf

    def specific(self, rows: torch.Tensor):
        return torch.zeros(*rows.shape, 15, device=rows.device)


def main() -> None:
    device = torch.device("cpu")
    torch.manual_seed(0)
    n_pois, batch, width, chunk = 800, 4, 256, 64
    cfg = ModelConfig(dim=32, heads=4, layers=1, candidate_context="off", causal_counts=False)
    model = TSMoE(n_pois, 8, 16, cfg).to(device).eval()
    table = _StubTable(n_pois, device)
    history = {
        "P": torch.randint(2, n_pois + 2, (batch, 8)),
        "C": torch.randint(2, 10, (batch, 8)),
        "T": torch.zeros(batch, 8, T_DIM),
        "L": torch.zeros(batch, 8, L_DIM),
    }
    valid = torch.ones(batch, 8, dtype=torch.bool)
    pools = [torch.randperm(n_pois)[:width] for _ in range(batch)]
    encoded = model.encode(history, valid, None)

    t0 = time.perf_counter()
    scores, _, _ = score_pools(model, table, encoded, valid, pools, chunk)
    moe_s = time.perf_counter() - t0

    cfg_mp = ModelConfig(
        dim=32, heads=4, layers=1, candidate_context="off", causal_counts=False,
        score_path="mean_pool_dot", eval_debug_scorer="mean_pool_dot",
    )
    model_mp = TSMoE(n_pois, 8, 16, cfg_mp).to(device).eval()
    t1 = time.perf_counter()
    scores_d, _, _ = score_pools_debug(
        model_mp, history, valid, pools, chunk,
        mode="mean_pool_dot", data={},
        batch_indices=torch.arange(batch), user_vocab=None,
    )
    mp_s = time.perf_counter() - t1

    print(f"moe_score_pools_s={moe_s:.4f} shape={tuple(scores.shape)}")
    print(f"mean_pool_dot_s={mp_s:.4f} shape={tuple(scores_d.shape)}")
    print(f"speedup_vs_moe≈{moe_s / max(mp_s, 1e-9):.2f}x (CPU synth; relative only)")


if __name__ == "__main__":
    main()
