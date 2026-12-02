#!/usr/bin/env python3
"""Bandung full constructed test wall-clock benchmark (structure × chunk × batch).

Accuracy is irrelevant: random-init (or optional short-train) checkpoints only.
Does not touch climb jobs — run with a single idle GPU (e.g. CUDA_VISIBLE_DEVICES=3).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tsmoe.engine import (  # noqa: E402
    Cache,
    _format_hms,
    _write_epoch_timings,
    evaluate,
    model_config_from_checkpoint,
    replay_train_tables,
    select_device,
    train_end_count_tables,
)
from tsmoe.model import ModelConfig  # noqa: E402
from tsmoe.prepare import dump_json  # noqa: E402
from tsmoe.resource_monitor import ResourceMonitor  # noqa: E402

JST = timezone(timedelta(hours=9))
DEFAULT_CACHE = ROOT / "runs" / "bandung" / "cache_tgt_all_eval_last_L128"
CKPT_DIR = ROOT / "results" / "bandung" / "speedbench_ckpts"
OUT_MD = ROOT / "results" / "bandung" / "full_test_speed_benchmark.md"
OUT_JSON = ROOT / "results" / "bandung" / "full_test_speed_benchmark.json"

CHUNKS = (128, 512, 1024)
BATCHES = (32, 64)

# Named structure presets (random weights; full-pool test only).
STRUCT_PRESETS: dict[str, dict] = {
  # Reference TS-MoE (full encode + MoE score; causal tables on).
    "tsmoe_lcf_bias": dict(
        dim=128,
        heads=4,
        layers=2,
        transition_attn="bias",
        session_summary="off",
        candidate_context="on",
        candidate_context_time="off",
        causal_counts=True,
        eval_debug_scorer="off",
    ),
    "tsmoe_lcf_gate": dict(
        dim=128,
        heads=4,
        layers=2,
        transition_attn="gate",
        session_summary="off",
        candidate_context="on",
        causal_counts=True,
        eval_debug_scorer="off",
    ),
    # Debug: mean-pool history → dot POI (no attention / MoE).
    "dbg_mean_pool_dot": dict(
        dim=128,
        heads=4,
        layers=2,
        causal_counts=False,
        eval_debug_scorer="mean_pool_dot",
    ),
    # Debug: user_emb · poi_emb.
    "dbg_user_poi_dot": dict(
        dim=128,
        heads=4,
        layers=2,
        causal_counts=False,
        user_id_emb="on",
        eval_debug_scorer="user_poi_dot",
    ),
}


def _base_cfg() -> ModelConfig:
    return ModelConfig(
        causal_counts=True,
        router_mode="hard_prior",
        candidate_context="on",
    )


def build_ckpt(cache: Cache, device: torch.device, preset: dict, seed: int) -> Path:
    """Random-init checkpoint per structure preset (skipped if file exists)."""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    label = preset.get("_label", "unknown")
    path = CKPT_DIR / f"rand_{label}_s{seed}.pt"
    if path.is_file():
        return path
    torch.manual_seed(seed)
    cfg = replace(_base_cfg(), **{k: v for k, v in preset.items() if not k.startswith("_")})
    model = cache.model(cfg).to(device)
    training = cache.split("train")
    tables = replay_train_tables(cache, cfg, training) if cfg.causal_counts else None
    payload = dict(
        cache_id=cache.id,
        config=asdict(cfg),
        weights=model.state_dict(),
        count_tables=tables.state_dict() if tables is not None else None,
        epoch=0,
        notes="speedbench random init",
    )
    torch.save(payload, path)
    print(f"wrote init ckpt {path} struct={label}", flush=True)
    return path


def load_for_eval(cache: Cache, ckpt_path: Path, device: torch.device):
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = model_config_from_checkpoint(checkpoint["config"])
    model = cache.model(cfg).to(device)
    model.load_state_dict(checkpoint["weights"])
    table = cache.table("final", device)
    return model.eval(), table, checkpoint, cfg


def run_one(
    cache: Cache,
    model,
    table,
    checkpoint,
    cfg: ModelConfig,
    *,
    chunk: int,
    eval_bs: int,
    out_dir: Path,
) -> dict:
    training = cache.split("train")
    category_frequency = Counter(training["C"].tolist())
    data = cache.split("test")
    count_tables = train_end_count_tables(cache, cfg, checkpoint, training)

    out_dir.mkdir(parents=True, exist_ok=True)
    mon = ResourceMonitor(interval_s=5.0).start()
    t0 = time.perf_counter()
    # Full constructed pool: no final_negatives / no spatial top-M on test.
    metrics = evaluate(
        model,
        table,
        data,
        cache,
        eval_bs,
        chunk,
        category_frequency,
        desc=f"speedbench {out_dir.name}",
        count_tables=count_tables,
        final_negatives=0,
        final_candidates=0,
        candidate_spatial_prior="off",
        candidate_prior_top_m=0,
        history_max_length=128,
    )
    test_s = time.perf_counter() - t0
    resource_stats = mon.stop()

    timing = {
        "test_s": round(test_s, 3),
        "test_hms": _format_hms(test_s),
        "pool": "full_constructed",
    }
    final_test = dict(timing)
    _write_epoch_timings(out_dir, [], final_test=final_test)
    dump_json(resource_stats, out_dir / "resource_stats.json")
    dump_json(
        {
            "timing": timing,
            "resource_stats": resource_stats,
            "known_acc1": float(metrics.get("known_only", {}).get("Acc@1", 0.0)),
            "chunk": chunk,
            "eval_batch_size": eval_bs,
        },
        out_dir / "speedbench_summary.json",
    )
    row = {
        "struct": out_dir.parts[-2].replace("struct_", ""),
        "eval_debug_scorer": getattr(cfg, "eval_debug_scorer", "off"),
        "transition_attn": cfg.transition_attn,
        "dim": cfg.dim,
        "session_summary": cfg.session_summary,
        "chunk": chunk,
        "eval_batch_size": eval_bs,
        "test_hms": timing["test_hms"],
        "test_s": timing["test_s"],
        "peak_gpu_mem_mib": resource_stats.get("peak_gpu_mem_mib"),
        "peak_rss_mib": resource_stats.get("peak_rss_mib"),
        "out_dir": str(out_dir.relative_to(ROOT)),
    }
    return row


def write_reports(rows: list[dict], *, status: str) -> None:
    now = datetime.now(JST).strftime("%Y-%m-%d %H:%M JST")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    dump_json({"status": status, "updated": now, "rows": rows}, OUT_JSON)

    lines = [
        "# Bandung full constructed test — speed benchmark",
        "",
        f"**Cache:** `{DEFAULT_CACHE.relative_to(ROOT)}`",
        f"**Checkpoints:** random init under `results/bandung/speedbench_ckpts/`",
        f"**Status:** {status}",
        f"**Updated:** {now}",
        "",
        "Goal: wall-clock of **full constructed** test split (Acc irrelevant).",
        "",
        "| struct | debug_scorer | attn | dim | chunk | eval_batch | test_hms | test_s | peak_gpu_MiB |",
        "| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['struct']} | {r.get('eval_debug_scorer', 'off')} | {r['transition_attn']} | {r['dim']} | "
            f"{r['chunk']} | {r['eval_batch_size']} | {r['test_hms']} | {r['test_s']} | "
            f"{r.get('peak_gpu_mem_mib', '—')} |"
        )
    if rows:
        best = min(rows, key=lambda x: x["test_s"])
        lines.extend(
            [
                "",
                f"**Fastest so far:** `{best['struct']}` chunk={best['chunk']} "
                f"batch={best['eval_batch_size']} → **{best['test_hms']}**",
            ]
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if rows:
        _write_zh_summary(rows, partial=status != "done")
    print(f"Wrote {OUT_MD}", flush=True)


def existing_rows() -> list[dict]:
    if not OUT_JSON.is_file():
        return []
    try:
        blob = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        return list(blob.get("rows") or [])
    except json.JSONDecodeError:
        return []


def row_key(r: dict) -> tuple:
    return (r["struct"], r["chunk"], r["eval_batch_size"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--structs",
        default=",".join(STRUCT_PRESETS),
        help="comma preset names",
    )
    ap.add_argument("--chunks", default=",".join(map(str, CHUNKS)))
    ap.add_argument("--batches", default=",".join(map(str, BATCHES)))
    args = ap.parse_args()

    structs = [s.strip() for s in args.structs.split(",") if s.strip()]
    chunks = [int(x) for x in args.chunks.split(",")]
    batches = [int(x) for x in args.batches.split(",")]

    cache = Cache(str(args.cache))
    device = select_device(args.device)
    rows = existing_rows()
    done = {row_key(r) for r in rows}

    write_reports(rows, status="running")

    for name in structs:
        if name not in STRUCT_PRESETS:
            raise SystemExit(f"unknown struct preset: {name}")
        preset = dict(STRUCT_PRESETS[name])
        preset["_label"] = name
        ckpt = build_ckpt(cache, device, preset, args.seed)
        model, table, checkpoint, cfg = load_for_eval(cache, ckpt, device)
        for chunk in chunks:
            for eval_bs in batches:
                key = (name, chunk, eval_bs)
                if key in done:
                    print(f"skip {key}", flush=True)
                    continue
                out_dir = ROOT / "results" / "bandung" / f"speedbench_struct_{name}" / f"c{chunk}_bs{eval_bs}"
                print(f"=== RUN {name} chunk={chunk} bs={eval_bs} ===", flush=True)
                row = run_one(
                    cache, model, table, checkpoint, cfg,
                    chunk=chunk, eval_bs=eval_bs, out_dir=out_dir,
                )
                rows.append(row)
                done.add(key)
                write_reports(rows, status="running")
                # free GPU cache between runs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    write_reports(rows, status="done")
    _write_zh_summary(rows)


def _write_zh_summary(rows: list[dict], *, partial: bool = False) -> None:
    path = ROOT / "results" / "bandung" / "full_test_speed_summary_zh.md"
    if not rows:
        return
    note = "（进行中，非最终）" if partial else ""
    best = min(rows, key=lambda x: x["test_s"])
    by_chunk: dict[int, list] = {}
    for r in rows:
        by_chunk.setdefault(r["chunk"], []).append(r)
    lines = [
        f"# Bandung 全构造 test 墙钟（中文摘要）{note}",
        "",
        f"条目数：{len(rows)}；当前最快：**{best['test_hms']}**（{best['struct']}，chunk={best['chunk']}，batch={best['eval_batch_size']}）。",
        "",
        "## 推荐（仅看速度）",
        f"- 优先 **chunk≥512**、**eval_batch_size=64**（显存够时）；本表最快行见上。",
        "- **TS-MoE 全路径**：看 `tsmoe_lcf_*` 行；",
        "- **无注意力序列均值×POI**：`dbg_mean_pool_dot`；",
        "- **user×POI 点积**：`dbg_user_poi_dot`（需 user_id_emb）。",
        "- debug 行 Acc 无意义，只比 test_hms。",
        "",
        "## 各组 test_hms",
        "",
    ]
    for struct in sorted({r["struct"] for r in rows}):
        lines.append(f"### {struct}")
        for r in sorted(
            [x for x in rows if x["struct"] == struct],
            key=lambda x: (x["chunk"], x["eval_batch_size"]),
        ):
            lines.append(
                f"- chunk={r['chunk']} batch={r['eval_batch_size']} → **{r['test_hms']}** "
                f"(GPU峰值 {r.get('peak_gpu_mem_mib', '?')} MiB)"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()