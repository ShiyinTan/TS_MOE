"""Drop per-run packer stdout logs after results land on disk (not while running).

Packers write ``runs/packer_logs/<city>_<tag>.log``. Once the train process has
exited and ``results/<city>/<tag>/`` has ``history.json`` plus final
``eval_test/metrics.json``, the packer may delete the log on its next tick.
Failed / in-flight runs keep their logs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Iterable


def packer_log_path(log_dir: Path, city: str, tag: str) -> Path:
    return log_dir / f"{city}_{tag}.log"


def _pid_still_running(pid_dir: Path, city: str, tag: str) -> bool:
    pf = pid_dir / f"{city}_{tag}.pid"
    if not pf.is_file():
        return False
    raw = pf.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return False
    try:
        pid = int(raw)
    except ValueError:
        return False
    if not Path(f"/proc/{pid}").exists():
        return False
    try:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="ignore")
    except OSError:
        return False
    try:
        state = open(f"/proc/{pid}/stat").read().split()[2]
    except (OSError, IndexError):
        state = ""
    if state == "Z":
        return False
    return tag in cmd


def results_persisted(root: Path, city: str, tag: str) -> bool:
    """True only when train outputs are on disk (post-final eval, not mid-epoch)."""
    run_dir = root / "results" / city / tag
    hist = run_dir / "history.json"
    metrics = run_dir / "eval_test" / "metrics.json"
    if not hist.is_file() or not metrics.is_file():
        return False
    # Non-empty, parseable JSON — avoids deleting while a partial write is in flight.
    try:
        hb = json.loads(hist.read_text(encoding="utf-8"))
        mb = json.loads(metrics.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    if not hb or not isinstance(mb, dict):
        return False
    if "epochs" not in hb and "epoch" not in hb:
        # history.json always carries epoch table when train finished cleanly
        return False
    if "known_only" not in mb and "all_targets" not in mb:
        return False
    return True


def prune_packer_logs(
    city: str,
    root: Path,
    log_dir: Path,
    pid_dir: Path,
    tags: Iterable[str],
    *,
    is_running: Callable[[str], bool],
    also_scan_orphans: bool = True,
    require_results: bool = True,
) -> list[str]:
    """Delete logs for finished tags; never touch still-running jobs.

    Order: (1) not running by scan + (2) pid dead + (3) if ``require_results``,
    ``results_persisted`` must hold (default packer tick). One-shot janitors may
    set ``require_results=False`` to drop dead jobs that never wrote metrics.
    """
    removed: list[str] = []
    seen: set[str] = set()
    candidates = list(tags)
    if also_scan_orphans and log_dir.is_dir():
        prefix = f"{city}_"
        for path in log_dir.glob(f"{prefix}*.log"):
            tag = path.name[len(prefix) : -4]
            if tag and tag not in seen:
                candidates.append(tag)
    for tag in candidates:
        if tag in seen:
            continue
        seen.add(tag)
        if is_running(tag) or _pid_still_running(pid_dir, city, tag):
            continue
        if require_results and not results_persisted(root, city, tag):
            continue
        log_path = packer_log_path(log_dir, city, tag)
        if log_path.is_file():
            try:
                log_path.unlink()
                removed.append(tag)
            except OSError:
                continue
        pf = pid_dir / f"{city}_{tag}.pid"
        if pf.is_file():
            try:
                pf.unlink()
            except OSError:
                pass
    if removed:
        print(f"packer_log_prune {city} removed={removed}", flush=True)
    return removed