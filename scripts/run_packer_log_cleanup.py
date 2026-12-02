#!/usr/bin/env python3
"""One-shot prune of ``runs/packer_logs`` across all config cities."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from gpu_pack_limits import scan_gpus  # noqa: E402
from packer_log_cleanup import (  # noqa: E402
    _pid_still_running,
    prune_packer_logs,
)


def known_cities(root: Path) -> list[str]:
    cfg = root / "configs"
    cities = sorted(
        p.name for p in cfg.iterdir() if p.is_dir() and not p.name.startswith("_")
    )
    order = ROOT / "scripts" / "data" / "city_climb_order.json"
    if order.is_file():
        try:
            blob = json.loads(order.read_text(encoding="utf-8"))
            for row in blob.get("cities") or []:
                c = str(row.get("city") or "").strip()
                if c and c not in cities:
                    cities.append(c)
        except json.JSONDecodeError:
            pass
    return cities


def parse_train_log(name: str, cities: list[str]) -> tuple[str, str] | None:
    if not name.endswith(".log"):
        return None
    stem = name[:-4]
    for city in sorted(cities, key=len, reverse=True):
        pref = f"{city}_"
        if stem.startswith(pref):
            return city, stem[len(pref) :]
    return None


def running(city: str, tag: str, live: set[str], pid_dir: Path) -> bool:
    needle = f"configs/{city}/{tag}.yaml"
    for cmd in live:
        if needle in cmd or f"--out runs/{city}/{tag}" in cmd:
            return True
    return _pid_still_running(pid_dir, city, tag)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prune per-run packer stdout logs.")
    ap.add_argument(
        "--require-results",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="default off for one-shot: drop dead jobs even without metrics "
        "(packer ticks use --require-results)",
    )
    ap.add_argument("--city", action="append", default=[], help="limit to city (repeatable)")
    args = ap.parse_args()

    log_dir = ROOT / "runs" / "packer_logs"
    pid_dir = ROOT / "logs" / "multicity"
    cities = args.city or known_cities(ROOT)
    by_city_logs: dict[str, set[str]] = defaultdict(set)
    if log_dir.is_dir():
        for path in log_dir.glob("*.log"):
            parsed = parse_train_log(path.name, cities)
            if parsed:
                by_city_logs[parsed[0]].add(parsed[1])
    for city in cities:
        res = ROOT / "results" / city
        if res.is_dir():
            for p in res.iterdir():
                if p.is_dir():
                    by_city_logs[city].add(p.name)

    before = sum(1 for _ in log_dir.glob("*.log")) if log_dir.is_dir() else 0
    totals: dict[str, int] = {}
    all_removed = 0
    for city in cities:
        live: set[str] = set()
        try:
            _a, _b, live, *_ = scan_gpus(city)
        except Exception:
            pass
        tags = sorted(by_city_logs.get(city, ()))
        removed = prune_packer_logs(
            city,
            ROOT,
            log_dir,
            pid_dir,
            tags,
            is_running=lambda t, c=city, lv=live: running(c, t, lv, pid_dir),
            require_results=bool(args.require_results),
        )
        totals[city] = len(removed)
        all_removed += len(removed)

    after = sum(1 for _ in log_dir.glob("*.log")) if log_dir.is_dir() else 0
    print(json.dumps({"before": before, "after": after, "deleted": all_removed, "per_city": totals}, indent=2))


if __name__ == "__main__":
    main()