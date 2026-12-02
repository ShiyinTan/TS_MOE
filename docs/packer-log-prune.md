# Packer log auto-prune

Per-city climb packers append stdout to `runs/packer_logs/<city>_<tag>.log`.

**When it runs:** each packer tick, immediately after the `tick wave=…` line (post launch scan, not inside the flock).

**Delete only if all hold:**

1. Tag not `running()` on GPU scan (`live_cmds`).
2. Launcher pid file absent or `/proc/<pid>` dead (not zombie mid-teardown).
3. `results/<city>/<tag>/history.json` and `eval_test/metrics.json` exist and parse as finished train output.

Otherwise the log is kept (in-flight, failed, or results not flushed yet).

**Module:** `scripts/packer_log_cleanup.py` (`prune_packer_logs`, `results_persisted`).

**One-shot all cities:** `python scripts/run_packer_log_cleanup.py` (default: dead/not-running only;
`--require-results` for strict metrics gate).

**Wired in:** `scripts/bandung_climb_pack.py`, `beijing_climb_pack.py`, `palembang_climb_pack.py`, `melbourne_climb_pack.py` (always `require_results=True`).

Packer stdout echoes `packer_log_prune <city> removed=[…]` when anything is deleted.