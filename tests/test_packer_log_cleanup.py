"""Packer log prune gates."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from scripts.packer_log_cleanup import packer_log_path, prune_packer_logs, results_persisted


class PackerLogCleanupTests(unittest.TestCase):
    def test_results_persisted_requires_both_files(self):
        root = Path(self.id()).replace(":", "_")
        # not a real path — use tmp in memory via SimpleNamespace pattern
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            city, tag = "bandung", "tag_a"
            run = root / "results" / city / tag
            run.mkdir(parents=True)
            self.assertFalse(results_persisted(root, city, tag))
            (run / "history.json").write_text(json.dumps({"epochs": []}))
            (run / "eval_test").mkdir()
            (run / "eval_test" / "metrics.json").write_text(
                json.dumps({"known_only": {"Acc@1": 0.1}})
            )
            self.assertTrue(results_persisted(root, city, tag))

    def test_prune_skips_running(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log_dir = root / "runs" / "packer_logs"
            pid_dir = root / "logs" / "multicity"
            log_dir.mkdir(parents=True)
            pid_dir.mkdir(parents=True)
            city, tag = "bandung", "done_tag"
            log = packer_log_path(log_dir, city, tag)
            log.write_text("stdout\n")
            run = root / "results" / city / tag
            (run / "eval_test").mkdir(parents=True)
            (run / "history.json").write_text(json.dumps({"epochs": [{"epoch": 1}]}))
            (run / "eval_test" / "metrics.json").write_text(
                json.dumps({"known_only": {"Acc@1": 0.2}})
            )
            removed = prune_packer_logs(
                city,
                root,
                log_dir,
                pid_dir,
                [tag],
                is_running=lambda _t: True,
            )
            self.assertEqual(removed, [])
            self.assertTrue(log.is_file())
            removed = prune_packer_logs(
                city,
                root,
                log_dir,
                pid_dir,
                [tag],
                is_running=lambda _t: False,
            )
            self.assertEqual(removed, [tag])
            self.assertFalse(log.exists())


if __name__ == "__main__":
    unittest.main()