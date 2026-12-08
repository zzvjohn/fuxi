# -*- coding: utf-8 -*-
"""回归测试：E3 metrics=None 守卫 + gen_jq_live safe_label 截断（2026-11-15）。"""

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class E3MetricsNoneGuardTests(unittest.TestCase):
    def test_annotation_goes_to_diagnostics_when_metrics_none(self):
        from fuxi_v1.research_evaluation import _e3_annotate
        e3 = {"gate": "E3", "eval_status": "data_insufficient", "reason_code": "account_path_not_identifiable",
              "metrics": None, "diagnostics": {"candidate_gaps": [{"session": "2025-06-09"}]}}
        _e3_annotate(e3, baseline_kind="same_archetype_matched_control", matched_control_archetype="reversal")
        self.assertIsNone(e3["metrics"])
        self.assertEqual(e3["diagnostics"]["baseline_kind"], "same_archetype_matched_control")
        self.assertEqual(e3["diagnostics"]["matched_control_archetype"], "reversal")
        self.assertIn("metrics_none_guard", e3["diagnostics"])
        self.assertIn("candidate_gaps", e3["diagnostics"])

    def test_annotation_goes_to_metrics_when_present(self):
        from fuxi_v1.research_evaluation import _e3_annotate
        e3 = {"gate": "E3", "eval_status": "valid", "metrics": {"paired_mean_increment": 0.001},
              "diagnostics": {"x": 1}}
        _e3_annotate(e3, baseline_kind="same_archetype_matched_control")
        self.assertEqual(e3["metrics"]["baseline_kind"], "same_archetype_matched_control")
        self.assertNotIn("metrics_none_guard", e3["diagnostics"])

    def test_paired_accounts_data_insufficient_has_no_metrics(self):
        from unittest import mock
        from fuxi_v1 import research_evaluation as re
        account = {"daily": [{"session": "2025-06-09"}, {"session": "2025-06-10"}],
                   "eval_status": "valid", "gaps": [{"session": "2025-06-09",
                   "reason": "pretrade_NAV_unidentifiable"}], "market_hash": "m", "assumptions": {}}
        with mock.patch.object(re, "performance", return_value=None):
            out = re.paired_accounts(account, dict(account), {"minimum_net_increment_daily": 0.0})
        self.assertEqual(out["eval_status"], "data_insufficient")
        self.assertEqual(out["reason_code"], "account_path_not_identifiable")
        self.assertIsNone(out["metrics"])


class GenLiveLabelTests(unittest.TestCase):
    def _module(self):
        spec = importlib.util.spec_from_file_location("gen_jq_live", ROOT / "scripts/gen_jq_live_from_run.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_safe_label_truncates_and_strips_invalid(self):
        mod = self._module()
        long_label = "a" * 300
        out = mod.safe_label(long_label)
        self.assertEqual(len(out), 100)
        self.assertTrue(all(ch not in out for ch in '\\/:*?"<>| '))

    def test_safe_label_keeps_short_label(self):
        mod = self._module()
        self.assertEqual(mod.safe_label("neg_rank_return"), "neg_rank_return")
        self.assertEqual(mod.safe_label(""), "ast")


if __name__ == "__main__":
    unittest.main()
