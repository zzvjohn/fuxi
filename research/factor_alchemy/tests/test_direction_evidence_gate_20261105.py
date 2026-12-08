"""Tests for the direction-level negative-evidence gate (P0/P1/P2, 2026-11-05).

Pins the four drift mechanisms the paper (Semantic Drift and Consumption
Consistency of Negative Evidence) documents at the ForbiddenDirection layer:
  P0  failure-type routing: execution failures never mint a ban (Voyager pattern)
  P0  replay dedup: same experiment hash does not increment failed_attempts
  P0  statistical bar: n >= 11 independent failures before a hard ban (CP bound)
  P1  provenance block lands in jq_experiment_log and drives the experiment hash
  P2  review loop: cooldown expiry downgrades to pending review; resolve_review flips

Default mode is enforce (flipped 2026-11-05, A/B in daily log). shadow keeps the
legacy behaviour (fields still written + counterfactual report); off disables
the gate entirely. Both are opt-in via FUXI_DIRECTION_EVIDENCE_GATE.
"""
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'research/factor_alchemy'))

import experience_memory as em  # noqa: E402
from experience_memory import (  # noqa: E402
    HARD_MIN_N, ExperienceMemory, classify_failure_type, derive_experiment_hash,
    direction_gate_mode,
)

EXP = {"snapshot_hash": "s1", "code_version": "v1", "config_hash": "c1",
       "start": "2021-01-01", "end": "2026-09-30"}
ECON = {"factor_name": "econ_bad", "formula": "c-d", "jq_return": -30.0,
        "jq_sharpe": -0.6, "root_cause": "ICIR 反转失效"}


class FailureTypeTests(unittest.TestCase):

    def test_execution_keywords_route_to_execution(self):
        self.assertEqual(classify_failure_type("5700 笔下单失败"), "execution")
        self.assertEqual(classify_failure_type("委托全部失败 撮合拒绝"), "execution")

    def test_cost_keywords_route_to_cost(self):
        # 2026-11-12 (用户批准): slippage / commission / 换手成本 归 cost 分型,
        # 不再被 execution 吞掉 — 高换手成本拖累不是机械失败也不是因子经济失效。
        self.assertEqual(classify_failure_type("order execution slippage"), "cost")
        self.assertEqual(
            classify_failure_type("高换手成本 + 尾部分散 + 小盘冲击"), "cost")
        self.assertIn("cost", em.FAILURE_TYPES)

    def test_data_config_economic_unknown(self):
        self.assertEqual(classify_failure_type("API 接口缺失数据"), "data")
        self.assertEqual(classify_failure_type("窗口参数配置错误"), "config")
        self.assertEqual(classify_failure_type("ICIR 反转失效"), "economic")
        self.assertEqual(classify_failure_type(""), "unknown")


class ExperimentHashTests(unittest.TestCase):

    def test_whitespace_invariant_replay_merges(self):
        h1 = derive_experiment_hash("ts_delta(close,20)/ts_std(close,20)", -79.46, -1.09)
        h2 = derive_experiment_hash("ts_delta(close, 20) / ts_std(close, 20)", -79.46, -1.09)
        self.assertEqual(h1, h2)

    def test_changed_outcome_is_a_new_experiment(self):
        h1 = derive_experiment_hash("f", -79.46, -1.09)
        h3 = derive_experiment_hash("f", 6.70, 0.25)
        self.assertNotEqual(h1, h3)

    def test_provenance_block_changes_hash(self):
        h4 = derive_experiment_hash("f", -1, -1, {"config_hash": "c", "data_snapshot": "d"})
        h5 = derive_experiment_hash("f", -1, -1, {"config_hash": "c", "data_snapshot": "d2"})
        self.assertNotEqual(h4, h5)


class LegacyCompatTests(unittest.TestCase):

    def test_old_record_reads_as_legacy(self):
        old = {"direction_id": "x", "description": "old", "severity": "hard",
               "failed_attempts": 5}
        fd = em.ForbiddenDirection.from_dict(old)
        self.assertEqual(fd.failure_type, "legacy")
        self.assertEqual(fd.experiment_hashes, [])
        self.assertFalse(fd.has_pending_review)
        d2 = fd.to_dict()
        self.assertIn("experiment_hashes", d2)
        self.assertIn("has_pending_review", d2)


class GateModeGetterTests(unittest.TestCase):
    """翻默认四关之一: getter 实测。默认 enforce, 显式 shadow/off 可回退。"""

    def tearDown(self):
        os.environ.pop("FUXI_DIRECTION_EVIDENCE_GATE", None)

    def test_default_is_enforce(self):
        self.assertEqual(direction_gate_mode(), "enforce")

    def test_explicit_shadow_still_available(self):
        os.environ["FUXI_DIRECTION_EVIDENCE_GATE"] = "shadow"
        self.assertEqual(direction_gate_mode(), "shadow")

    def test_explicit_off_still_available(self):
        os.environ["FUXI_DIRECTION_EVIDENCE_GATE"] = "off"
        self.assertEqual(direction_gate_mode(), "off")


class ShadowModeTests(unittest.TestCase):

    def setUp(self):
        os.environ["FUXI_DIRECTION_EVIDENCE_GATE"] = "shadow"
        self._td = tempfile.TemporaryDirectory()
        self.mem = ExperienceMemory(memory_path=os.path.join(self._td.name, "m.json"))

    def tearDown(self):
        os.environ.pop("FUXI_DIRECTION_EVIDENCE_GATE", None)
        self._td.cleanup()

    def test_shadow_keeps_legacy_behavior_writes_new_fields(self):
        res = self.mem.form_from_jq({
            "batch_id": "t1", "composite_return": -30, "composite_sharpe": -0.6,
            "experiment": EXP,
            "factors": [{"factor_name": "exec_bug", "formula": "a+b", "jq_return": -85.5,
                         "jq_sharpe": -1.2, "root_cause": "5700 笔下单失败"}, dict(ECON)]})
        self.assertEqual(res["gate_mode"], "shadow")
        dirs = {d["direction_id"]: d for d in self.mem.data["forbidden_directions"]}
        d = dirs["jq_failure::exec_bug"]
        self.assertEqual(d["failure_type"], "execution")
        self.assertEqual(d["severity"], "hard")  # legacy: new ban is hard immediately
        self.assertTrue(d["experiment_hashes"])
        self.assertEqual(res["gate_counterfactual"]["execution_would_repair"], 1)
        self.assertEqual(len(self.mem.data["jq_experiment_log"]), 1)

    def test_replay_with_same_provenance_does_not_count(self):
        self.mem.form_from_jq({"batch_id": "t1", "composite_return": -30,
                               "composite_sharpe": -0.6, "experiment": EXP,
                               "factors": [dict(ECON)]})
        res2 = self.mem.form_from_jq({"batch_id": "t2", "composite_return": -30,
                                      "composite_sharpe": -0.6, "experiment": EXP,
                                      "factors": [dict(ECON)]})
        self.assertEqual(res2["replay_duplicates"], 1)
        d = self.mem.data["forbidden_directions"][0]
        self.assertEqual(d["failed_attempts"], 1)

    def test_content_derived_dedup_for_legacy_callers(self):
        self.mem.form_from_jq({"batch_id": "t3", "composite_return": -30,
                               "composite_sharpe": -0.6, "factors": [dict(ECON)]})
        res4 = self.mem.form_from_jq({"batch_id": "t4", "composite_return": -30,
                                      "composite_sharpe": -0.6, "factors": [dict(ECON)]})
        self.assertEqual(res4["replay_duplicates"], 1)


class EnforceModeTests(unittest.TestCase):

    def setUp(self):
        os.environ["FUXI_DIRECTION_EVIDENCE_GATE"] = "enforce"
        self._td = tempfile.TemporaryDirectory()
        self.mem = ExperienceMemory(memory_path=os.path.join(self._td.name, "m.json"))

    def tearDown(self):
        os.environ.pop("FUXI_DIRECTION_EVIDENCE_GATE", None)
        self._td.cleanup()

    def test_execution_failure_never_mints_a_ban(self):
        res = self.mem.form_from_jq({
            "batch_id": "t1", "composite_return": -30, "composite_sharpe": -0.6,
            "factors": [{"factor_name": "exec_bug", "formula": "a+b", "jq_return": -85.5,
                         "jq_sharpe": -1.2, "root_cause": "5700 笔下单失败"},
                        dict(ECON)]})
        self.assertEqual(res["repair_queue_count"], 1)
        dirs = {d["direction_id"]: d for d in self.mem.data["forbidden_directions"]}
        self.assertNotIn("jq_failure::exec_bug", dirs)

    def test_new_ban_is_soft_with_pending_review_and_cooldown(self):
        self.mem.form_from_jq({"batch_id": "t1", "composite_return": -30,
                               "composite_sharpe": -0.6, "factors": [dict(ECON)]})
        d = self.mem.data["forbidden_directions"][0]
        self.assertEqual(d["severity"], "soft")
        self.assertTrue(d["has_pending_review"])
        self.assertTrue(d["cooldown_until"])

    def test_hard_requires_eleven_independent_failures(self):
        self.mem.form_from_jq({"batch_id": "t1", "composite_return": -30,
                               "composite_sharpe": -0.6, "factors": [dict(ECON)]})
        for i in range(1, HARD_MIN_N):
            self.mem.form_from_jq({"batch_id": f"b{i}", "composite_return": -30,
                                   "composite_sharpe": -0.6,
                                   "factors": [{"factor_name": "econ_bad", "formula": "c-d",
                                                "jq_return": -30.0 - i, "jq_sharpe": -0.6,
                                                "root_cause": "ICIR 反转失效"}]})
        d = self.mem.data["forbidden_directions"][0]
        self.assertEqual(d["failed_attempts"], HARD_MIN_N)
        self.assertEqual(d["severity"], "hard")
        self.assertFalse(d["has_pending_review"])


class ReviewLoopTests(unittest.TestCase):
    """P2: cooldown expiry -> pending review; resolve_review upholds or revokes."""

    def setUp(self):
        os.environ["FUXI_DIRECTION_EVIDENCE_GATE"] = "enforce"
        self._td = tempfile.TemporaryDirectory()
        self.mem = ExperienceMemory(memory_path=os.path.join(self._td.name, "m.json"))

    def tearDown(self):
        os.environ.pop("FUXI_DIRECTION_EVIDENCE_GATE", None)
        self._td.cleanup()

    def _make_hard(self):
        self.mem.form_from_jq({"batch_id": "t1", "composite_return": -30,
                               "composite_sharpe": -0.6, "factors": [dict(ECON)]})
        for i in range(1, HARD_MIN_N):
            self.mem.form_from_jq({"batch_id": f"b{i}", "composite_return": -30,
                                   "composite_sharpe": -0.6,
                                   "factors": [{"factor_name": "econ_bad", "formula": "c-d",
                                                "jq_return": -30.0 - i, "jq_sharpe": -0.6,
                                                "root_cause": "ICIR 反转失效"}]})

    def test_cooldown_expiry_downgrades_to_pending_review(self):
        self._make_hard()
        d = self.mem.data["forbidden_directions"][0]
        d["cooldown_until"] = (datetime.now() - timedelta(days=1)).isoformat()
        res = self.mem.evolve(auto_save=False)
        self.assertEqual(res["reviewed_forbidden"], 1)
        self.assertEqual(d["severity"], "soft")
        self.assertTrue(d["has_pending_review"])
        self.assertEqual(self.mem.list_pending_review()[0]["direction_id"],
                         "jq_failure::econ_bad")

    def test_resolve_review_uphold_then_revoke(self):
        self._make_hard()
        d = self.mem.data["forbidden_directions"][0]
        d["cooldown_until"] = (datetime.now() - timedelta(days=1)).isoformat()
        self.mem.evolve(auto_save=False)
        self.assertTrue(self.mem.resolve_review("jq_failure::econ_bad", uphold=True))
        self.assertEqual(d["severity"], "hard")
        self.assertFalse(d["has_pending_review"])
        self.assertTrue(d["cooldown_until"])
        self.assertTrue(self.mem.resolve_review("jq_failure::econ_bad", uphold=False))
        self.assertEqual(d["severity"], "soft")
        self.assertTrue(d["description"].startswith("[REVOKED]"))

    def test_legacy_records_without_cooldown_are_untouched(self):
        # 老记录无 cooldown_until: 复审步骤不动它们 (论文口径: legacy 按现状消费)
        self.mem.data["forbidden_directions"].append({
            "direction_id": "jq_failure::old", "description": "old", "severity": "hard",
            "failed_attempts": 12, "cooldown_until": ""})
        res = self.mem.evolve(auto_save=False)
        self.assertEqual(res["reviewed_forbidden"], 0)
        old = next(d for d in self.mem.data["forbidden_directions"]
                   if d["direction_id"] == "jq_failure::old")
        self.assertEqual(old["severity"], "hard")


class JqDualTrackGateFlagTests(unittest.TestCase):
    """「IC 轨 FAIL 禁止入库」固化为策略默认 (2026-11-12 用户批准)。

    默认 enforce: 974d5f80 类 (IC 轨 FAIL + PnL 达标) 禁止自动入库/成功模板;
    shadow 只告警不改变写入; off 回退 legacy PnL-only (仅回滚用)。
    """

    FACTOR_IC_FAIL = {"factor_name": "factor_974d5f80_JQ验证",
                      "jq_return": 61.89, "jq_sharpe": 0.452,
                      "jq_icir": 0.2298, "jq_plus_ic_pct": 59.4,
                      "jq_verdict": "FAIL"}

    def tearDown(self):
        os.environ.pop("FUXI_JQ_DUAL_TRACK_GATE", None)

    def test_default_mode_is_enforce(self):
        self.assertEqual(em.jq_dual_track_mode(), "enforce")

    def test_enforce_blocks_ic_track_fail(self):
        self.assertFalse(em.jq_dual_track_passed(self.FACTOR_IC_FAIL))

    def test_off_restores_legacy_pnl_only(self):
        os.environ["FUXI_JQ_DUAL_TRACK_GATE"] = "off"
        self.assertTrue(em.jq_dual_track_passed(self.FACTOR_IC_FAIL))

    def test_shadow_reports_but_keeps_legacy_write(self):
        os.environ["FUXI_JQ_DUAL_TRACK_GATE"] = "shadow"
        self.assertEqual(em.jq_dual_track_mode(), "shadow")
        self.assertTrue(em.jq_dual_track_passed(self.FACTOR_IC_FAIL))

    def test_dual_pass_still_allowed(self):
        f = dict(self.FACTOR_IC_FAIL)
        f["jq_verdict"] = "PASS"
        self.assertTrue(em.jq_dual_track_passed(f))

    def test_threshold_fallback_requires_both_tracks(self):
        f = {"factor_name": "no_verdict", "jq_return": 80.0, "jq_sharpe": 0.6,
             "jq_icir": 0.2298, "jq_plus_ic_pct": 59.4}
        self.assertFalse(em.jq_dual_track_passed(f))   # IC 轨未过 → 拦
        f["jq_icir"] = 0.5
        self.assertTrue(em.jq_dual_track_passed(f))    # 双轨均过


if __name__ == '__main__':
    unittest.main(verbosity=2)
