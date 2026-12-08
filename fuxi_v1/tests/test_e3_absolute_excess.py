"""E3 absolute-excess gate (2026-10-19).

The paired increment is measured against a straw-man baseline; on its own it can
be positive while the strategy still loses money. The gate requires, for
non-positive absolute returns, a positive excess on BOTH CSI300 and CSI500.
"""
import unittest

from fuxi_v1.benchmarks import absolute_excess, excess_gate


def excess(c300, c500, status="available"):
    return {"status": status,
            "csi300": {"status": "available", "excess": c300},
            "csi500": {"status": "available", "excess": c500}}


class ExcessGateTests(unittest.TestCase):
    def test_positive_absolute_return_needs_no_excess(self):
        ok, reason = excess_gate(excess(-0.9, -0.9), 0.05)
        self.assertTrue(ok)
        self.assertEqual(reason, "absolute_return_positive")

    def test_nonpositive_absolute_return_requires_both_indices(self):
        ok, reason = excess_gate(excess(0.10, -0.01), -0.05)
        self.assertFalse(ok)
        self.assertEqual(reason, "absolute_return_nonpositive_without_excess")
        ok, reason = excess_gate(excess(0.10, 0.02), -0.05)
        self.assertTrue(ok)
        self.assertEqual(reason, "absolute_return_nonpositive_but_excess_positive")

    def test_missing_benchmark_never_silently_passes_the_excess_check(self):
        ok, reason = excess_gate({"status": "unavailable"}, -0.05)
        self.assertTrue(ok)  # historical paired-only behaviour is preserved ...
        self.assertEqual(reason, "benchmark_unavailable_paired_only")
        ok, reason = excess_gate({"status": "partial", "csi300": {"status": "available", "excess": 0.1},
                                  "csi500": {"status": "insufficient_coverage"}}, -0.05)
        self.assertFalse(ok)  # ... but partial evidence cannot certify excess
        self.assertEqual(reason, "benchmark_evidence_incomplete")


class RealIndexTests(unittest.TestCase):
    def test_certified_window_has_both_indices(self):
        daily = [{"session": s, "nav": str(1000000 + i * 1000)}
                 for i, s in enumerate(["2021-05-18", "2022-01-04", "2023-01-03",
                                        "2024-01-02", "2025-01-02", "2025-12-31"])]
        result = absolute_excess(daily)
        self.assertEqual(result.get("status"), "available")
        for name in ("csi300", "csi500"):
            block = result[name]
            self.assertEqual(block["status"], "available")
            self.assertGreaterEqual(block["coverage"], 0.98)
            self.assertAlmostEqual(block["candidate_total_return"], 0.005, places=6)


class NullReferenceIdentityTests(unittest.TestCase):
    """P-20261031-004：零分布的 key 必须含引擎版本。

    2026-10-31 实证：v2.5 去掉 tick 单向量化后，0.4375 分位的候选翻到 0.6875。
    如果 key 只认 snapshot/market，缓存命中就会把旧引擎算出的零分布当成新引擎的参照，
    E3 的 null floor 会静默拿两代引擎的账户比绝对收益。
    """

    def _key(self, **kw):
        from types import SimpleNamespace
        from fuxi_v1.e3_baseline import null_key
        request = {"research_start": "2024-05-17", "research_end": "2025-12-31"}
        snapshot = SimpleNamespace(hash="snap")
        return null_key(snapshot, {"execution": {"slippage_bps": 5}}, request,
                        top_n=6, rebalance_sessions=5, **kw)

    def test_engine_version_is_part_of_the_identity(self):
        self.assertNotEqual(self._key(engine="2.5.0"), self._key(engine="2.6.0"))

    def test_same_engine_and_axes_are_stable(self):
        self.assertEqual(self._key(engine="2.6.0"), self._key(engine="2.6.0"))

    def test_execution_spec_is_part_of_the_identity(self):
        from types import SimpleNamespace
        from fuxi_v1.e3_baseline import null_key
        request = {"research_start": "2024-05-17", "research_end": "2025-12-31"}
        base = null_key(SimpleNamespace(hash="snap"), {"execution": {"slippage_bps": 5}}, request,
                        top_n=6, rebalance_sessions=5, engine="2.6.0")
        other = null_key(SimpleNamespace(hash="snap"), {"execution": {"slippage_bps": 10}}, request,
                         top_n=6, rebalance_sessions=5, engine="2.6.0")
        self.assertNotEqual(base, other)


class TieExpansionTests(unittest.TestCase):
    """P-20261031-004：并列平台是选择可识别性的直接判据，必须可被测量。"""

    def test_continuous_scores_select_exactly_top_n(self):
        from fuxi_v1.e3_baseline import tie_expansion
        scores = {f"S{i:03d}": 1.0 - i / 1000 for i in range(200)}
        self.assertEqual(tie_expansion(scores, 6), 6)

    def test_plateau_at_the_cutoff_expands_the_book(self):
        from fuxi_v1.e3_baseline import tie_expansion
        scores = {f"S{i:03d}": 0.0 for i in range(128)}
        scores.update({f"T{i:03d}": -1.0 for i in range(20)})
        self.assertEqual(tie_expansion(scores, 6), 128)

    def test_none_scores_are_not_ranked(self):
        from fuxi_v1.e3_baseline import tie_expansion
        scores = {"A": 3.0, "B": None, "C": 2.0, "D": 1.0}
        self.assertEqual(tie_expansion(scores, 2), 2)

    def test_fewer_names_than_top_n_returns_available(self):
        from fuxi_v1.e3_baseline import tie_expansion
        self.assertEqual(tie_expansion({"A": 1.0, "B": 2.0}, 6), 2)


if __name__ == "__main__":
    unittest.main()
