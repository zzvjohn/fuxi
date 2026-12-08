"""P-20261126-001: 三道检查之 L2 冒烟判据与 E5 A/B 提示（记录级）测试。

零裁决纪律：smoke 违反不改变 parity 结果；freeze_forward 提示不改变 pending 状态机。
"""
from pathlib import Path
import unittest
from fuxi_v1.evidence import EvidenceStore
from fuxi_v1.acceptance import AcceptanceService
from fuxi_v1.policy import register_confirmatory_protocol
from fuxi_v1.tests.test_kernel import scratch_directory
from fuxi_v1.exec_semantics import smoke_delta_order, channel_advisory


def row(session="2026-01-05", targets=None, orders=None, holdings=None, nav=1000000.0):
    r = {"key": session, "session": session, "nav": nav}
    if targets is not None:
        r["target_weights"] = targets
    if orders is not None:
        r["orders"] = orders
    if holdings is not None:
        r["holdings"] = holdings
    return r


class SmokeDeltaOrderTests(unittest.TestCase):
    def test_clean_rows_pass_all_checks(self):
        rows = [
            row(targets={"a": 0.5, "b": 0.5}, orders=[{"instrument": "a", "requested_shares": 500}],
                holdings={"a": 500, "b": 500}, nav=1000000.0),
            row(targets={"c": 0.5, "d": 0.5}, orders=[{"instrument": "a", "requested_shares": -500},
                                                     {"instrument": "c", "requested_shares": 500}],
                holdings={"c": 500, "d": 500}, nav=1001000.0),
        ]
        report = smoke_delta_order(rows, top_n=2, nav_ref=1000000.0)
        self.assertTrue(report["smoke_pass"])
        self.assertEqual([c["check"] for c in report["checks"]],
                         ["holdings_le_top_n", "unchanged_target_zero_buys", "first_nav_matches_local"])

    def test_holdings_above_top_n_violates(self):
        rows = [row(targets={"a": 0.25}, holdings={"a": 100, "b": 100, "c": 100, "d": 100})]
        report = smoke_delta_order(rows, top_n=3)
        self.assertFalse(report["smoke_pass"])
        self.assertTrue(any(v["check"] == "holdings_le_top_n" for v in report["violations"]))

    def test_unchanged_targets_with_buys_violates(self):
        same = {"a": 0.5, "b": 0.5}
        rows = [row(session="2026-01-05", targets=same, orders=[]),
                row(session="2026-01-12", targets=dict(same),
                    orders=[{"instrument": "a", "requested_shares": 300}])]
        report = smoke_delta_order(rows, top_n=2)
        self.assertFalse(report["smoke_pass"])
        self.assertTrue(any(v["check"] == "unchanged_target_zero_buys" for v in report["violations"]))

    def test_first_nav_mismatch_violates(self):
        rows = [row(targets={"a": 0.5}, nav=800000.0)]
        report = smoke_delta_order(rows, top_n=2, nav_ref=1000000.0)
        self.assertFalse(report["smoke_pass"])
        self.assertTrue(any(v["check"] == "first_nav_matches_local" for v in report["violations"]))

    def test_missing_fields_skip_without_violations(self):
        report = smoke_delta_order([row()], top_n=2)
        self.assertTrue(report["smoke_pass"])
        nav_check = [c for c in report["checks"] if c["check"] == "first_nav_matches_local"][0]
        self.assertIsNone(nav_check["ok"])


class ChannelAdvisoryTests(unittest.TestCase):
    def test_reversal_5d_recommends_dual_channel(self):
        a = channel_advisory("reversal", 5)
        self.assertEqual(a["channel"], "dual_channel_ab_recommended")
        self.assertEqual(a["gap_hat_pp"], 9.6)
        self.assertEqual(a["status"], "advisory_record_only")

    def test_other_classes_default_same_session(self):
        for cls in ("size", "momentum", "lowvol", "value", "quality", "liquidity", "other"):
            a = channel_advisory(cls, 5)
            self.assertEqual(a["channel"], "default_same_session")
            self.assertIsNone(a["gap_hat_pp"])


class FreezeForwardNoteTests(unittest.TestCase):
    def test_forward_pending_receipt_carries_record_only_ab_note(self):
        with scratch_directory() as d:
            store = EvidenceStore(Path(d)/'authority.sqlite')
            try:
                research = store.receipt('research_acceptance', {'candidate_id': 'test', 'ir_hash': 'ir',
                                                                 'policy_hash': 'p'})
                parity = store.receipt('jq_parity', {'ir_hash': 'ir', 'accepted': True, 'n_pairs': 2,
                                                     'observed_on_jq': True})
                scope = {'sources': ['synthetic_fixture'], 'instruments': ['*'], 'resolved': True,
                         'intervals': [['2030-01-01T00:00:00+00:00', '2030-01-31T23:59:59+00:00']],
                         'label_intervals': []}
                calibration = store.append('calibration', {'kind': 'confirmatory_calibration',
                                                           'verified': True, 'policy_hash': 'p'})
                design = {'schema_version': 'fuxi.confirmatory_protocol.1', 'policy_hash': 'p',
                          'candidate_ids': ['test'], 'baseline_hash': 'baseline', 'scope': scope,
                          'frozen_at': '2029-12-01T00:00:00+00:00', 'minimum_sections': 4,
                          'alpha': .05, 'block_length': 2, 'bootstrap_replicates': 399,
                          'look_schedule': ['2030-03-01T00:00:00+00:00'], 'cost_profile_hash': 'cost',
                          'minimum_net_increment_daily': 0, 'calibration_evidence_id': calibration}
                protocol = register_confirmatory_protocol(store, design)
                pending_id = AcceptanceService(store).freeze_forward(research, protocol, parity)
                row = store.db.execute("SELECT payload FROM receipts WHERE id=?",
                                       (pending_id,)).fetchone()
                import json
                pending = json.loads(row["payload"])
                self.assertIn("forward_notes", pending)
                self.assertTrue(any("record_only" in n for n in pending["forward_notes"]))
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
