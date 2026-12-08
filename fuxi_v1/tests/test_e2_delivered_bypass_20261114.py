import os
import unittest

import fuxi_v1.final_admission as fa

CID_A = "factor_" + "a" * 64
CID_B = "factor_" + "b" * 64
CID_C = "factor_" + "c" * 64


def _row(cid, ic, horizon=None):
    row = {"candidate_id": cid, "jq_candidate_allowed": True, "mean_rank_ic": ic}
    if horizon is not None:
        row["preferred_horizon"] = horizon
    return row


def _candidates(*cids):
    return {cid: {"canonical_ast": {"op": "rank", "args": [{"field": cid[:8]}]}} for cid in cids}


REQUEST = {"research_start": "2024-02-01", "research_end": "2025-12-31"}
CLOCK = object()
SNAPSHOT = object()
LABELS = object()


class E2DeliveredBypassTests(unittest.TestCase):
    def setUp(self):
        self._orig = fa.pool_redundancy
        fa.pool_redundancy = lambda scores, pool, *a, **k: {
            "decision": "pass", "reason_code": "independent_of_pool",
            "max_corr": 0.1, "redundant_with": None,
        }

    def tearDown(self):
        fa.pool_redundancy = self._orig

    def run_admission(self, cids, delivered, mode, labels_by_horizon=None, rows=None):
        return fa.canonical_final_admission(
            rows or [_row(c, 0.05 - i * 0.01) for i, c in enumerate(cids)],
            _candidates(*cids), SNAPSHOT, LABELS, CLOCK, REQUEST,
            score_fn=lambda ast, snap: {"2024-02-01": {"x": 1.0}},
            labels_by_horizon=labels_by_horizon,
            delivered_index=delivered,
            delivered_mode=mode,
        )

    def test_off_mode_is_old_behaviour(self):
        out = self.run_admission([CID_A, CID_B], {CID_B: {"kind": "jq_return"}}, "off")
        self.assertEqual(out["accepted_count"], 2)
        self.assertEqual(out["delivered_bypass"]["mode"], "off")
        self.assertEqual(out["delivered_bypass"]["blocked_count"], 0)
        for m in out["members"]:
            self.assertNotIn("delivered_repeat", m)

    def test_enforce_blocks_delivered_repeat_without_poisoning_pool(self):
        out = self.run_admission([CID_A, CID_B, CID_C], {CID_B: {"kind": "delivered_standalone", "batch": "20261113"}}, "enforce")
        self.assertEqual(out["eligible_count"], 3)
        self.assertEqual(out["accepted_count"], 2)
        self.assertEqual(out["accepted_ids"], [CID_A, CID_C])
        self.assertEqual(out["delivered_bypass"]["blocked_count"], 1)
        blocked = [m for m in out["members"] if not m["accepted"]]
        self.assertEqual(len(blocked), 1)
        self.assertEqual(blocked[0]["candidate_id"], CID_B)
        self.assertEqual(blocked[0]["reason_code"], "delivered_jq_repeat")
        self.assertEqual(blocked[0]["delivered_repeat"]["batch"], "20261113")
        # 被拦截者不进入 pool：后续成员的 pool_size_before 不应把它算进去
        c = [m for m in out["members"] if m["candidate_id"] == CID_C][0]
        self.assertEqual(c["pool_size_before"], 1)

    def test_shadow_records_but_keeps_verdict(self):
        out = self.run_admission([CID_A, CID_B], {CID_B: {"kind": "jq_return"}}, "shadow")
        self.assertEqual(out["accepted_count"], 2)
        self.assertEqual(out["delivered_bypass"]["shadow_would_block_count"], 1)
        b = [m for m in out["members"] if m["candidate_id"] == CID_B][0]
        self.assertTrue(b["accepted"])
        self.assertEqual(b["delivered_bypass"], "shadow_would_block")
        self.assertIn("delivered_repeat", b)

    def test_prefix_keys_match_full_candidate_id(self):
        # 清单里只有 26 位前缀（standalone 文件名口径），仍能命中 64 位 cid
        out = self.run_admission([CID_A], {CID_A[:26]: {"kind": "delivered_standalone"}}, "enforce")
        self.assertEqual(out["accepted_count"], 0)
        self.assertEqual(out["members"][0]["reason_code"], "delivered_jq_repeat")

    def test_per_horizon_path_blocks_repeat(self):
        rows = [_row(CID_A, 0.09, 10), _row(CID_B, 0.08, 20), _row(CID_C, 0.07, 10)]
        out = self.run_admission(
            [CID_A, CID_B, CID_C], {CID_C: {"kind": "jq_return", "verdict": "PASS"}}, "enforce",
            labels_by_horizon={5: LABELS, 10: LABELS, 20: LABELS}, rows=rows,
        )
        self.assertEqual(out["rule"], fa.RULE_PER_HORIZON)
        self.assertEqual(out["accepted_ids"], [CID_A, CID_B])
        self.assertEqual(out["delivered_bypass"]["blocked_count"], 1)
        c = [m for m in out["members"] if m["candidate_id"] == CID_C][0]
        self.assertEqual(c["preferred_horizon"], 10)
        self.assertEqual(c["reason_code"], "delivered_jq_repeat")

    def test_mode_env_parsing(self):
        cases = {"off": "off", "0": "off", "legacy": "off", "shadow": "shadow",
                 "enforce": "enforce", "on": "enforce", "": "enforce", "garbage": "enforce"}
        saved = os.environ.get(fa.DELIVERED_ENV)
        try:
            for raw, want in cases.items():
                if raw:
                    os.environ[fa.DELIVERED_ENV] = raw
                else:
                    os.environ.pop(fa.DELIVERED_ENV, None)
                self.assertEqual(fa.delivered_bypass_mode(), want, raw)
        finally:
            if saved is None:
                os.environ.pop(fa.DELIVERED_ENV, None)
            else:
                os.environ[fa.DELIVERED_ENV] = saved
        self.assertIn(fa.DELIVERED_DEFAULT, fa.DELIVERED_MODES)


class DeliveredIndexScanTests(unittest.TestCase):
    """真实仓库只读扫描：清单应同时含已回传与已交付两类证据。"""

    def test_repository_index_has_jq_return_and_deliverable_evidence(self):
        index = fa.delivered_jq_index(refresh=True)
        self.assertGreater(len(index), 0)
        kinds = {info["kind"] for info in index.values()}
        self.assertIn("jq_return", kinds)
        self.assertIn("delivered_standalone", kinds)
        self.assertIn("delivered_live", kinds)
        known = "factor_d9155041d7743706a5a2674209d072ddce5ef3fc27682a85db158543b3ae487f"
        self.assertIn(known[:26], index)
        self.assertEqual(index[known[:26]]["kind"], "jq_return")
        self.assertIn(index[known[:26]]["verdict"], ("PASS", "MARGINAL", "FAIL", None))


if __name__ == "__main__":
    unittest.main()
