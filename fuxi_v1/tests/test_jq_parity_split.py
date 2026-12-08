from unittest import TestCase

from fuxi_v1.contracts import ContractError
from fuxi_v1.execution import reconcile_jq_parity

FIELDS = ["signal", "target_weights", "orders", "holdings", "cash", "receivables", "nav"]


def row(key, **kw):
    return {"key": key, **kw}


class TestJQParitySplit(TestCase):
    def test_strict_match_account_drifts_accepts(self):
        # Translation layer identical; execution layer drifts (integer lots) ->
        # accepted, divergence reported, not bit-gated.
        exp = [row("d1", signal=0.5, target_weights={"A": 0.5, "B": 0.5},
                   orders=[], holdings={"A": 500, "B": 500}, cash=5000.0, receivables=0.0, nav=100000.0),
               row("d2", signal=0.4, target_weights={"A": 0.5, "B": 0.5},
                   orders=[], holdings={"A": 500, "B": 500}, cash=5000.0, receivables=0.0, nav=101000.0)]
        obs = [row("d1", signal=0.5, target_weights={"A": 0.5, "B": 0.5},
                   orders=[], holdings={"A": 100, "B": 100}, cash=5000.0, receivables=0.0, nav=50000.0),
               row("d2", signal=0.4, target_weights={"A": 0.5, "B": 0.5},
                   orders=[], holdings={"A": 100, "B": 100}, cash=5000.0, receivables=0.0, nav=51000.0)]
        r = reconcile_jq_parity(exp, obs, FIELDS)
        self.assertTrue(r["accepted"])
        self.assertEqual(r["strict_differences"], [])
        self.assertIn("nav", r["account_fidelity"])
        self.assertFalse(r["account_fidelity"]["blocker"])

    def test_strict_signal_mismatch_rejects(self):
        exp = [row("d1", signal=0.5, target_weights={"A": 1.0}, orders=[], holdings={},
                   cash=0.0, receivables=0.0, nav=100000.0)]
        obs = [row("d1", signal=0.5 + 1e-6, target_weights={"A": 1.0}, orders=[], holdings={},
                   cash=0.0, receivables=0.0, nav=100000.0)]
        r = reconcile_jq_parity(exp, obs, FIELDS)
        self.assertFalse(r["accepted"])
        self.assertTrue(any(d["field"] == "signal" for d in r["strict_differences"]))

    def test_gross_account_divergence_blocks(self):
        # Same sign shape broken: local +20%, JQ -20% -> gross divergence blocker.
        exp = [row("d1", signal=0.5, target_weights={"A": 1.0}, orders=[], holdings={},
                   cash=0.0, receivables=0.0, nav=100000.0),
               row("d2", signal=0.5, target_weights={"A": 1.0}, orders=[], holdings={},
                   cash=0.0, receivables=0.0, nav=120000.0)]
        obs = [row("d1", signal=0.5, target_weights={"A": 1.0}, orders=[], holdings={},
                   cash=0.0, receivables=0.0, nav=100000.0),
               row("d2", signal=0.5, target_weights={"A": 1.0}, orders=[], holdings={},
                   cash=0.0, receivables=0.0, nav=80000.0)]
        r = reconcile_jq_parity(exp, obs, FIELDS)
        self.assertFalse(r["accepted"])
        self.assertTrue(r["account_fidelity"]["blocker"])
        self.assertTrue(r["account_fidelity"]["blockers"])

    def test_null_account_does_not_block(self):
        # Unknown account facts cannot establish parity, but they must not deadlock
        # the translation layer: signal null==null is legal.
        exp = [row("d1", signal=None, target_weights={}, orders=[], holdings={},
                   cash=None, receivables=None, nav=None)]
        obs = [row("d1", signal=None, target_weights={}, orders=[], holdings={},
                   cash=None, receivables=None, nav=None)]
        r = reconcile_jq_parity(exp, obs, FIELDS)
        self.assertTrue(r["accepted"])
        self.assertEqual(r["account_fidelity"]["nav"]["note"], "no paired observations")

    def test_validation(self):
        with self.assertRaises(ContractError):
            reconcile_jq_parity([], [], ["nav"])
        with self.assertRaises(ContractError):
            reconcile_jq_parity([{"key": "d", "nav": 1.0}], [{"key": "d", "nav": 1.0}], [])


if __name__ == "__main__":
    import unittest
    unittest.main()
