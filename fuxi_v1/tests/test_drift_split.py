"""RC-09: drift splits data availability from factor evaluability; halt stays account-only."""
import unittest
import numpy as np
from fuxi_v1.columnar import ScoreGrid
from fuxi_v1.contracts import ContractError
from fuxi_v1.full_market_support import full_market_drift, split_grid_drift
from fuxi_v1.monitoring import drift_report

SESSIONS = [f'2024-01-{d:02d}' for d in range(1, 7)]
INSTRUMENTS = ['A.SZ', 'B.SZ', 'C.SZ']


def synthetic_grids():
    """Six sessions; B lists at session 2, A has an action at session 3."""
    close = np.array([[10., np.nan, 10.],
                      [10., np.nan, 10.],
                      [10., 10., 10.],
                      [10., 10., 10.],
                      [10., 10., 10.],
                      [10., 10., 10.]])
    membership = np.array([[True, False, True],
                           [True, False, True],
                           [True, True, True],
                           [True, True, True],
                           [True, True, True],
                           [True, True, True]])
    barriers = np.full(close.shape, -1, dtype=np.int32)
    # B's initial observation stays barrier-safe (-1), as in the frozen builder.
    barriers[3:, 0] = 3   # A's corporate action at session 3
    matrix = np.full(close.shape, 10.)
    matrix[2, 1] = np.nan  # B listed for less than one 2-session lookback
    matrix[3, 1] = np.nan
    matrix[3, 0] = np.nan  # action barrier blocks A's lookback
    matrix[4, 0] = np.nan
    matrix[5, 2] = np.nan  # unexplained missing score
    reference = ScoreGrid(matrix, SESSIONS, INSTRUMENTS, membership, 0, 2)
    current = ScoreGrid(matrix, SESSIONS, INSTRUMENTS, membership, 2, 6)
    return reference, current, close, barriers


class DriftSplitTests(unittest.TestCase):
    def test_split_rates_match_hand_calculation(self):
        _, current, close, barriers = synthetic_grids()
        split = split_grid_drift(current, barriers=barriers, close=close, lookback=2)
        self.assertEqual(split['membership_cells'], 12)
        self.assertAlmostEqual(split['factor_evaluability'], 7/12)
        self.assertAlmostEqual(split['data_coverage'], 10/12)
        self.assertAlmostEqual(split['blocked_by_action'], 2/12)
        self.assertAlmostEqual(split['prev_window_insufficient'], 2/12)
        self.assertAlmostEqual(split['other_missing'], 1/12)
        self.assertAlmostEqual(split['factor_evaluability'] + split['blocked_by_action']
                               + split['prev_window_insufficient'] + split['other_missing'], 1.0)

    def test_blocked_first_priority_matches_report_partition(self):
        _, current, close, barriers = synthetic_grids()
        priority = barriers.copy()
        priority[2, 1] = 1  # B's session-2 lookback start (0) predates its barrier
        split = split_grid_drift(current, barriers=priority, close=close, lookback=2)
        self.assertAlmostEqual(split['factor_evaluability'], 7/12)
        self.assertAlmostEqual(split['data_coverage'], 10/12)
        self.assertAlmostEqual(split['blocked_by_action'], 3/12)
        self.assertAlmostEqual(split['prev_window_insufficient'], 1/12)
        self.assertAlmostEqual(split['other_missing'], 1/12)
        self.assertAlmostEqual(1.0 - split['factor_evaluability'],
                               split['blocked_by_action'] + split['prev_window_insufficient']
                               + split['other_missing'])

    def test_split_without_snapshot_arrays_returns_none_rates(self):
        _, current, close, _ = synthetic_grids()
        split = split_grid_drift(current, lookback=2)
        self.assertAlmostEqual(split['factor_evaluability'], 7/12)
        for field in ('data_coverage', 'blocked_by_action', 'prev_window_insufficient', 'other_missing'):
            self.assertIsNone(split[field])
        # Close alone yields data coverage; barrier split needs the barrier array.
        partial = split_grid_drift(current, close=close, lookback=2)
        self.assertAlmostEqual(partial['data_coverage'], 10/12)
        for field in ('blocked_by_action', 'prev_window_insufficient', 'other_missing'):
            self.assertIsNone(partial[field])
        with self.assertRaises(ContractError):
            split_grid_drift(current, close=np.full((2, 3), 10.), lookback=2)
        with self.assertRaises(ContractError):
            split_grid_drift(current, close=np.full((6, 3), 10.), lookback=0)

    def test_full_market_drift_keeps_legacy_fields_and_adds_split(self):
        reference, current, close, barriers = synthetic_grids()
        report = full_market_drift(reference, current, (), barriers=barriers, close=close, lookback=2)
        self.assertEqual(report['reference_coverage'], 1.0)
        self.assertAlmostEqual(report['current_coverage'], 7/12)
        self.assertEqual(report['factor_evaluability'], report['current_coverage'])
        self.assertEqual(report['reference_quantiles'], [10., 10., 10.])
        self.assertEqual(report['current_quantiles'], [10., 10., 10.])
        self.assertEqual(report['mean_shift'], 0.0)
        self.assertAlmostEqual(report['data_coverage'], 10/12)
        self.assertAlmostEqual(report['blocked_by_action'], 2/12)
        self.assertAlmostEqual(report['prev_window_insufficient'], 2/12)
        self.assertEqual(report['account_unidentifiable'], 0)
        self.assertFalse(report['automatic_historical_champion_switch'])
        self.assertEqual(report['recommended_action'], 'research_review')

    def test_full_market_drift_without_arrays_keeps_optional_fields(self):
        reference, current, _, _ = synthetic_grids()
        report = full_market_drift(reference, current, ())
        self.assertEqual(report['factor_evaluability'], report['current_coverage'])
        for field in ('data_coverage', 'blocked_by_action', 'prev_window_insufficient'):
            self.assertIn(field, report)
            self.assertIsNone(report[field])

    def test_halt_requires_account_unidentifiable_only(self):
        reference, current, close, barriers = synthetic_grids()
        valid = full_market_drift(reference, current, ({'eval_status': 'valid'},),
                                  barriers=barriers, close=close, lookback=2)
        self.assertEqual(valid['recommended_action'], 'research_review')
        stopped = full_market_drift(reference, current, ({'eval_status': 'error'},),
                                    barriers=barriers, close=close, lookback=2)
        self.assertEqual(stopped['account_unidentifiable'], 1)
        self.assertEqual(stopped['recommended_action'], 'halt_new_orders_and_reconcile_if_active')
        # Low factor_evaluability alone must not halt.
        self.assertLess(stopped['factor_evaluability'], .9)
        self.assertEqual(stopped['recommended_action'] if not stopped['account_unidentifiable']
                         else 'halt_new_orders_and_reconcile_if_active',
                         'halt_new_orders_and_reconcile_if_active')

    def test_explicit_masks_counts_and_ratios_are_accepted(self):
        reference, current, close, barriers = synthetic_grids()
        mask = np.zeros(current.matrix.shape, dtype=bool)
        mask[2:6, 0] = True
        report = full_market_drift(reference, current, (), barriers=barriers, close=close, lookback=2,
                                   data_coverage=mask, blocked_by_action=3,
                                   prev_window_insufficient=0.5)
        self.assertAlmostEqual(report['data_coverage'], 4/12)
        self.assertAlmostEqual(report['blocked_by_action'], 3/12)
        self.assertAlmostEqual(report['prev_window_insufficient'], 0.5)
        # A ratio alone still fills the field when no snapshot array is supplied.
        alone = full_market_drift(reference, current, (), data_coverage=0.25)
        self.assertEqual(alone['data_coverage'], 0.25)
        with self.assertRaises(ContractError):
            full_market_drift(reference, current, (), data_coverage=2.0)

    def test_drift_report_columnar_forwards_arrays(self):
        reference, current, close, barriers = synthetic_grids()
        report = drift_report(reference, current, (), barriers=barriers, close=close,
                              membership=current.membership, lookback=2)
        self.assertEqual(report['factor_evaluability'], report['current_coverage'])
        self.assertAlmostEqual(report['data_coverage'], 10/12)
        self.assertAlmostEqual(report['blocked_by_action'], 2/12)
        self.assertAlmostEqual(report['prev_window_insufficient'], 2/12)
        self.assertEqual(report['recommended_action'], 'research_review')

    def test_drift_report_legacy_rows_keep_new_fields(self):
        reference = {'2024-01-01': {'A': 1.0, 'B': 2.0}}
        current = {'2024-01-02': {'A': 1.0}}
        report = drift_report(reference, current, ())
        self.assertEqual(report['reference_coverage'], 1.0)
        self.assertEqual(report['current_coverage'], 1.0)
        self.assertEqual(report['factor_evaluability'], 1.0)
        self.assertEqual(report['data_coverage'], None)
        self.assertEqual(report['blocked_by_action'], None)
        self.assertEqual(report['prev_window_insufficient'], None)
        self.assertEqual(report['recommended_action'], 'research_review')
        stopped = drift_report(reference, current, ({'eval_status': 'error'},))
        self.assertEqual(stopped['recommended_action'], 'halt_new_orders_and_reconcile_if_active')


if __name__ == '__main__':
    unittest.main()
