"""Registered holdings count (2026-10-31): top_n as a registered parameter.

三条不读收益的约束给 ``top_n`` 划区间：B1 容量（mandate × ADV）、B3 检出（分散度 × 相关
× 期数）、B2 并列分辨率（候选级）。这里只测算术与合约，不测经济结论。
"""
import json
import os
import tempfile
import unittest
from pathlib import Path

from fuxi_v1 import holdings as H


class BandTests(unittest.TestCase):
    def test_band_is_declared_two_and_ten(self):
        self.assertEqual(H.band(6), (6, 12, 60))
        self.assertEqual(H.band(1), (1, 2, 10))

    def test_band_rejects_nonpositive(self):
        with self.assertRaises(ValueError):
            H.band(0)


class CapacityFloorTests(unittest.TestCase):
    def test_matches_hand_computation(self):
        floor = H.capacity_floor(aum=1e8, participation_cap=0.05, adv_median=1.3e8)
        self.assertEqual(floor["n"], 16)               # ceil(1e8 / (0.05*1.3e8)) = ceil(15.38)
        self.assertLessEqual(floor["participation_at_n"], 0.05)

    def test_scales_with_aum_and_participation(self):
        small = H.capacity_floor(aum=1e8, participation_cap=0.05, adv_median=1e8)["n"]
        big = H.capacity_floor(aum=3e8, participation_cap=0.05, adv_median=1e8)["n"]
        loose = H.capacity_floor(aum=1e8, participation_cap=0.10, adv_median=1e8)["n"]
        self.assertGreater(big, small)
        self.assertEqual(loose, 10)
        self.assertLess(loose, small)

    def test_rejects_zero_adv(self):
        with self.assertRaises(ValueError):
            H.capacity_floor(aum=1e8, participation_cap=0.05, adv_median=0)


class DetectionFloorTests(unittest.TestCase):
    def test_closed_form_is_the_boundary(self):
        floor = H.detection_floor(sigma_active=0.07, rho_active=0.2, periods=82,
                                  target_effect=0.02)
        self.assertTrue(floor["reachable"])
        n = floor["n"]
        self.assertEqual(n, 4)
        # 声明值满足目标，n-1 不满足 —— 边界刚好卡在这里
        self.assertLessEqual(floor["implied_halfwidth"], 0.02 / 2)
        below = 1.96 * 0.07 * ((1 + (n - 1 - 1) * 0.2) / (n - 1)) ** 0.5 / 82 ** 0.5
        self.assertGreater(below, 0.02 / 2)

    def test_smaller_target_never_needs_fewer_names(self):
        wide = H.detection_floor(sigma_active=0.07, rho_active=0.2, periods=82, target_effect=0.04)
        tight = H.detection_floor(sigma_active=0.07, rho_active=0.2, periods=82, target_effect=0.02)
        self.assertTrue(wide["reachable"] and tight["reachable"])
        self.assertGreaterEqual(tight["n"], wide["n"])

    def test_unreachable_when_correlation_floor_exceeds_target(self):
        # rho 大 + 期数短 → halfwidth 有正下确界，任何 n 都达不到目标
        floor = H.detection_floor(sigma_active=0.07, rho_active=0.5, periods=82,
                                  target_effect=0.002)
        self.assertFalse(floor["reachable"])
        self.assertIsNone(floor["n"])
        self.assertGreater(floor["floor_halfwidth"], floor["halfwidth_target"])

    def test_rejects_degenerate_inputs(self):
        with self.assertRaises(ValueError):
            H.detection_floor(sigma_active=0.0, rho_active=0.2, periods=82, target_effect=0.01)
        with self.assertRaises(ValueError):
            H.detection_floor(sigma_active=0.07, rho_active=1.0, periods=82, target_effect=0.01)
        with self.assertRaises(ValueError):
            H.detection_floor(sigma_active=0.07, rho_active=0.2, periods=1, target_effect=0.01)


class RegistrationTests(unittest.TestCase):
    def _registration(self, **overrides):
        args = dict(aum=1e8, participation_cap=0.05, adv_median=1.3e8, sigma_active=0.07,
                    rho_active=0.2, periods=82, target_effect=0.02)
        args.update(overrides)
        return H.pool_registration(**args)

    def test_registered_value_is_the_max_of_the_two_floors(self):
        record = self._registration()
        self.assertEqual(record["components"]["capacity"]["n"], 16)
        self.assertEqual(record["components"]["detection"]["n"], 4)
        self.assertEqual(record["registered_top_n"], 16)

    def test_detection_can_bind(self):
        # 目标逼近 rho 地板（0.677%/期）时，检出下界会反超容量下界
        record = self._registration(target_effect=0.014)
        detection = record["components"]["detection"]["n"]
        self.assertGreater(detection, record["components"]["capacity"]["n"])
        self.assertEqual(record["registered_top_n"], detection)

    def test_hash_binds_every_input(self):
        base = self._registration()["registration_hash"]
        self.assertNotEqual(base, self._registration(aum=2e8)["registration_hash"])
        self.assertNotEqual(base, self._registration(target_effect=0.03)["registration_hash"])
        self.assertNotEqual(base, self._registration(adv_median=2e8)["registration_hash"])

    def test_cap_truncates_and_warns(self):
        record = self._registration(n_cap=8)
        self.assertEqual(record["registered_top_n"], 8)
        self.assertTrue(record["truncated"])
        self.assertIn("truncated_by_cap", record["warnings"])
        self.assertEqual(record["components"]["lower_bound"], 16)

    def test_unreachable_detection_only_warns(self):
        record = self._registration(rho_active=0.5, target_effect=0.002)
        self.assertIn("detection_target_unreachable", record["warnings"])
        self.assertEqual(record["registered_top_n"], record["components"]["capacity"]["n"])

    def test_verify_reports_mismatch_without_guessing(self):
        record = self._registration()
        hit = H.verify(16, record)
        self.assertTrue(hit["registered"])
        self.assertTrue(hit["match"])
        miss = H.verify(6, record)
        self.assertFalse(miss["match"])
        self.assertEqual(miss["reason_code"], "top_n_differs_from_registration")
        none = H.verify(6, None)
        self.assertFalse(none["registered"])
        self.assertIsNone(none["match"])

    def test_note_is_none_without_registration(self):
        self.assertIsNone(H.note(6, None))

    def test_load_rejects_tampered_hash(self):
        record = self._registration()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reg.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            self.assertEqual(H.load(path)["registered_top_n"], record["registered_top_n"])
            record["registered_top_n"] += 1
            path.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaises(ValueError):
                H.load(path)

    def test_env_registration_is_none_by_default(self):
        saved = os.environ.pop("FUXI_TOP_N_REGISTRATION_FILE", None)
        try:
            self.assertIsNone(H.env_registration())
        finally:
            if saved is not None:
                os.environ["FUXI_TOP_N_REGISTRATION_FILE"] = saved


class ResolutionTests(unittest.TestCase):
    def test_identified_selection_is_not_a_plateau(self):
        out = H.resolution([6] * 40, [3000] * 40, [5000] * 40, 6)
        self.assertFalse(out["plateau"])
        self.assertEqual(out["reason_code"], "selection_identified_at_declared_n")
        self.assertEqual(out["expansion_ratio"], 1.0)

    def test_relative_expansion_is_a_plateau(self):
        out = H.resolution([128] * 40, [900] * 40, [5000] * 40, 6)
        self.assertTrue(out["plateau"])
        self.assertTrue(out["A_relative"])

    def test_absolute_breadth_catches_what_relative_cannot(self):
        # top_n 接近池规模时倍数判据失效：pool=20、持仓 10 只，比值只有 1.67x
        out = H.resolution([10] * 40, [20] * 40, [20] * 40, 6)
        self.assertFalse(out["A_relative"])
        self.assertTrue(out["B_absolute"])
        self.assertTrue(out["plateau"])

    def test_low_resolution_scores_are_a_plateau(self):
        out = H.resolution([6] * 40, [4] * 40, [5000] * 40, 6)
        self.assertFalse(out["R_readable"])
        self.assertTrue(out["plateau"])

    def test_series_must_align(self):
        with self.assertRaises(ValueError):
            H.resolution([6, 6], [5], [5000, 5000], 6)

    def test_measure_series_from_mapping_rows(self):
        rows = {"d1": {"a": 3.0, "b": 2.0, "c": 1.0}, "d2": {"a": 3.0, "b": 2.0, "c": 1.0}}
        out = H.measure_series(rows, 1)
        self.assertEqual(out["median_holdings"], 1)
        self.assertEqual(out["median_pool"], 3)
        self.assertFalse(out["plateau"])

    def test_measure_series_skips_missing_scores(self):
        rows = {"d1": {"a": 3.0, "b": None, "c": None}, "d2": {"a": 1.0, "b": None, "c": None}}
        out = H.measure_series(rows, 1)
        self.assertEqual(out["median_pool"], 3)     # 池规模按 universe 计，不按有值个数
        self.assertEqual(out["median_distinct_scores"], 1)


class ModeTests(unittest.TestCase):
    def test_defaults_are_note_and_off(self):
        saved = {k: os.environ.pop(k, None) for k in ("FUXI_TOP_N_PROTOCOL", "FUXI_TOP_N_BAND")}
        try:
            self.assertEqual(H.protocol_mode(), "note")
            self.assertEqual(H.band_mode(), "off")
        finally:
            for key, value in saved.items():
                if value is not None:
                    os.environ[key] = value

    def test_unknown_mode_fails_loudly(self):
        saved = os.environ.get("FUXI_TOP_N_PROTOCOL")
        os.environ["FUXI_TOP_N_PROTOCOL"] = "maybe"
        try:
            with self.assertRaises(ValueError):
                H.protocol_mode()
        finally:
            if saved is None:
                os.environ.pop("FUXI_TOP_N_PROTOCOL", None)
            else:
                os.environ["FUXI_TOP_N_PROTOCOL"] = saved


class ProtocolTests(unittest.TestCase):
    def test_nothing_when_everything_matches(self):
        self.assertEqual(H.protocol_problems({"match": True}, {"plateau": False}, None, "off"), [])

    def test_registration_mismatch_is_reported_first(self):
        problems = H.protocol_problems({"match": False}, {"plateau": True}, None, "off")
        self.assertEqual(problems, ["top_n_differs_from_registration", "top_n_selection_unidentifiable"])

    def test_band_only_escalates_when_it_is_itself_enforced(self):
        band = {"stable": False}
        self.assertNotIn("top_n_band_unstable", H.protocol_problems(None, None, band, "note"))
        self.assertIn("top_n_band_unstable", H.protocol_problems(None, None, band, "enforce"))

    def test_missing_registration_is_not_a_problem(self):
        self.assertEqual(H.protocol_problems(None, None, None, "off"), [])


if __name__ == "__main__":
    unittest.main()
