import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "factor_alchemy"))

import reward_guard  # noqa: E402


class MabBridgeCvFamilyTests(unittest.TestCase):
    """2026-11-14 扩表：cv 家族与 std 归一到「波动率适应」，复合名仍按 token 命中。"""

    @classmethod
    def setUpClass(cls):
        reward_guard._bridge_cache = None

    def test_cv5_neg_rank_is_mapped(self):
        out = reward_guard.normalize_direction("cv5_neg_rank")
        self.assertEqual(out["paradigm"], "波动率适应")
        self.assertIn(out["via"], ("exact_archetype", "keyword"))

    def test_cv_variants_and_std_map_to_volatility(self):
        for name in ("cv2_neg_rank", "cv10_neg_rank", "cv20_neg_rank_div_std5", "close_std_rank", "cv3_neg_rank"):
            out = reward_guard.normalize_direction(name)
            self.assertEqual(out["paradigm"], "波动率适应", name)
            self.assertIn(out["via"], ("exact_archetype", "keyword"), name)

    def test_existing_keywords_unchanged(self):
        self.assertEqual(reward_guard.normalize_direction("turnover_delta5_over_std20_neg")["paradigm"],
                         "流动性×微观结构")
        self.assertEqual(reward_guard.normalize_direction("reversal_ret20_amount_high_composite")["paradigm"],
                         "动量反转")
        self.assertEqual(reward_guard.normalize_direction("momentum_20")["paradigm"], "动量")

    def test_second_round_expansion_maps_jq_families(self):
        cases = {
            "ret10_neg_rank": "动量反转",
            "ret20_logrev_amount_high_composite": "动量反转",
            "ret20_square_rev_amount_high_composite": "动量反转",
            "ret20_mom_times_volratio_neg": "动量",
            "microcap_flat_composite": "流动性×微观结构",
        }
        for name, want in cases.items():
            self.assertEqual(reward_guard.normalize_direction(name)["paradigm"], want, name)

    def test_rev_takes_priority_over_price(self):
        out = reward_guard.normalize_direction("ret20_rev_amount_zscore_price_composite")
        self.assertEqual(out["paradigm"], "动量反转")
        self.assertEqual(out["matched"], "rev")

    def test_unknown_family_still_unmapped(self):
        out = reward_guard.normalize_direction("size_value_lowprice_tech")
        self.assertIsNone(out["paradigm"])
        self.assertEqual(out["via"], "unmapped")

    def test_chinese_name_is_direct(self):
        out = reward_guard.normalize_direction("波动率适应")
        self.assertEqual(out["via"], "direct")
        self.assertEqual(out["paradigm"], "波动率适应")


if __name__ == "__main__":
    unittest.main()
