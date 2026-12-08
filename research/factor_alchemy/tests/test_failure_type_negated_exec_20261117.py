# -*- coding: utf-8 -*-
"""2026-11-17 用户批准：失败分型「否定/零笔执行句式」回归测试。

背景：`experience_memory.classify_failure_type()` 先用关键词正则判 execution，
D+ 根因文本「…委托失败 **0 笔**」会命中 `_EXECUTION_PAT` 的「委托」，把纯组合/
成本失败（2026-11-16 的 537cd333：-61.82%、0 笔委托失败）误分为 execution。
修复：判定前先剥离「委托失败 0 笔 / 无委托失败 / 0 笔下单失败」等否定句式。
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research" / "factor_alchemy"))
sys.path.insert(0, str(ROOT))

import experience_memory as em  # noqa: E402


class NegatedExecutionPhrasingTests(unittest.TestCase):
    def test_zero_order_failures_not_execution(self):
        cases = [
            "JQ 回测：委托失败 0 笔，组合收益 -61.82%，IC 轨过而组合轨不过",
            "订单委托失败 0 笔；滑点 12bp、换手 0.88 造成成本拖累",
            "0 笔下单失败，超额收益为负",
            "无委托失败记录，收益 -59.89%",
            "成交异常 0 次，ICIR 0.3104",
        ]
        for text in cases:
            self.assertNotEqual(em.classify_failure_type(text), "execution", text)

    def test_zero_order_failures_with_cost_words_is_cost(self):
        self.assertEqual(
            em.classify_failure_type("委托失败 0 笔；高换手 0.88 × 成本 12bp 拖累"),
            "cost",
        )

    def test_zero_order_failures_without_cost_words_falls_through(self):
        self.assertIn(
            em.classify_failure_type("委托失败 0 笔；ICIR 0.3104，超额收益 -74.58%"),
            ("economic", "config", "data", "unknown"),
        )

    def test_real_execution_failures_still_execution(self):
        cases = [
            "委托全部失败 5700 笔（撮合拒绝）",
            "下单 1674 笔中 5700 笔失败，数量不能小于 100",
            "委托失败 12 笔：科创板市价单需要指定保护限价",
            "撮合拒绝：停牌复牌导致买不进",
        ]
        for text in cases:
            self.assertEqual(em.classify_failure_type(text), "execution", text)

    def test_cost_precedence_unchanged(self):
        self.assertEqual(em.classify_failure_type("高换手 0.88，滑点 12bp，成本拖累"), "cost")


if __name__ == "__main__":
    unittest.main()
