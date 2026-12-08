# -*- coding: utf-8 -*-
"""2026-11-17 用户批准：E2 已交付清单匹配键收紧回归测试。

背景：`fuxi_v1/final_admission.py::_cid_keys()` 的第三档曾是 `cid[:10]`
（`factor_` + 3 hex），与**其他**因子的 16-hex 短 id 前缀碰撞 —— 2026-11-16 的
`factor_22d567db...` 被 2026-11-04 交付的 `factor_22d56e7375f248de` 误判为
`delivered_jq_repeat`。修复后只保留 全 id / [:26]（19 hex）/ [:23]（16 hex）。
"""
import json
import unittest
from pathlib import Path

import fuxi_v1.final_admission as fa

ROOT = Path(__file__).resolve().parents[2]
LOG_16 = ROOT / "data" / "jq_logs" / "2026-11-16" / "_parsed.json"
LOG_17 = ROOT / "data" / "jq_logs" / "2026-11-17" / "_parsed.json"
DELIVERED_SHORT_ID = "factor_22d56e7375f248de"  # 2026-11-04 delivered, 16 hex


class CidKeysTighteningTests(unittest.TestCase):
    def test_no_three_hex_key(self):
        keys = fa._cid_keys("factor_" + "a" * 64)
        self.assertEqual(keys, ["factor_" + "a" * 64, "factor_" + "a" * 19, "factor_" + "a" * 16])
        self.assertNotIn("factor_" + "a" * 3, keys)
        self.assertFalse(any(len(k) == 10 for k in keys))

    def test_short_id_keys_self_only(self):
        self.assertEqual(fa._cid_keys(DELIVERED_SHORT_ID), [DELIVERED_SHORT_ID])

    def test_cross_prefix_collision_impossible(self):
        # 旧键 factor_22d（delivered 短 id 的 [:10]）会让 64-hex 候选命中 16-hex 短 id；
        # 新键最短 23 字符，不再产生该碰撞。
        info = {"kind": "delivered_standalone", "batch": "20261104"}
        old_logic_index = {DELIVERED_SHORT_ID: info, DELIVERED_SHORT_ID[:10]: info}
        cid_22d567db = None
        if LOG_16.is_file():
            parsed16 = json.loads(LOG_16.read_text(encoding="utf-8"))
            for item in parsed16.values():
                if isinstance(item, dict) and str(item.get("factor_id", "")).startswith("factor_22d567db"):
                    cid_22d567db = item["factor_id"]
        cid = cid_22d567db or ("factor_22d567db" + "0" * 52)
        # 旧逻辑会命中（对照），新逻辑不命中
        self.assertIsNotNone(old_logic_index.get(cid[:10]))
        self.assertIsNone(fa._delivered_hit(old_logic_index, cid))
        self.assertIsNone(fa._delivered_hit({DELIVERED_SHORT_ID: info}, cid))

    def test_23char_prefix_still_matches(self):
        cid = "factor_" + "b" * 64
        idx = {"factor_" + "b" * 16: {"kind": "delivered_live", "batch": "20261117"}}
        self.assertIsNotNone(fa._delivered_hit(idx, cid))

    def test_real_index_no_short_keys_and_no_false_hit(self):
        if not LOG_16.is_file():
            self.skipTest("no 2026-11-16 jq_logs")
        idx = fa.delivered_jq_index(refresh=True)
        self.assertTrue(idx)
        # 旧隐患是 10 字符键（factor_ + 3 hex）；legacy 11-hex 短 id（18 字符）来自
        # 2026-10-21 的旧交付命名，不可能等于 64-hex 候选的 23 字符前缀，属无害。
        self.assertFalse([k for k in idx if len(k) == 10], "index must not carry 10-char keys")
        parsed16 = json.loads(LOG_16.read_text(encoding="utf-8"))
        cid_22d = [v["factor_id"] for v in parsed16.values()
                   if isinstance(v, dict) and str(v.get("factor_id", "")).startswith("factor_22d567db")]
        if cid_22d:
            hit = fa._delivered_hit(idx, cid_22d[0])
            if hit:
                # 若仍有命中，必须是同一因子（[:23] 前缀相等），不是 2026-11-04 的短 id
                self.assertNotIn("jq_standalone_20261104", str(hit.get("source", "")),
                                 "false positive: matched 16-hex short id")
        if LOG_17.is_file():
            parsed17 = json.loads(LOG_17.read_text(encoding="utf-8"))
            cid_127 = [v["factor_id"] for v in parsed17.values()
                       if isinstance(v, dict) and str(v.get("factor_id", "")).startswith("factor_127c4ab4")]
            if cid_127:
                hit = fa._delivered_hit(idx, cid_127[0])
                self.assertIsNotNone(hit, "127c4ab4 must still match its own delivered records")
                self.assertEqual(hit.get("kind"), "jq_return")


if __name__ == "__main__":
    unittest.main()
