# -*- coding: utf-8 -*-
"""
JQ 回测反馈回填: jq_kns_shrinkage_v2 (KNS 收缩合成策略, 10 可复现量价因子)
回测区间 2022-01-01 ~ 2026-09-30, 累计收益 73.41%, Sharpe 0.408, maxDD 21.85%
信号层: COMPOSITE ICmean=+0.0984, ICIR=+0.7258 (全程稳定为正, KNS 权重方向正确)
本脚本按 P-001 要求注入每因子真实 JQ 截面 IC/ICIR + composite 收益,
形成 R→G→E→D→JQ→D+ 闭环。因子 jq_return/jq_sharpe 不填(合成策略成分, 无独立组合回测)。
"""
import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))  # E:/quant (fuxi_v1 包)

from ralph_loop import RalphLoop
from fuxi_v1.governance import governed_writer

WORKSPACE = Path(__file__).parent.parent.parent  # E:/quant

# 10 因子 JQ 截面 IC/ICIR (日志最后半年报 n=233, 2026-08-03)
# 注意: 9 个因子原生方向为负 IC, 仅 ret_open_2d 正; KNS 收缩自动学习方向 → COMPOSITE 正 IC
factors = [
    {"factor_name": "rev_5d",       "formula": "close.pct_change(5)",                          "jq_ic": -0.0392, "jq_icir": -0.2347, "paradigm": "technical", "category": "短期反转"},
    {"factor_name": "maxret_20",    "formula": "close.rolling(20).max()/close.shift(20)-1",   "jq_ic": -0.0884, "jq_icir": -0.5759, "paradigm": "technical", "category": "最大收益反转"},
    {"factor_name": "vpt",          "formula": "(close.diff()/close.shift(1)*volume).cumsum()", "jq_ic": -0.0718, "jq_icir": -0.4892, "paradigm": "technical", "category": "量价趋势"},
    {"factor_name": "davol_20",     "formula": "(close*volume).rolling(20).mean()",            "jq_ic": -0.0677, "jq_icir": -0.4434, "paradigm": "technical", "category": "成交额"},
    {"factor_name": "volume_ratio", "formula": "volume.rolling(5).mean()/volume.rolling(20).mean()", "jq_ic": -0.0130, "jq_icir": -0.1168, "paradigm": "technical", "category": "量比"},
    {"factor_name": "bull_power",   "formula": "(high-close)/(high-low)",                      "jq_ic": -0.0649, "jq_icir": -0.3950, "paradigm": "technical", "category": "多头力量"},
    {"factor_name": "skew_20",      "formula": "close.pct_change().rolling(20).skew()",        "jq_ic": -0.0373, "jq_icir": -0.3855, "paradigm": "technical", "category": "收益偏度"},
    {"factor_name": "vol_std_20",   "formula": "volume.rolling(20).std()",                     "jq_ic": -0.0879, "jq_icir": -0.6312, "paradigm": "technical", "category": "量能波动"},
    {"factor_name": "vol_change",   "formula": "volume.rolling(5).mean()/volume.rolling(20).mean()-1", "jq_ic": -0.0537, "jq_icir": -0.4603, "paradigm": "technical", "category": "量能变化"},
    {"factor_name": "ret_open_2d",  "formula": "(open/close.shift(1)-1).rolling(2).mean()",    "jq_ic": +0.0247, "jq_icir": +0.2733, "paradigm": "technical", "category": "开盘动量"},
]

result = {
    "batch_id": "jq_kns_shrinkage_v2_20261025",
    "composite_return": 73.41,
    "composite_sharpe": 0.408,
    "composite_maxdd": 21.85,
    "factors": factors,
}

if __name__ == "__main__":
    ralph = RalphLoop()
    with governed_writer(WORKSPACE, action='feedback', trigger='manual') as identity:
        out = ralph.jq_feedback(result, update_lane=True)
    print("\n===== D+ 闭环返回 =====")
    print(json.dumps(out, ensure_ascii=False, default=str, indent=2))
