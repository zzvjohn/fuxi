# -*- coding: utf-8 -*-
"""E 道幸存候选 3 因子 → D+ 反馈注入 (2026-10-21)

背景
----
factor_mining 侧 NSGA-II + GFlowNet 产出 210 个候选, 仅 3 个穿过 E1-E4;
用户对 3 个幸存候选手写 JQ 单因子回测 (2021-01-01~2026-09-30, 290 周),
读取组合收益/Sharpe/maxDD, 并从 E:/log/jq_e_channel_cand{0,1,2}.txt 提取
per-factor 滞后 Rank IC/ICIR。本脚本把 3 个候选的 JQ 真相源注入
Experience Memory (form_from_jq) + Trajectory Logger (轨迹回填), 补全 R→G→E→D→JQ→D+ 闭环。

三候选 (GFlowNet 产出, 逐位对齐 factor_alchemy/factors/{size,advanced_technical,turnover,value}.py):
  cand0 add(ln_mcap, atr_14)          : ln_mcap=cs_zscore(-log(mcap)), atr_14=-ATR14/close
  cand1 ts_zscore(abnormal_turnover)  : base=cs_zscore(行业均值-自身), composite=ts_zscore(base)
  cand2 ts_zscore(sp)                 : base=cs_zscore(1/ps_ttm), composite=ts_zscore(base)

⚠️ 关键裁决 (见 root_cause): cand0 的 335% 大部分是小市值 beta 而非 alpha
   (量纲不对称 ln_mcap:atr_14≈30:1、ICIR 0.205 三者最低、2024 微盘崩盘后 ICIR 跌至 0.092),
   四档门 (ret>50 & Sharpe>0.4) 会把它标 JQ_PASSED —— 这是「收益=beta 被误标 alpha」的
   已知门控盲区, 与 cand1 (最干净 alpha) 被判 JQ_MARGINAL 形成对照。
"""
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # e:/quant
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

PERIOD = "2021-01-01~2026-09-30"

# 用户聚宽读数 (累计收益% / Sharpe / maxDD%)
RESULTS = {
    "e_channel_cand0_add_ln_mcap_atr14": (335.56, 0.987, 41.13),
    "e_channel_cand1_tszscore_abn_turnover": (63.75, 0.256, 29.24),
    "e_channel_cand2_tszscore_sp": (99.94, 0.421, 30.42),
}

# per-factor 滞后 Rank IC/ICIR (从 E:/log/jq_e_channel_cand{0,1,2}.txt 提取, 290 周)
JQ_IC = {
    "e_channel_cand0_add_ln_mcap_atr14": dict(ic=0.0424, icir=0.205, ic_pos=0.590),
    "e_channel_cand1_tszscore_abn_turnover": dict(ic=0.0539, icir=0.625, ic_pos=0.745),
    "e_channel_cand2_tszscore_sp": dict(ic=0.0536, icir=0.417, ic_pos=0.648),
}

META = {
    "e_channel_cand0_add_ln_mcap_atr14": dict(
        formula="add(ln_mcap, atr_14)",
        paradigm="size_lowvol",
        category="量价-小市值×低波动",
        operators=["add", "cs_zscore", "log", "atr"],
        mechanism="对数市值(小市值) + 14日ATR(低波动) 等权相加, 做多「小市值+低波动」",
    ),
    "e_channel_cand1_tszscore_abn_turnover": dict(
        formula="ts_zscore(abnormal_turnover)",
        paradigm="turnover_abnormal",
        category="量价-行业相对换手",
        operators=["ts_zscore", "cs_zscore", "sub", "rolling_mean"],
        mechanism="行业均值 - 自身20日均换手 的截面zscore, 再逐股时序zscore (行业相对低换手)",
    ),
    "e_channel_cand2_tszscore_sp": dict(
        formula="ts_zscore(sp)",
        paradigm="value_sp",
        category="价值-市销率",
        operators=["ts_zscore", "cs_zscore", "div"],
        mechanism="S/P(=1/市销率TTM) 截面zscore 再逐股时序zscore (做多相对自身历史更便宜的股票)",
    ),
}


def _verdict(ret, sr):
    if ret > 50 and sr > 0.4:
        return "JQ_PASSED"
    if ret < -20 or sr < -0.5:
        return "JQ_FAILED"
    if ret < 0:
        return "JQ_WEAK_NEGATIVE"
    return "JQ_MARGINAL"


def build_payload():
    factors = []
    for name, (ret, sr, mdd) in RESULTS.items():
        m = META[name]
        e = JQ_IC[name]
        verdict = _verdict(ret, sr)
        contribution = "positive" if verdict == "JQ_PASSED" else (
            "negative" if ret < 0 else "neutral")

        # 逐候选的诚实根因
        if name == "e_channel_cand0_add_ln_mcap_atr14":
            root_cause = (
                "%s: 累计 +%.2f%% / Sharpe %.3f / maxDD %.2f%% (%s, 290 周)。"
                "⚠️ 高收益主要来自【小市值 beta】而非选股 alpha: "
                "(1) ln_mcap(截面zscore, ±2~3) 与 atr_14(原始比, ~0.02~0.05) 量纲不对称≈30:1, "
                "composite 被市值项绝对主导; "
                "(2) JQ 周频 Rank IC %.4f / ICIR %.3f / IC>0 %.1f%% 三者最低, 与小盘股"
                "「截面排序信息少但绝对收益高」的 beta 指纹一致; "
                "(3) 分年 ICIR 逐年衰减 (2021 0.326→2024 0.092→2026 0.184), 微盘崩盘后 alpha 近乎消失。"
                "结论: 四档门因 ret>50%%&Sharpe>0.4 标为 %s, 但不得作为 alpha 直接入生产, "
                "必须先做市值中性化(对 ln_mcap 回归取残差)复测残差 alpha 是否为正且稳定。"
                % (verdict, ret, sr, mdd, PERIOD, e["ic"], e["icir"], e["ic_pos"] * 100, verdict)
            )
        elif name == "e_channel_cand1_tszscore_abn_turnover":
            root_cause = (
                "%s: 累计 +%.2f%% / Sharpe %.3f / maxDD %.2f%% (%s, 290 周)。"
                "【三者中最干净的 alpha】: JQ 周频 Rank IC %.4f / ICIR %.3f / IC>0 %.1f%%, "
                "ICIR 三者最高; 分年 ICIR 6 年全正且逐年增强 (2021 0.648→2026 0.820, +IC%% 72%%→82%%), "
                "且无市值 beta。Sharpe 仅 %.3f 是因为不含 beta —— 这正是「可叠加 alpha」该有的样子, "
                "叠加进多因子组合不会重复暴露市值。"
                "结论: 四档门因 Sharpe<0.4 判 %s, 但这是门控「重绝对收益、轻截面信息」的盲区, "
                "从截面 alpha 质量看应优先考虑, 建议进入生产候选池 (而非被 MARGINAL 拦下)。"
                % (verdict, ret, sr, mdd, PERIOD, e["ic"], e["icir"], e["ic_pos"] * 100, sr, verdict)
            )
        else:
            root_cause = (
                "%s: 累计 +%.2f%% / Sharpe %.3f / maxDD %.2f%% (%s, 290 周)。"
                "价值因子 (S/P=1/市销率TTM 时序zscore): JQ 周频 Rank IC %.4f / ICIR %.3f / IC>0 %.1f%%。"
                "分年 ICIR 2021 失效 (0.204, 成长牛) → 2022 后稳定 (0.37~0.60), 与市值弱相关, "
                "属低相关备选, 但需注意风格轮动风险。"
                "结论: 四档门判 %s; 可作为低相关价值备选, 叠加时需评估与现有价值因子的冗余。"
                % (verdict, ret, sr, mdd, PERIOD, e["ic"], e["icir"], e["ic_pos"] * 100, verdict)
            )

        factors.append({
            "factor_name": name,
            "formula": m["formula"],
            "hypothesis": "%s (%s): %s" % (name, m["paradigm"], m["mechanism"]),
            "paradigm": m["paradigm"],
            "category": m["category"],
            "operators_used": m["operators"],
            "local_ic": None,   # E1-E4 本地读数本轮未复抽, 诚实置 None
            "local_icir": None,
            "jq_return": ret,
            "jq_sharpe": sr,
            "jq_maxdd": mdd,
            "jq_ic": e["ic"],
            "jq_icir": e["icir"],
            "jq_ic_pos": e["ic_pos"],
            "jq_backtest_period": PERIOD + " (290 周)",
            "jq_composite_contribution": contribution,
            "root_cause": root_cause,
            "source": "e_channel_gflownet_jq",
        })

    rets = [f["jq_return"] for f in factors]
    srs = [f["jq_sharpe"] for f in factors]
    mdds = [f["jq_maxdd"] for f in factors]
    return {
        "batch_id": "e_channel_gflownet_3cand_%s" % datetime.now().strftime("%Y%m%d_%H%M%S"),
        "timestamp": datetime.now().isoformat(),
        # 3 条相互独立单因子回测读数的算术均值, 非组合净值 (仅用于 composite_assessment 标签)
        "composite_return": round(sum(rets) / len(rets), 2),
        "composite_sharpe": round(sum(srs) / len(srs), 4),
        "composite_maxdd": round(sum(mdds) / len(mdds), 2),
        "composite_note": "composite = 3 条独立单因子回测读数的算术均值, 非组合净值",
        "factors": factors,
    }


def main():
    payload = build_payload()
    print("=" * 76)
    print("  D+ 批量反馈: E 道幸存候选 3 因子 (GFlowNet 产出, JQ 真相源)")
    print("=" * 76)
    print("  batch_id: %s" % payload["batch_id"])
    print("  composite(算术均值): %+.2f%% / Sharpe %+.3f / maxDD %.2f%%"
          % (payload["composite_return"], payload["composite_sharpe"], payload["composite_maxdd"]))
    print("-" * 76)
    for f in payload["factors"]:
        print("  %-38s %+7.2f%% SR%+6.3f MDD%5.2f%% | JQ IC %+.4f/ICIR %.3f (IC>0 %.1f%%)"
              % (f["factor_name"], f["jq_return"], f["jq_sharpe"], f["jq_maxdd"],
                 f["jq_ic"], f["jq_icir"], f["jq_ic_pos"] * 100))

    from fuxi_v1.governance import governed_writer, find_workspace
    from experience_memory import get_memory
    from ralph_loop import RalphLoop

    workspace = find_workspace(__file__)
    with governed_writer(workspace, "feedback", trigger="manual"):
        memory = get_memory()
        rl = RalphLoop(memory=memory)
        result = rl.jq_feedback(jq_backtest_result=payload)

    print("\n=== D+ 反馈结果 ===")
    for k, v in result.items():
        if isinstance(v, dict):
            print("  %s: %s" % (k, json.dumps(v, ensure_ascii=False)[:300]))
        else:
            print("  %s: %s" % (k, v))

    receipt = ROOT / "data" / ("dplus_e_channel_3cand_%s.json"
                               % datetime.now().strftime("%Y%m%d_%H%M%S"))
    receipt.write_text(json.dumps({"payload": payload, "result": result},
                                  ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n  receipt: %s" % receipt)


if __name__ == "__main__":
    main()
