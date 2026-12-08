# -*- coding: utf-8 -*-
"""
GFlowNet E 道 3 候选入库（2026-10-24）—— 修复「五臂产出 → 因子池」断链。

背景
----
factor_mining 侧 NSGA-II + GFlowNet 产出 210 候选，仅 3 个穿过 E1-E4（E 道幸存候选）。
这 3 个候选此前只注入 D+ 反馈闭环（Experience Memory + Trajectory Logger），
`jq_queue_synced=0` 未写回因子池 CSV —— 与其它臂（alpha_agent_v3_champion 等）
入库动作断链。本脚本把 3 候选登记进 data/unified_factor_pool.csv，补齐入库。

口径（2026-10-24 用户裁定）
----
- 用户追求【组合绝对收益】，beta 收益同样纳入目标；上实盘时单独注明适用市场条件即可。
- 因此 cand0（小市值 beta）不再标「不得入生产」，改为标注「beta 因子，实盘适用
  微盘/小市值风格市（2021-2023 有效，2024 微盘崩盘后 alpha 衰减）」。
- cand1（abnormal_turnover）为最干净 alpha（ICIR 0.625），cand2（sp）为低相关价值备选。

入库状态
----
- status = jq_done（已 JQ 验证；unified 池 build 只收 champion_seed，故 jq_done 仅登记、
  不触发 formula 求值 → 不污染 failed）。进 F 矩阵合成需展开 formula（依赖
  factor_alchemy 基础因子 ln_mcap/atr_14/abnormal_turnover/sp），见 logic 字段与新对话待办。
"""
import csv
from pathlib import Path

POOL = Path("e:/quant/data/unified_factor_pool.csv")

# 3 候选（数据源：data/dplus_e_channel_3cand_20261021_145609.json）
CANDS = [
    dict(
        name="gflownet_e_channel_cand0_add_ln_mcap_atr14",
        label="add(ln_mcap, atr_14)",
        category="量价-小市值×低波动",
        paradigm="size_lowvol",
        operators="add,cs_zscore,log,atr",
        formula="add(ln_mcap, atr_14)",
        hypothesis="对数市值(小市值) + 14日ATR(低波动) 等权相加, 做多「小市值+低波动」。"
                   "【beta 因子】收益主要来自小市值 beta 而非选股 alpha(ln_mcap:atr_14 量纲≈30:1);"
                   "实盘适用微盘/小市值风格市(2021-2023 有效, 2024 微盘崩盘后分年 ICIR 0.326→0.092 衰减),"
                   "上实盘须单独注明适用市场条件。",
        logic="ln_mcap=cs_zscore(-log(market_cap)); atr_14=-ATR14/close(TR=EMA(TR,14))。"
              "接入 factor_synthesis F 矩阵需展开: atr_14 用 high/low/close 直接展开, "
              "ln_mcap 用 env.circ_mv(流通市值) 代理 market_cap。",
        direction="1",
        jq_return="335.56", jq_sharpe="0.987", jq_maxdd="41.13",
        jq_ic="0.0424", jq_icir="0.205", jq_ic_pos="0.59", n_weeks=290,
    ),
    dict(
        name="gflownet_e_channel_cand1_tszscore_abn_turnover",
        label="ts_zscore(abnormal_turnover)",
        category="量价-行业相对换手",
        paradigm="turnover_abnormal",
        operators="ts_zscore,cs_zscore,sub,rolling_mean",
        formula="ts_zscore(abnormal_turnover)",
        hypothesis="行业均值 - 自身20日均换手 的截面zscore, 再逐股时序zscore(行业相对低换手)。"
                   "【最干净 alpha】ICIR 0.625 三者最高, 6 年分年全正且增强(0.648→0.820), 无市值 beta,"
                   "可叠加进多因子组合不重复暴露市值。",
        logic="abnormal_turnover = 实际换手 - 行业均值换手(factor_alchemy/turnover.py, 需 industry_map), "
              "再 rolling(20).mean(); 外层 ts_zscore。接入 F 矩阵需补行业分类字段 join。",
        direction="1",
        jq_return="63.75", jq_sharpe="0.256", jq_maxdd="29.24",
        jq_ic="0.0539", jq_icir="0.625", jq_ic_pos="0.745", n_weeks=290,
    ),
    dict(
        name="gflownet_e_channel_cand2_tszscore_sp",
        label="ts_zscore(sp)",
        category="价值-市销率",
        paradigm="value_sp",
        operators="ts_zscore,cs_zscore,div",
        formula="ts_zscore(sp)",
        hypothesis="S/P(=1/市销率TTM) 截面zscore 再逐股时序zscore(做多相对自身历史更便宜的股票)。"
                   "低相关价值备选; 2021 成长牛失效(ICIR 0.204), 2022 后稳定(0.37~0.60), 需注意风格轮动。",
        logic="sp = 1/ps_ttm(factor_alchemy/value.py, 需 valuation_data.ps_ttm)。"
              "接入 F 矩阵需补 ps_ttm 财务字段 join。",
        direction="1",
        jq_return="99.94", jq_sharpe="0.421", jq_maxdd="30.42",
        jq_ic="0.0536", jq_icir="0.417", jq_ic_pos="0.648", n_weeks=290,
    ),
]


def build_row(c: dict, fieldnames) -> list:
    ic = float(c["jq_ic"])
    icir = float(c["jq_icir"])
    ic_std = round(ic / icir, 6) if icir else ""
    row = {
        "name": c["name"], "label": c["label"], "round": "", "date": "2026-10-24",
        "daily_icir": "", "weekly_icir": c["jq_icir"], "ic_mean": c["jq_ic"],
        "+ic_pct": c["jq_ic_pos"], "decay_lambda": "", "fa_rank": "", "fa_selected": "",
        "ga_verdict": "", "v5b_verdict": "", "strategy2_verdict": "",
        "category": c["category"], "status": "jq_done", "icir": c["jq_icir"],
        "hypothesis": c["hypothesis"], "logic": c["logic"], "formula": c["formula"],
        "direction": c["direction"], "source": "e_channel_gflownet_jq",
        "exploration_basis": "gflownet", "ic_std": ic_std, "+ic%": c["jq_ic_pos"],
        "n_dates": str(c["n_weeks"]), "fa_trigger": "", "weekday": "", "error": "",
        "paradigm": c["paradigm"], "operators": c["operators"], "windows": "",
        "ic": c["jq_ic"], "jq_return": c["jq_return"], "jq_sharpe": c["jq_sharpe"],
        "jq_maxdd": c["jq_maxdd"], "jq_verified": "True",
    }
    return [str(row.get(f, "")) for f in fieldnames]


def main():
    pool = Path(POOL)
    rows = list(csv.reader(open(pool, encoding="utf-8-sig")))
    header = rows[0]
    # 去掉 BOM（csv.reader utf-8-sig 已剥，但保留原 header 参考）
    fieldnames = header
    existing = {r[fieldnames.index("name")] for r in rows[1:] if r}

    new_rows = []
    for c in CANDS:
        if c["name"] in existing:
            print(f"  skip(已存在): {c['name']}")
            continue
        new_rows.append(build_row(c, fieldnames))
        print(f"  add: {c['name']}  (jq_ret {c['jq_return']}%, ICIR {c['jq_icir']})")

    if not new_rows:
        print("  无新增，已全部入库。")
        return

    # 写回：保留 BOM + CRLF 与现有文件一致（用 utf-8-sig + newline='' + lineterminator 检测）
    # 直接追加到末尾，保持 header 不变
    with open(pool, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        for r in new_rows:
            w.writerow(r)

    print(f"  已入库 {len(new_rows)} 条 → {pool}")


if __name__ == "__main__":
    main()
