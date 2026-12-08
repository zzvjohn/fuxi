# -*- coding: utf-8 -*-
"""
D+ 反馈触发（第二批）：将 7 个 JQ standalone（v2.0 每日闭环 preferred_horizon
h10/h20 频率适配版）的真实回测结果注入 Experience Memory + Trajectory Logger。

批次：fuxi_jq_standalone_horizon_adapt_20261028
7 因子：8ce817f6 / acfd9f04 / d5c8d8ce / 5be4a011 / 04141d48 / 8625a064 / 68cedf84
口径：纯因子 rank 驱动选股；调仓频率按 preferred_horizon（h10=120 截面 / h20=60 截面）。

🔴 重要口径警示（写入 notes，供后续消费方识别）：
  本轮 7 因子的 JQ 回测全部跑在 ledger_v1 认证快照的 64 只「主板」股票池上
  （32 深主板 000xxx + 32 沪主板 600xxx，零创业板 300 / 零科创板 688 / 零北交所）。
  snapshot.provenance.selection = "first-session main-board code order; no future selection"
  且 snapshot.quality.universe_certified = false。即：这些 IC/ICIR/收益是「64 主板股
  代码序子集」上的结果，**非全市场验证**，达标结论受限于该 tiny universe，
  不得外推到全市场。这是研究侧快照的已知口径边界，非 JQ 代码生成 bug。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ralph_loop import RalphLoop
from fuxi_v1.governance import governed_writer, find_workspace

jq_result = {
    "batch_id": "fuxi_jq_standalone_horizon_adapt_20261028",
    "composite_return": 80.54,
    "composite_sharpe": 0.562,
    "composite_maxdd": 32.50,
    "notes": (
        "7 个单因子 standalone（纯因子 rank 选股，preferred_horizon h10/h20，"
        "2021-01~2026-06）。composite 为 7 因子等权平均仅供参考，真实 alpha 以 per-factor IC/ICIR 为准。"
        "🔴 universe 口径警示：全部跑在 ledger_v1 快照的 64 只主板股池（32 深主板+32 沪主板，"
        "零创业板/科创板/北交所），snapshot.selection='first-session main-board code order'，"
        "universe_certified=false。达标结论仅限该 tiny universe，非全市场验证。"
    ),
    "factors": [
        {
            "factor_name": "factor_8ce817f6",
            "formula": "add(rank(div(rank(neg(rank(return(close,10)))),square(volume))),rank(div(rank(div(rank(neg(rank(return(close,10)))),square(volume))),rank(low))))",
            "hypothesis": "10日短期反转经成交量平方归一，叠加低价的同构复合，捕捉反转×量能×价位的交叉结构",
            "paradigm": "short_reversal_volume_composite",
            "category": "量价-短期反转×成交量复合(GA combine)",
            "operators_used": ["add", "rank", "div", "neg", "return", "square", "volume", "low", "close"],
            "jq_return": 61.09,
            "jq_sharpe": 0.470,
            "jq_maxdd": 51.62,
            "jq_ic": 0.0793,
            "jq_icir": 0.3834,
            "jq_ic_pos": 0.6917,
            "jq_plus_ic_pct": 0.6917,
            "jq_ic_n": 120,
            "jq_backtest_period": "2021-01~2026-06 (h10, 120 截面)",
            "jq_composite_contribution": "positive",
            "root_cause": "JQ_PASSED: +61.09%/Sharpe 0.470/maxDD 51.62%。Rank IC 0.0793/ICIR 0.3834/+IC% 69.17% (n=120) 双达标(ICIR>=0.3 且 +IC%>=55%)。🔴 注意：64 主板股池口径，非全市场。",
            "source": "fuxi_jq_standalone_horizon_adapt",
        },
        {
            "factor_name": "factor_acfd9f04",
            "formula": "div(rank(neg(rank(div(std(close,10),mean(close,10))))),rank(amount))",
            "hypothesis": "10日波动率变异系数(波动率/均价)截面排名取负，除以成交额排名，捕捉低波动×低流动性反转",
            "paradigm": "volatility_cv_liquidity",
            "category": "量价-波动率CV×成交额(GA refine)",
            "operators_used": ["div", "rank", "neg", "std", "mean", "amount", "close"],
            "jq_return": 105.78,
            "jq_sharpe": 0.731,
            "jq_maxdd": 32.15,
            "jq_ic": 0.0736,
            "jq_icir": 0.4001,
            "jq_ic_pos": 0.65,
            "jq_plus_ic_pct": 0.65,
            "jq_ic_n": 120,
            "jq_backtest_period": "2021-01~2026-06 (h10, 120 截面)",
            "jq_composite_contribution": "positive",
            "root_cause": "JQ_PASSED: +105.78%/Sharpe 0.731/maxDD 32.15%。Rank IC 0.0736/ICIR 0.4001/+IC% 65.0% (n=120) 双达标。本批收益第二高。🔴 64 主板股池口径。",
            "source": "fuxi_jq_standalone_horizon_adapt",
        },
        {
            "factor_name": "factor_d5c8d8ce",
            "formula": "add(rank(div(rank(log(rank(return(close,10)))),square(volume))),rank(div(rank(div(rank(neg(rank(return(close,10)))),square(volume))),rank(low))))",
            "hypothesis": "10日反转(log)经成交量归一，叠加低价反转复合，捕捉反转×量能×价位的非对称结构",
            "paradigm": "reversal_log_volume_composite",
            "category": "量价-反转log×成交量复合(GA refine)",
            "operators_used": ["add", "rank", "div", "log", "return", "square", "neg", "volume", "low", "close"],
            "jq_return": 56.06,
            "jq_sharpe": 0.463,
            "jq_maxdd": 48.76,
            "jq_ic": 0.0786,
            "jq_icir": 0.4094,
            "jq_ic_pos": 0.6833,
            "jq_plus_ic_pct": 0.6833,
            "jq_ic_n": 60,
            "jq_backtest_period": "2021-01~2026-06 (h20, 60 截面)",
            "jq_composite_contribution": "positive",
            "root_cause": "JQ_PASSED: +56.06%/Sharpe 0.463/maxDD 48.76%。Rank IC 0.0786/ICIR 0.4094/+IC% 68.33% (n=60) 双达标。🔴 64 主板股池口径。",
            "source": "fuxi_jq_standalone_horizon_adapt",
        },
        {
            "factor_name": "factor_5be4a011",
            "formula": "neg(rank(div(sub(max(high,5),min(low,5)),close)))",
            "hypothesis": "日内振幅压缩：5日最高价与最低价之差除以收盘价，排名取负，捕捉低波动聚集后的方向选择",
            "paradigm": "intraday_range_compression",
            "category": "量价-日内振幅压缩(LLM)",
            "operators_used": ["neg", "rank", "div", "sub", "max", "min", "high", "low", "close"],
            "jq_return": 25.03,
            "jq_sharpe": 0.329,
            "jq_maxdd": 22.19,
            "jq_ic": 0.0539,
            "jq_icir": 0.2735,
            "jq_ic_pos": 0.5833,
            "jq_plus_ic_pct": 0.5833,
            "jq_ic_n": 120,
            "jq_backtest_period": "2021-01~2026-06 (h10, 120 截面)",
            "jq_composite_contribution": "neutral",
            "root_cause": "JQ_MARGINAL(淘汰): +25.03% 未过 50% 收益线。Rank IC 0.0539/ICIR 0.2735 未达 0.3 门槛(虽 +IC% 58.33% 达标)。日内振幅压缩信号纯因子口径下 ICIR 不足。🔴 64 主板股池口径。",
            "source": "fuxi_jq_standalone_horizon_adapt",
        },
        {
            "factor_name": "factor_04141d48",
            "formula": "div(rank(neg(rank(div(sub(max(high,5),min(low,5)),close)))),rank(high))",
            "hypothesis": "日内振幅压缩经高价归一，捕捉低波动×价格位置的交叉结构",
            "paradigm": "intraday_range_compression_price",
            "category": "量价-日内振幅压缩×价格(GA refine)",
            "operators_used": ["div", "rank", "neg", "sub", "max", "min", "high", "low", "close"],
            "jq_return": 201.84,
            "jq_sharpe": 0.948,
            "jq_maxdd": 26.97,
            "jq_ic": 0.0705,
            "jq_icir": 0.4104,
            "jq_ic_pos": 0.65,
            "jq_plus_ic_pct": 0.65,
            "jq_ic_n": 60,
            "jq_backtest_period": "2021-01~2026-06 (h20, 60 截面)",
            "jq_composite_contribution": "positive",
            "root_cause": "JQ_PASSED: +201.84%/Sharpe 0.948/maxDD 26.97%。Rank IC 0.0705/ICIR 0.4104/+IC% 65.0% (n=60) 双达标。本批收益最高、Sharpe 最强。🔴 64 主板股池口径。",
            "source": "fuxi_jq_standalone_horizon_adapt",
        },
        {
            "factor_name": "factor_8625a064",
            "formula": "add(rank(div(rank(div(rank(neg(rank(return(close,10)))),square(volume))),rank(low))),rank(close))",
            "hypothesis": "10日短期反转经成交量归一再经低价归一，叠加收盘价排名，捕捉反转×量能×价位的三重结构",
            "paradigm": "short_reversal_volume_close",
            "category": "量价-短期反转×成交量/收盘(GA refine)",
            "operators_used": ["add", "rank", "div", "neg", "return", "square", "low", "volume", "close"],
            "jq_return": 63.53,
            "jq_sharpe": 0.519,
            "jq_maxdd": 22.46,
            "jq_ic": 0.0664,
            "jq_icir": 0.3468,
            "jq_ic_pos": 0.6167,
            "jq_plus_ic_pct": 0.6167,
            "jq_ic_n": 120,
            "jq_backtest_period": "2021-01~2026-06 (h10, 120 截面)",
            "jq_composite_contribution": "positive",
            "root_cause": "JQ_PASSED: +63.53%/Sharpe 0.519/maxDD 22.46%。Rank IC 0.0664/ICIR 0.3468/+IC% 61.67% (n=120) 双达标。🔴 64 主板股池口径。",
            "source": "fuxi_jq_standalone_horizon_adapt",
        },
        {
            "factor_name": "factor_68cedf84",
            "formula": "neg(rank(div(std(close,2),mean(close,2))))",
            "hypothesis": "2日变异系数(波动率/均价)的截面排名取负，极短期低波动异象",
            "paradigm": "lowvol_reversal",
            "category": "量价-低波动(fixed)",
            "operators_used": ["neg", "rank", "div", "std", "mean", "close"],
            "jq_return": 50.45,
            "jq_sharpe": 0.473,
            "jq_maxdd": 23.34,
            "jq_ic": 0.0679,
            "jq_icir": 0.3953,
            "jq_ic_pos": 0.65,
            "jq_plus_ic_pct": 0.65,
            "jq_ic_n": 60,
            "jq_backtest_period": "2021-01~2026-06 (h20, 60 截面)",
            "jq_composite_contribution": "positive",
            "root_cause": "JQ_PASSED(频率适配修复): +50.45%/Sharpe 0.473/maxDD 23.34%。Rank IC 0.0679/ICIR 0.3953/+IC% 65.0% (n=60) 双达标。注：同一公式在 h5(239截面)下 ICIR 0.2519 未达标，h20 频率适配后 ICIR 0.3953 达标——频率适配让该低波动因子由淘汰转达标，需警惕 horizon 选择的前视/过拟合风险。🔴 64 主板股池口径。",
            "source": "fuxi_jq_standalone_horizon_adapt",
        },
    ],
}

if __name__ == "__main__":
    workspace = find_workspace(__file__)
    with governed_writer(workspace, "feedback", trigger="manual"):
        ralph = RalphLoop()
        result = ralph.jq_feedback(jq_result)

    print("\n" + "=" * 60)
    print("  D+ Feedback 完成 (horizon_adapt 7 因子)")
    print("  轨迹更新: %s" % result["trajectories_updated"])
    print("  硬禁止方向: +%s" % result["hard_forbidden_added"])
    print("  软负警告: +%s" % result.get("soft_warnings_added", 0))
    print("  JQ确认成功: +%s" % result["jq_success_confirmed"])
    print("  队列同步: %s" % result.get("jq_queue_synced", 0))
    print("=" * 60)
