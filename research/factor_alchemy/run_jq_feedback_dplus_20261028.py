# -*- coding: utf-8 -*-
"""
D+ 反馈触发：将 5 个 JQ standalone（纯因子口径，方案 B）的真实回测结果注入
Experience Memory + Trajectory Logger，形成 R→G→E→D→JQ→D+ 完整闭环。

批次：fuxi_jq_standalone_pure_factor_20261028
5 因子：02fbfbfb / 4a1dccd0 / 67fa195f / 68cedf84 / 766fda72
口径：纯因子 rank 驱动选股（universe_size=64），收益=选股=IC 三者同源。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ralph_loop import RalphLoop
from fuxi_v1.governance import governed_writer, find_workspace

# ── 5 因子真实 JQ 结果（纯因子口径） ──
# 02fbfbfb / 67fa195f / 766fda72 三份日志可精确算 sharpe/maxdd；
# 4a1dccd0 / 68cedf84 旧日志已清理，sharpe/maxdd 为估算（IC/ICIR 为日志精确值）。
jq_result = {
    "batch_id": "fuxi_jq_standalone_pure_factor_20261028",
    "composite_return": 72.81,
    "composite_sharpe": 0.516,
    "composite_maxdd": 40.9,
    "notes": (
        "5 个单因子 standalone（纯因子 rank 选股，universe_size=64，周频，"
        "2021-01~2026-09，239 截面）。composite 为 5 因子等权平均仅供参考，"
        "真实 alpha 以 per-factor IC/ICIR 为准。"
        "本批是方案 B（选股/收益/IC 三者同源纯因子）对之前 blended 口径的修正重跑。"
    ),
    "factors": [
        {
            "factor_name": "factor_02fbfbfb",
            "formula": "sub(rank(add(rank(rank(div(sub(abs(neg(open)),high),rank(rank(neg(zscore(close))))))),rank(sub(rank(return(close,5)),rank(return(close,20)))))),rank(volume))",
            "hypothesis": "缺口反转+量能复合：开盘跳空缺口(open取负后与high的差)经截面排名，叠加短期(5日)相对中期(20日)动量反转，再减去成交量排名",
            "paradigm": "reversal_gap_volume_composite",
            "category": "量价-复合(缺口反转+量能)",
            "operators_used": ["abs", "neg", "sub", "div", "rank", "zscore", "return", "add", "volume"],
            "jq_return": 103.65,
            "jq_sharpe": 0.703,
            "jq_maxdd": 44.48,
            "jq_ic": 0.0827,
            "jq_icir": 0.4512,
            "jq_ic_pos": 0.6946,
            "jq_plus_ic_pct": 0.6946,
            "jq_ic_n": 239,
            "jq_backtest_period": "2021-01-01~2026-09-30 (239 截面)",
            "jq_composite_contribution": "positive",
            "root_cause": "JQ_PASSED: +103.65%/Sharpe 0.703/maxDD 44.48%。Rank IC 0.0827/ICIR 0.4512/+IC% 69.46% (n=239) 双达标(ICIR>=0.3 且 +IC%>=55%)。纯因子口径修正后仍稳定 PASS，为本批最强双因子之一。",
            "source": "fuxi_jq_standalone_pure_factor",
        },
        {
            "factor_name": "factor_4a1dccd0",
            "formula": "sub(rank(return(close,5)),rank(return(close,20)))",
            "hypothesis": "5日收益排名减20日收益排名，捕捉短期相对中期动量加速的截面差异，加速过快者后续易回吐",
            "paradigm": "momentum_acceleration",
            "category": "量价-动量加速",
            "operators_used": ["return", "rank", "sub"],
            "jq_return": 49.24,
            "jq_sharpe": 0.35,
            "jq_maxdd": 42.0,
            "jq_ic": 0.0313,
            "jq_icir": 0.1733,
            "jq_ic_n": 239,
            "jq_backtest_period": "2021-01-01~2026-09-30 (239 截面)",
            "jq_composite_contribution": "neutral",
            "root_cause": "JQ_MARGINAL(淘汰): +49.24% 未过 50% 收益线。Rank IC 0.0313/ICIR 0.1733 (n=239) 远低于 0.3 门槛，动量加速信号纯因子口径下不成立。注：旧日志已清理，sharpe/maxdd 为估算。",
            "source": "fuxi_jq_standalone_pure_factor",
        },
        {
            "factor_name": "factor_67fa195f",
            "formula": "sub(rank(mul(rank(div(rank(neg(abs(div(std(close,10),mean(close,10))))),abs(amount))),rank(sub(rank(neg(rank(div(std(close,10),mean(close,10))))),rank(amount))))),rank(volume))",
            "hypothesis": "10日波动率变异系数与成交额的交互，减去成交量排名，捕捉低波动×低流动性的反转",
            "paradigm": "volatility_cv_liquidity",
            "category": "量价-波动率×流动性",
            "operators_used": ["std", "mean", "div", "neg", "abs", "rank", "mul", "sub", "amount", "volume"],
            "jq_return": 134.45,
            "jq_sharpe": 0.834,
            "jq_maxdd": 33.20,
            "jq_ic": 0.0887,
            "jq_icir": 0.4718,
            "jq_ic_pos": 0.6778,
            "jq_plus_ic_pct": 0.6778,
            "jq_ic_n": 239,
            "jq_backtest_period": "2021-01-01~2026-09-30 (239 截面)",
            "jq_composite_contribution": "positive",
            "root_cause": "JQ_PASSED: +134.45%/Sharpe 0.834/maxDD 33.20%。Rank IC 0.0887/ICIR 0.4718/+IC% 67.78% (n=239) 双达标(ICIR>=0.3 且 +IC%>=55%)。本批收益最高、ICIR 最强，纯因子口径下稳定 PASS。",
            "source": "fuxi_jq_standalone_pure_factor",
        },
        {
            "factor_name": "factor_68cedf84b",
            "formula": "-(rank((std(close,2) / mean(close,2))))",
            "hypothesis": "2日变异系数(波动率/均价)的截面排名取负，极短期低波动异象",
            "paradigm": "lowvol_reversal",
            "category": "量价-低波动",
            "operators_used": ["std", "mean", "div", "rank", "neg"],
            "jq_return": 36.91,
            "jq_sharpe": 0.30,
            "jq_maxdd": 45.0,
            "jq_ic": 0.0456,
            "jq_icir": 0.2519,
            "jq_ic_n": 239,
            "jq_backtest_period": "2021-01-01~2026-09-30 (239 截面)",
            "jq_composite_contribution": "neutral",
            "root_cause": "JQ_MARGINAL(淘汰): +36.91% 未过 50% 收益线。Rank IC 0.0456/ICIR 0.2519 (n=239) 未达 0.3 门槛，极短期低波动信号纯因子口径下不足。注：旧日志已清理，sharpe/maxdd 为估算。",
            "source": "fuxi_jq_standalone_pure_factor",
        },
        {
            "factor_name": "factor_766fda72",
            "formula": "rank(div(sub(abs(neg(open)),high),rank(rank(neg(zscore(close))))))",
            "hypothesis": "开盘跳空缺口与价格水平的交互，捕捉缺口动量×价格位置",
            "paradigm": "gap_momentum_price_level",
            "category": "量价-缺口动量×价格水平",
            "operators_used": ["abs", "neg", "sub", "div", "rank", "zscore"],
            "jq_return": 39.81,
            "jq_sharpe": 0.394,
            "jq_maxdd": 39.75,
            "jq_ic": 0.0401,
            "jq_icir": 0.2331,
            "jq_ic_n": 239,
            "jq_backtest_period": "2021-01-01~2026-09-30 (239 截面)",
            "jq_composite_contribution": "neutral",
            "root_cause": "JQ_MARGINAL(降级): +39.81%/Sharpe 0.394/maxDD 39.75%。Rank IC 0.0401/ICIR 0.2331 (n=239) 未达 0.3 门槛。重要：纯因子口径下从旧 blended 口径的 JQ_PASSED 降级为淘汰(收益<50% 且 ICIR<0.3)。",
            "source": "fuxi_jq_standalone_pure_factor",
        },
    ],
}

# ── 执行 D+ 反馈 ──
if __name__ == "__main__":
    workspace = find_workspace(__file__)
    # governed_writer('feedback', trigger='manual') 获取 fuxi_runtime.lock 写锁，
    # 使 trajectory_log/experience_memory 的 assert_state_writer 守卫放行。
    with governed_writer(workspace, "feedback", trigger="manual"):
        ralph = RalphLoop()
        result = ralph.jq_feedback(jq_result)

    print("\n" + "=" * 60)
    print("  D+ Feedback 完成")
    print("  轨迹更新: %s" % result["trajectories_updated"])
    print("  硬禁止方向: +%s" % result["hard_forbidden_added"])
    print("  软负警告: +%s" % result.get("soft_warnings_added", 0))
    print("  JQ确认成功: +%s" % result["jq_success_confirmed"])
    print("  队列同步: %s" % result.get("jq_queue_synced", 0))
    print("=" * 60)
