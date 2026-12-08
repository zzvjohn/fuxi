# -*- coding: utf-8 -*-
"""
canonical_ast -> 聚宽现场计算型 standalone 编译器 + 生成器。

铁律（2026-11-01 用户钦定永久规则）：
  研究快照窗口与 JQ 候选代码回测窗口允许不一致；JQ 候选回测必须与历史因子库
  （research/factor_alchemy/*_standalone.py）的 JQ 因子对齐：
    * 回测窗口 2021-01-01 ~ 2026-09-30；
    * 全市场选股（严禁 [:N] 代码序截断，见 2026-10-25 股票池完整性铁律）；
    * 现场计算因子（get_price / get_fundamentals 现场算，非冻结回放）；
    * 期末输出 FUXI_FACTOR_IC 全字段（IC 报告字段完整性铁律）。

口径声明（诚实披露，不可省略）：
  * close/low/amount/volume 来自 get_price(fq='pre')，amount 即聚宽 money（元）；
  * float_shares / free_shares：聚宽无逐日股本字段，用 valuation 双字段冗余——
    主 circulating_market_cap(亿元)/close、备 circulating_capitalization(万股)，
    统一换算流通股本数（股）；2026-11-02 起主路径仅对无 close 股票走备路径。
    （研究侧 tushare float_share 与 free_share 的口径差异未能在聚宽侧精确复现，
    free_share 以流通股本近似）；
  * turnover_rate：volume / float_shares（与 tushare daily_basic 定义同形）。
  * 成本口径对齐历史因子库 king6：佣金万1、印花税千1（卖出）、FixedSlippage(0.003)。

本模块只生成「现场计算型」脚本；冻结回放型（fuxi_v1/jq_strategy.py 产物）仅作研究侧对账，
不作为因子库入库证据。

2026-11-12 扩展（用户当批授权，与 high 字段缺陷同属生成器覆盖面缺口）：
  * abs(v)：逐元素绝对值（对齐 fuxi_v1/dsl.py `abs`）；
  * delta(field, w)：v_t - v_{t-w}（对齐 fuxi_v1/dsl.py `delta`，None 逐值传播）。

2026-11-29 扩展（P-20261129-001，用户 18:51 选定方案 A 按提案流程落地）：
  * lag(field, w)：v_{t-w}（对齐 fuxi_v1/dsl.py `lag`，None 逐值传播；编译为
    `(D['field']).shift(w)`，与 delta 的 shift 机制同源）。修复此前 lag 落入元素级
    二元兜底读 args[1] -> IndexError 的编译失败（5087cec6/7176c4d5，与 3cd234a6 同因）。

2026-11-12 第二批修复（用户当批批准，见日报 14.6）：
  * 科创板 STAR 分支前缀由 ("688",) 扩为 ("688", "689")——689 为 CDR，引擎同样拒绝市价单
    （2026-11-12 127c4ab4 回传日志 689009 实锤）；
  * 买入腿增加「差额 <1 手则跳过」预检查，消除"开/平仓数量不能小于 100"尾单拒单。
"""

import hashlib
import json
import os
import re

# ---------------------------------------------------------------------------
# AST 分析
# ---------------------------------------------------------------------------

# 2026-11-03 扩展（GA combine/refine 产物新语法）：
#   * 算子 square（v*v）、log（v>0 才取 math.log，否则 NaN，对齐 dsl.py 逐值防护）、add（a+b）；
#   * 字段 total_shares：JQ 侧 valuation.capitalization（总股本，万股）x1e4 -> 股，
#     两端点单日查询（t-20 与 t，date 单值——2026-11-03 log(15) 实锤 date=list 真机
#     parse_date 报错），reindex 到价格面板 index 对齐 shift(20) 内核语义；
#     查询失败 -> D['total_shares']=None -> 字段检查空仓 + DIAG（诚实失败）。
FIELD_KEYS = ("close", "low", "amount", "volume", "float_shares", "free_shares",
              "turnover_rate", "high", "open", "total_shares")

# 天然截面字段（单行 Series，非面板）：cs 层消费时直接整段取，
# 不套 .iloc[-1]（Series.iloc[-1] 是标量，会崩掉整个截面）。
# turnover_rate 不在列：它是 volume/float_shares 广播出的 30 行 DataFrame，
# cs 层取 .iloc[-1] 反而正确。
CS_SCALAR_FIELDS = ("float_shares", "free_shares")

TS_OPS = ("std", "mean", "return")
CS_OPS = ("rank", "zscore")
ELEM_OPS = ("div", "sub", "mul", "neg")

# 被 TS 算子（std/mean/return）直接消费的 CS_SCALAR_FIELD 集合（generate() 填充）。
# 这类字段在 JQ 侧需要 20 日历史 DataFrame（而非单日 Series），否则
# .rolling(w).std().iloc[-1] 把 1 维 Series 取成标量 -> rank(标量) 崩截面
# （2026-11-09 3db2ce std(float_shares,20) 真机 AttributeError 实锤）。
_TS_FUND = set()


def fields_of(node):
    """收集 AST 中出现的全部字段名。"""
    if not isinstance(node, dict):
        return set()
    if "field" in node:
        return {node["field"]}
    out = set()
    for a in node.get("args", []):
        out |= fields_of(a)
    return out


def _ts_fundamental_fields(node):
    """找出被 TS 算子（std/mean/return/delta/lag）直接消费的 CS_SCALAR_FIELD。

    这类字段需要 20 日历史（DataFrame）而非单日截面（Series）；否则
    .rolling(w).std().iloc[-1] 把 1 维 Series 取成标量 -> rank(标量) 崩截面。
    只查 TS 算子的直接子节点：std/mean/return/delta/lag 的 args[0] 直接命中即收集。
    """
    if not isinstance(node, dict):
        return set()
    op = node.get("op")
    if op in TS_OPS or op in ("delta", "lag"):
        a0 = node.get("args", [None])[0]
        if isinstance(a0, dict) and a0.get("field") in CS_SCALAR_FIELDS:
            return {a0["field"]}
        return set()
    out = set()
    for a in node.get("args", []):
        out |= _ts_fundamental_fields(a)
    return out


def layer_of(node):
    """判断表达式最终落层：'ts'（时序 DataFrame）或 'cs'（截面 Series）。"""
    if not isinstance(node, dict):
        return "ts"
    if "field" in node:
        # CS_SCALAR_FIELDS 在 JQ 侧是单行 Series（截面标量近似），落层直接按 cs：
        # 否则 neg/square/log/二元算子会在 ts->cs 跨界时套 .iloc[-1] 取成标量，
        # rank(标量) 崩整个截面（2026-11-03 GA 表达式实锤风险，rank(field) 直连路径有
        # 字段分支防护、包装路径此前无防护）。
        f = node["field"]
        if f in CS_SCALAR_FIELDS and f not in _TS_FUND:
            return "cs"
        # 被 TS 算子直接消费的 CS_SCALAR_FIELD 走 20 日历史 DataFrame，落层按 ts
        return "ts"
    op = node.get("op")
    if op in TS_OPS or op in ("delta", "lag"):
        return "ts"
    if op in CS_OPS:
        return "cs"
    layers = {layer_of(a) for a in node.get("args", [])}
    if "cs" in layers:
        return "cs"
    return "ts"


def _compile(node, want):
    """按目标层编译节点为 Python 表达式字符串。

    want='ts' 时返回 DataFrame 表达式；want='cs' 时返回 Series 表达式。
    字段统一通过 D['field']（DataFrame 字典）访问，cs 层取 .iloc[-1]。
    """
    if isinstance(node, dict) and "field" in node:
        f = node["field"]
        expr = "D['%s']" % f
        if want == "ts":
            return expr
        if f in CS_SCALAR_FIELDS and f not in _TS_FUND:
            # 2026-11-02 log 实证：float_shares/free_shares 是单行 Series，
            # .iloc[-1] 取成标量 -> rank(标量) 崩截面（circ finite=1 误报的真凶之一）
            return expr
        # _TS_FUND 字段是 20 日历史 DataFrame，cs 消费取末日截面
        return "(%s).iloc[-1]" % expr

    op = node["op"]
    args = node.get("args", [])

    if op == "delta":
        # 2026-11-12 扩展：fuxi_v1/dsl.py delta = v_t - v_{t-w}（None 逐值传播）
        sub = _compile(args[0], "ts")
        w = int(node["window"])
        body = "((%s) - (%s).shift(%d))" % (sub, sub, w)
        return body if want == "ts" else "(%s).iloc[-1]" % body

    if op == "lag":
        # P-20261129-001 扩展：fuxi_v1/dsl.py lag = v_{t-w}（None 逐值传播，
        # 对齐 dsl.py:209-210 snapshot.value(index-w)；窗口语义与 delta 的
        # shift 机制一致，NaN 由 pandas 逐值传播）。此前无此分支时 lag 落入
        # 元素级二元兜底读 args[1] -> lag 元数=1 -> IndexError（2026-11-29
        # 5087cec6/7176c4d5 编译失败，与前日 3cd234a6 同因）。
        sub = _compile(args[0], "ts")
        w = int(node["window"])
        body = "(%s).shift(%d)" % (sub, w)
        return body if want == "ts" else "(%s).iloc[-1]" % body

    if op in TS_OPS:
        sub = _compile(args[0], "ts")
        w = int(node["window"])
        if op == "std":
            body = "(%s).rolling(%d, min_periods=%d).std()" % (sub, w, w)
        elif op == "mean":
            body = "(%s).rolling(%d, min_periods=%d).mean()" % (sub, w, w)
        else:  # return
            # 2026-11-01 log(7) 实锤：裸除法遇停牌股 t-w 日 money=0 -> inf ->
            # _zscore sd=NaN -> 整个截面 collapse 为 NaN（valid_low 281/294）。
            # return 算子必须与 div 一致走 _safe_div（x/0 -> NaN，逐股剔除而非全截面崩溃）。
            body = "(_safe_div((%s), (%s).shift(%d)) - 1.0)" % (sub, sub, w)
        return body if want == "ts" else "(%s).iloc[-1]" % body

    if op == "rank":
        sub = _compile(args[0], "cs")
        return "_rank_pct(%s)" % sub

    if op == "zscore":
        sub = _compile(args[0], "cs")
        return "_zscore(%s)" % sub

    if op == "neg":
        layer = layer_of(args[0])
        sub = _compile(args[0], layer)
        body = "(-(%s))" % sub
        return body if want == layer else "(%s).iloc[-1]" % body

    if op == "square":
        # dsl.py：square = v*v（无符号）；NaN 传播由 pandas 逐元素处理
        layer = layer_of(args[0])
        sub = _compile(args[0], layer)
        body = "(%s * %s)" % (sub, sub)
        return body if want == layer else "(%s).iloc[-1]" % body

    if op == "abs":
        # 2026-11-12 扩展：fuxi_v1/dsl.py abs = 逐元素绝对值（NaN 由 pandas 传播）
        layer = layer_of(args[0])
        sub = _compile(args[0], layer)
        body = "(%s).abs()" % sub
        return body if want == layer else "(%s).iloc[-1]" % body

    if op == "log":
        # dsl.py：v>0 才取 math.log(v)，v<=0/None -> None；_safe_log 逐值掩码复刻
        layer = layer_of(args[0])
        sub = _compile(args[0], layer)
        body = "_safe_log(%s)" % sub
        return body if want == layer else "(%s).iloc[-1]" % body

    # 元素级二元算子：按两侧共同层
    l = layer_of(args[0])
    r = layer_of(args[1])
    layer = "cs" if ("cs" in (l, r)) else "ts"
    left = _compile(args[0], layer)
    right = _compile(args[1], layer)
    if op == "div":
        body = "_safe_div(%s, %s)" % (left, right)
    elif op == "sub":
        body = "(%s - %s)" % (left, right)
    elif op == "add":
        body = "(%s + %s)" % (left, right)
    else:  # mul
        body = "(%s * %s)" % (left, right)
    return body if want == layer else "(%s).iloc[-1]" % body


def compile_expr(ast):
    """返回 (表达式字符串, 层)。层 'cs' 表示表达式本身即截面 Series。"""
    layer = layer_of(ast)
    if layer == "ts":
        return "(%s).iloc[-1]" % _compile(ast, "ts"), "cs"
    return _compile(ast, "cs"), "cs"


# ---------------------------------------------------------------------------
# 模板
# ---------------------------------------------------------------------------

TEMPLATE = '''# -*- coding: utf-8 -*-
# ============================================================
# 伏羲现场计算型 JQ standalone（AST 编译产物）
# 因子: %(FACTOR_LABEL)s
# factor_id: %(FACTOR_ID)s
# 生成器: research/factor_alchemy/jq_ast_live.py (2026-11-01 窗口对齐铁律；2026-11-03 square/log/add/total_shares 扩展)
#
# 【回测区间】%(WINDOW_START)s ~ %(WINDOW_END)s（与历史因子库 JQ 因子对齐）
# 【研究口径】preferred_horizon=%(HORIZON)s（研究侧 IC/E3 前向窗口）；本脚本调仓周期与滞后 IC 前向窗口均对齐该 horizon（2026-11-05 用户钦定：JQ 按 prefer horizon 调仓）
# 【选股】全市场 universe_filter 四层口径（板块0/3/6 + 上市>=250天 + 非ST/退 + 成交额20日均值>=截面30%分位），无代码序截断
# 【宽度档位】topn_curve tier=%(TIER)s
# 【调仓】每 %(HOLD_DAYS)s 个交易日开盘调仓（=preferred_horizon），top_n=%(TOP_N)s 等权（N 由研究侧 E1 topn_curve 三档宽度定档）；全程持仓，窗口内任意时点组合均有收益
# 【成本】对齐历史因子库：佣金万1、印花税千1(卖)、FixedSlippage(0.003)
# 【口径声明】
%(FIELD_DECL)s
# 【超时自救】若撞 1800s：先缩短回测区间，其次降低 LOOKBACK，绝不用代码序截断换速度
# ============================================================
import json
import numpy as np
import pandas as pd
from jqdata import *
from scipy.stats import spearmanr

WINDOW_START = "%(WINDOW_START)s"
WINDOW_END = "%(WINDOW_END)s"
LOOKBACK = %(LOOKBACK)s
TOP_N = %(TOP_N)s
HOLD_DAYS = %(HOLD_DAYS)s  # 调仓周期 = preferred_horizon（交易日）
FACTOR_ID = "%(FACTOR_ID)s"


def _unwrap_panel(px, field):
    """get_price 返回 Panel / DataFrame(MultiIndex) / dict 三层兼容拆字段。

    注意不能用 hasattr(px, "items") 判 Panel——DataFrame 也有 items() 方法，
    会把 DataFrame 误判成 Panel 导致字段全 None。
    """
    if px is None:
        return None
    _P = getattr(pd, "Panel", None)
    if _P is not None and isinstance(px, _P):
        items = getattr(px, "items", [])
        if field in items:
            return px[field]
        try:
            return px.minor_xs(field)
        except Exception:
            return None
    if isinstance(px, dict):
        return px.get(field)
    if hasattr(px, "columns"):
        cols = px.columns
        if isinstance(cols, pd.MultiIndex):
            if field in cols.get_level_values(0):
                return px[field]
            if len(cols.levels) > 1 and field in cols.get_level_values(1):
                return px.xs(field, axis=1, level=1)
        return px
    return px


def _rank_pct(s):
    """截面排名（百分比 0~1），NaN 保留 NaN。"""
    return s.rank(pct=True)


def _zscore(s):
    s = s.replace([np.inf, -np.inf], np.nan)  # inf 防塌：逐值剔除，不连坐整个截面
    m = s.mean()
    sd = s.std()
    if not np.isfinite(sd) or sd <= 0:
        return s * np.nan
    return (s - m) / sd


def _safe_div(a, b):
    out = a / b.where(b != 0, np.nan)
    return out


def _safe_log(v):
    """dsl.py log 语义复刻：仅 v>0 取自然对数，v<=0/NaN -> NaN（逐值掩码，不连坐）。"""
    with np.errstate(all="ignore"):
        out = np.log(v.where(v > 0, np.nan))
    return out


def _factor_vals(D):
    """AST 编译因子表达式，返回截面 Series（index=universe）。"""
    vals = %(EXPR)s
    vals = vals.replace([np.inf, -np.inf], np.nan)
    return vals


def record_nav(context):
    """每日收盘记录组合净值（供期末收益/Sharpe/回撤统计）。"""
    g.value_dates.append(context.current_dt.date())
    g.value_history.append(float(context.portfolio.total_value))


def initialize(context):
    g.trade_days = 0
    g.ic_records = []
    g.last_vals = None
    g.last_stocks = None
    g.last_closes = {}
    g.skipped = 0
    g.first_trade_date = None
    g.value_dates = []
    g.value_history = []
    g.liq_gate_n = 0
    g.diag_liq_bad = 0
    g.diag_liq_fail = 0
    g.diag_pool_small = 0

    set_benchmark("000905.XSHG")
    set_option("use_real_price", True)
    set_option("avoid_future_data", True)
    log.set_level("order", "error")
    log.set_level("system", "error")
    set_order_cost(OrderCost(open_tax=0, close_tax=0.001,
                             open_commission=0.0001, close_commission=0.0001),
                   type="stock")
    set_slippage(FixedSlippage(0.003))
    # 按 preferred_horizon 交易日周期调仓：run_daily 计数门控（2026-11-05 用户钦定，
    # 替代原周频 run_weekly；第 1 个交易日建仓，此后每 HOLD_DAYS 个交易日开盘调仓，
    # 全窗口持仓，2021-01-01 ~ 2026-09-30 任意时点组合均有收益）
    run_daily(maybe_rebalance, time="open")
    run_daily(record_nav, time="after_close")
    log.info("Fuxi live AST factor=%s id=%s window=%s..%s top_n=%d hold_days=%d" % (
        "%(FACTOR_LABEL)s", FACTOR_ID, WINDOW_START, WINDOW_END, TOP_N, HOLD_DAYS))


def maybe_rebalance(context):
    """交易日计数门控：第 1 个交易日与每 HOLD_DAYS 个交易日触发一次调仓。

    run_daily 仅在交易日调用，故 g.day_cnt 按交易日递增；调仓间隔恒为
    HOLD_DAYS 个交易日（=preferred_horizon），IC 滞后窗口随之对齐。
    """
    g.day_cnt = getattr(g, "day_cnt", 0) + 1
    if g.day_cnt == 1 or (g.day_cnt - 1) % HOLD_DAYS == 0:
        rebalance(context)


def rebalance(context):
    g.trade_days += 1
    prev_date = context.previous_date

    # ---- Step 1: 全市场池过滤（研究侧 universe_filter 四层口径，无代码序截断）----
    # L1 板块 0/3/6 · L2 上市>=250 天 · L3 非 ST/非退市 · L4 成交额近20日均值>=截面30%分位
    try:
        sec_df = get_all_securities(["stock"], prev_date)
    except Exception:
        sec_df = None
    universe_all = list(sec_df.index) if sec_df is not None else []
    sec_start = sec_df["start_date"] if sec_df is not None else None
    sec_end = sec_df["end_date"] if sec_df is not None else None
    prev_ts = pd.Timestamp(prev_date)
    MIN_LIST_DAYS = 250
    END_FOREVER = pd.Timestamp("2200-01-01")
    CHUNK = 500
    filtered = []
    for k in range(0, len(universe_all), CHUNK):
        chunk = universe_all[k:k + CHUNK]
        try:
            cd = get_current_data()
            for s in chunk:
                try:
                    if cd[s].paused or cd[s].is_st:
                        continue  # L3a ST/停牌
                    if cd[s].high_limit <= cd[s].last_price:
                        continue
                    if cd[s].low_limit >= cd[s].last_price:
                        continue  # 跌停板排除：无法买入/接飞刀（对齐研究侧 survivorship 触板口径）
                    if sec_start is not None:
                        _sd = sec_start.get(s, pd.NaT)
                        if pd.notnull(_sd) and (prev_ts - pd.Timestamp(_sd)).days < MIN_LIST_DAYS:
                            continue  # L2 上市不足 250 天（次新排除）
                    if sec_end is not None:
                        _ed = sec_end.get(s, END_FOREVER)
                        if pd.notnull(_ed) and pd.Timestamp(_ed) < prev_ts:
                            continue  # L3b 已退市
                    filtered.append(s)
                except Exception:
                    continue
        except Exception:
            filtered.extend(chunk)
    universe = [s for s in filtered if s.startswith(("0", "3", "6"))]
    if len(universe) < TOP_N * 3:
        if getattr(g, "diag_pool_small", 0) < 3:
            g.diag_pool_small = getattr(g, "diag_pool_small", 0) + 1
            log.info("[DIAG] universe after L1-L3 = %d < %d at %s" % (len(universe), TOP_N * 3, prev_date))
        return
    # L4 成交额流动性门控：近20日均值 >= 截面5%分位（查询失败保持未过滤池，绝不滤空；2026-11-08 起由 30% 改为 5%）
    _thr = -1.0
    try:
        _m = get_price(universe, count=20, end_date=prev_date, frequency="daily",
                       fields=["money"], skip_paused=False, fq="pre")
        _mdf = _unwrap_panel(_m, "money")
        if _mdf is not None and _mdf.shape[0] >= 10 and _mdf.shape[1] > 0:
            _amt20 = _mdf.mean(axis=0)
            _thr = float(_amt20.quantile(0.05))
            if np.isfinite(_thr) and _thr > 0:
                universe = [s for s in universe
                            if s in _amt20.index and pd.notnull(_amt20.get(s)) and _amt20.get(s) >= _thr]
                g.liq_gate_n = getattr(g, "liq_gate_n", 0) + 1
                if g.liq_gate_n <= 3 or g.liq_gate_n % 13 == 0:
                    log.info("[DIAG] L4 gate prev=%s in=%d out=%d thr=%.3g" % (
                        prev_date, _mdf.shape[1], len(universe), _thr))
            else:
                g.diag_liq_bad = getattr(g, "diag_liq_bad", 0) + 1
                if g.diag_liq_bad <= 3 or g.diag_liq_bad % 13 == 0:
                    log.info("[DIAG] L4 thr invalid=%.3g at %s (keep unfiltered %d)" % (
                        _thr, prev_date, len(universe)))
    except Exception as _le:
        g.diag_liq_fail = getattr(g, "diag_liq_fail", 0) + 1
        if g.diag_liq_fail <= 3 or g.diag_liq_fail % 13 == 0:
            log.info("[DIAG] L4 money query FAILED at %s: %r (keep unfiltered %d)" % (
                prev_date, _le, len(universe)))
    if len(universe) < TOP_N * 3:
        if getattr(g, "diag_pool_small", 0) < 3:
            g.diag_pool_small = getattr(g, "diag_pool_small", 0) + 1
            log.info("[DIAG] universe after L4 = %d < %d at %s" % (len(universe), TOP_N * 3, prev_date))
        return

    # ---- Step 2: 现场数据 ----
    try:
        px = get_price(universe, count=LOOKBACK, end_date=prev_date, frequency="daily",
                       fields=[%(PRICE_FIELDS)s], skip_paused=False, fq="pre")
    except Exception as _e:
        if not getattr(g, "diag_px_err", False):
            log.info("[DIAG] get_price FAILED at %s: %r" % (prev_date, _e))
            g.diag_px_err = True
        return
    D = {}
    %(PRICE_UNWRAP)s
    if close_df is None or close_df.shape[0] < 22 or close_df.shape[1] == 0:
        if not getattr(g, "diag_no_data", False):
            log.info("[DIAG] get_price empty/insufficient at %s" % prev_date)
            g.diag_no_data = True
        return

    %(CIRC_FETCH)s
    %(CIRC_HIST_FETCH)s
    %(TOTAL_TS_FETCH)s
    %(DERIVED)s
    %(POST_DERIVED)s
    %(FIELD_CHECKS)s

    # ---- Step 3: 因子计算 ----
    vals = _factor_vals(D)
    if vals is None or vals.shape[0] == 0:
        return
    valid = vals[np.isfinite(vals)]
    if len(valid) < 30:
        g.diag_valid_low = getattr(g, "diag_valid_low", 0) + 1
        if g.diag_valid_low <= 3 or g.diag_valid_low % 13 == 0:
            _dpos = {}
            for _f in ("close", "money", "volume"):
                _df = D.get(_f)
                if _df is not None and hasattr(_df, "iloc"):
                    with np.errstate(invalid="ignore"):
                        _dpos[_f] = int(np.nansum(_df.iloc[-1].values > 0))
                        _dpos[_f + "_t20"] = int(np.nansum(_df.iloc[-21].values > 0)) if _df.shape[0] > 21 else -1
            log.info("[DIAG] factor valid=%d < 30 at %s (low_weeks=%d) lastrow_pos=%s" % (
                len(valid), prev_date, g.diag_valid_low, _dpos))
        return

    # ---- Step 4: 滞后 IC（上一调仓期 rank -> 本调仓期收益 spearmanr，前向窗口=HOLD_DAYS=preferred_horizon）----
    snap_closes = {}
    for s in close_df.columns:
        lv = close_df[s].iloc[-1]
        if np.isfinite(lv):
            snap_closes[s] = float(lv)
    if g.last_stocks is not None and g.last_vals is not None:
        factor_vals = []
        rets = []
        for i, s in enumerate(g.last_stocks):
            pc = g.last_closes.get(s)
            cc = snap_closes.get(s)
            fv = g.last_vals[i] if i < len(g.last_vals) else np.nan
            if pc and cc and pc > 0 and cc > 0 and not np.isnan(fv):
                factor_vals.append(fv)
                rets.append((cc / pc) - 1.0)
        if len(factor_vals) >= 30:
            try:
                ic, _ = spearmanr(factor_vals, rets)
                if ic == ic:
                    g.ic_records.append(float(ic))
            except Exception:
                pass

    # ---- Step 5: top_n 等权调仓 ----
    # 科创板(688/689)引擎拒绝市价单（"科创板市价单需指定对手方限价"，2026-11-01 日志实锤；
    # 689 CDR 同样适用，2026-11-12 127c4ab4 日志实锤），
    # 改用涨/跌停价限价单：限价单撮合按对手价成交，语义等价市价但合法。
    ranked = valid.sort_values(ascending=False)
    targets = list(ranked.index[:TOP_N])
    g.order_count = getattr(g, "order_count", 0) + len(targets)
    g.reb_traded = getattr(g, "reb_traded", 0) + 1
    if g.first_trade_date is None:
        g.first_trade_date = str(prev_date)
    if g.reb_traded <= 3:
        log.info("[TRADE] reb#%d prev=%s universe=%d valid=%d targets=%d" % (
            g.reb_traded, prev_date, len(universe), len(valid), len(targets)))
    # 持仓代码明细：每期一行，供回传日志做板块前缀分布自检（股票池完整性铁律，
    # 2026-11-03 起；此前模板只有前 3 期 TRADE 摘要，日志无持仓代码可统计）。
    log.info("[HOLD] reb#%d codes=%s" % (g.reb_traded, ",".join(str(s) for s in targets)))
    try:
        _cd5 = get_current_data()
    except Exception:
        _cd5 = None
    for s in list(context.portfolio.positions):
        if s not in targets:
            if _cd5 is not None:
                try:
                    if _cd5[s].paused:
                        continue  # 停牌无法卖出，跳过（2026-11-01 log(8) 实锤报错噪声）
                except Exception:
                    pass
            if s.startswith(("688", "689")) and _cd5 is not None:
                try:
                    order_target(s, 0, LimitOrderStyle(_cd5[s].low_limit))
                except Exception:
                    order_target_value(s, 0)
            else:
                order_target_value(s, 0)
    # 买入：按 available_cash/剩余只数 预算，逐笔刷新；不足最小申报单位(100；科创板 688/689 为200股)即跳过，
    # 消除 log(8) 中"资金不足、下单数量<N股"的尾单报错（2026-11-01 实锤）。
    _cash = context.portfolio.available_cash
    for _i, s in enumerate(targets):
        _n_left = len(targets) - _i
        _value = _cash / _n_left if _n_left > 0 else 0.0
        if _value <= 0:
            continue
        _star = s.startswith(("688", "689"))
        # 差额 <1 手预检查（2026-11-12 用户批准）：目标市值与现有持仓市值之差不足一个最小
        # 申报单位（100 股；科创板 200 股）时一律跳过，消除"开/平仓数量不能小于 100"尾单拒单。
        _cur = 0.0
        try:
            _p = context.portfolio.positions.get(s)
            if _p is not None:
                _cur = float(_p.value)
        except Exception:
            _cur = 0.0
        _px_ref = 0.0
        if _cd5 is not None:
            try:
                _px_ref = float(_cd5[s].last_price or 0)
            except Exception:
                _px_ref = 0.0
        _lot = 200 if _star else 100
        if _px_ref > 0 and abs(_value - _cur) < _lot * _px_ref:
            continue
        if _star and _cd5 is not None:
            try:
                _cpx = _cd5[s].high_limit
                if _cpx and _cpx > 0 and int(_value / _cpx) >= 200:
                    order_value(s, _value, LimitOrderStyle(_cpx))
            except Exception:
                pass
        elif _cd5 is not None:
            try:
                _lpx = _cd5[s].last_price
                if _lpx and _lpx > 0 and int(_value / _lpx) >= 100:
                    order_target_value(s, _value)
            except Exception:
                pass
        else:
            order_target_value(s, _value)
        _cash = context.portfolio.available_cash

    # ---- Step 6: 快照 ----
    g.last_stocks = list(universe)
    g.last_vals = vals.reindex(universe).values
    g.last_closes = {}
    for s in universe:
        if s in snap_closes:
            g.last_closes[s] = snap_closes[s]


def on_strategy_end(context):
    recs = np.array(g.ic_records, dtype=float)
    log.info("[SUMMARY] first_trade=%s rebalances=%d traded=%d orders=%d valid_low=%d circ_low=%d money_fb=%d liq_gate=%d liq_bad=%d liq_fail=%d pool_small=%d ic_n=%d" % (
        getattr(g, "first_trade_date", "NEVER"), getattr(g, "trade_days", 0),
        getattr(g, "reb_traded", 0), getattr(g, "order_count", 0),
        getattr(g, "diag_valid_low", 0), getattr(g, "diag_circ_low", 0),
        getattr(g, "diag_money_fb", 0), getattr(g, "liq_gate_n", 0),
        getattr(g, "diag_liq_bad", 0), getattr(g, "diag_liq_fail", 0),
        getattr(g, "diag_pool_small", 0), len(recs)))

    # ---- 组合收益统计（日频净值，与聚宽结果页同源口径）----
    vh = np.array(getattr(g, "value_history", []), dtype=float)
    vd = getattr(g, "value_dates", [])
    if len(vh) > 5 and vh[0] > 0:
        total_ret = float(vh[-1] / vh[0] - 1.0)
        n_days = int(len(vh))
        annual_ret = float(vh[-1] / vh[0]) ** (252.0 / n_days) - 1.0 if total_ret > -1 else float("nan")
        daily = np.diff(vh) / vh[:-1]
        sd = float(np.std(daily))
        sharpe = float(np.mean(daily) / sd * np.sqrt(252)) if sd > 0 else float("nan")
        vol = float(sd * np.sqrt(252))
        peak = np.maximum.accumulate(vh)
        max_dd = float(np.min(vh / peak - 1.0))
        bm_ret = float("nan")
        try:
            _bm = get_price("000905.XSHG", start_date=vd[0], end_date=vd[-1],
                            frequency="daily", fields=["close"], skip_paused=True, fq="pre")
            _bc = np.asarray(_bm["close"], dtype=float)
            if len(_bc) > 1 and _bc[0] > 0:
                bm_ret = float(_bc[-1] / _bc[0] - 1.0)
        except Exception:
            pass
        log.info("[PERF] total=%+.2f%% annual=%+.2f%% sharpe=%+.3f maxDD=%.2f%% vol=%.2f%% n_days=%d" % (
            total_ret * 100, annual_ret * 100, sharpe, max_dd * 100, vol * 100, n_days))
        if bm_ret == bm_ret:
            log.info("[PERF] benchmark(000905) same-period=%+.2f%% excess=%+.2f%%" % (
                bm_ret * 100, (total_ret - bm_ret) * 100))
        FUXI_FACTOR_PERF = {
            "factor_id": FACTOR_ID,
            "total_return": total_ret,
            "annual_return": annual_ret,
            "sharpe": sharpe,
            "max_drawdown": max_dd,
            "annual_vol": vol,
            "benchmark_ret": bm_ret,
            "n_days": n_days,
        }
        log.info("FUXI_FACTOR_PERF=%s" % FUXI_FACTOR_PERF)
    else:
        log.info("[PERF] NO NAV RECORDS (n=%d)" % len(vh))

    if len(recs) == 0:
        log.info("[IC] %s NO IC RECORDS" % "%(FACTOR_LABEL)s")
        FUXI_FACTOR_IC = {"factor_id": FACTOR_ID, "rank_ic_n": 0,
                          "rank_ic_mean": None, "rank_ic_std": None,
                          "rank_icir": None, "pos_ic_ratio": None}
        log.info("FUXI_FACTOR_IC=%s" % FUXI_FACTOR_IC)
        log.info("[VERDICT] FAIL ic_ok=False pnl_ok=False (NO IC RECORDS)")
        log.info("FUXI_VERDICT=%s" % json.dumps(
            {"factor_id": FACTOR_ID, "verdict": "FAIL", "reason": "NO_IC_RECORDS"}))
        return
    ic_mean = float(np.mean(recs))
    ic_std = float(np.std(recs))
    icir = float(ic_mean / ic_std) if ic_std > 0 else float("nan")
    pos_ratio = float(np.mean(recs > 0))
    n = int(len(recs))
    log.info("[IC] %-14s n=%4d ICmean=%+.4f ICIR=%+.4f IC>0=%.1f%% ICstd=%.4f" % (
        "%(FACTOR_LABEL)s", n, ic_mean, icir, pos_ratio * 100, ic_std))
    FUXI_FACTOR_IC = {
        "factor_id": FACTOR_ID,
        "rank_ic_n": n,
        "rank_ic_mean": ic_mean,
        "rank_ic_std": ic_std,
        "rank_icir": icir,
        "pos_ic_ratio": pos_ratio,
    }
    log.info("FUXI_FACTOR_IC=%s" % FUXI_FACTOR_IC)

    # ---- 双轨达标线自动判定（2026-11-02 用户钦定，JQ 候选入库铁律）----
    # 轨1 IC 双达标：ICIR>=0.3 且 IC>0>=55%；
    # 轨2 纯多头达标：组合 total_return >= 基准 000905 同期收益。
    # PASS  = 双轨全过（可入库）；MARGINAL = 仅一轨过（IC 强组合亏，或
    #         ICIR∈[0.28,0.30) 且组合正——接近阈值，不自动入库，需人工裁决）；
    # FAIL  = 双轨皆不过（出局）。缺一不入库：IC 达标但组合亏 → 不入库。
    _tr = locals().get("total_ret", float("nan"))
    _br = locals().get("bm_ret", float("nan"))
    _ic_ok = (icir == icir) and (icir >= 0.30) and (pos_ratio >= 0.55)
    _pnl_ok = (_tr == _tr) and (_br == _br) and (_tr >= _br)
    if _ic_ok and _pnl_ok:
        verdict = "PASS"
    elif _ic_ok or ((icir == icir) and icir >= 0.28 and _pnl_ok):
        verdict = "MARGINAL"
    else:
        verdict = "FAIL"
    log.info("[VERDICT] %s ic_ok=%s pnl_ok=%s (icir=%.4f ic>0=%.1f%% total=%+.2f%% bench=%+.2f%%)" % (
        verdict, _ic_ok, _pnl_ok, icir, pos_ratio * 100, _tr * 100, _br * 100))
    log.info("FUXI_VERDICT=%s" % json.dumps({
        "factor_id": FACTOR_ID,
        "verdict": verdict,
        "ic_dual_pass": bool(_ic_ok),
        "long_pnl_pass": bool(_pnl_ok),
        "rank_icir": icir,
        "pos_ic_ratio": pos_ratio,
        "total_return": _tr,
        "benchmark_ret": _br,
    }))
'''


# ---------------------------------------------------------------------------
# 生成器
# ---------------------------------------------------------------------------

_FIELD_DECL = {
    "close": "#  * close: get_price(fq='pre')，与 tushare 日线 close 同源口径",
    "low": "#  * low: get_price(fq='pre')",
    "open": "#  * open: get_price(fq='pre')",
    "high": "#  * high: get_price(fq='pre')",
    "amount": "#  * amount: get_price money（元），对应 tushare 成交额",
    "volume": "#  * volume: get_price volume（股）",
    "float_shares": "#  * float_shares: valuation 双字段冗余换算流通股本数（股），不再依赖 close",
    "free_shares": "#  * free_shares: 以流通股本近似（聚宽无自由流通股本字段，与 tushare free_share 存在口径差）",
    "turnover_rate": "#  * turnover_rate: volume/float_shares（与 tushare daily_basic 定义同形）",
    "total_shares": "#  * total_shares: valuation.capitalization（总股本，万股）x1e4 -> 股，两端点单日查询（t-20/t）reindex 到价格面板 index，与 tushare total_share x10000 同口径",
}


def generate(ast, factor_id, label, out_path, top_n=6,
             window=("2021-01-01", "2026-09-30"), tier=None, horizon=None):
    """把 canonical_ast 编译为现场计算型 JQ standalone 并写盘。

    top_n：组合宽度，来自研究侧 E1 topn_curve 三档定档（A→10 / B→50 / C→100 对照）。
    tier：宽度档位标注（写入脚本头注释，仅文档用途）。
    horizon：研究侧 preferred_horizon（交易日）；调仓周期与滞后 IC 前向窗口均按此对齐
    （2026-11-05 用户钦定：JQ 按 prefer horizon 调仓；None 回退 5 交易日=原周频）。"""
    fields = fields_of(ast)
    unknown = fields - set(FIELD_KEYS)
    if unknown:
        raise ValueError("unsupported fields in AST: %s" % sorted(unknown))

    # 2026-11-09 修复：被 TS 算子直接消费的 CS_SCALAR_FIELD 需 20 日历史，
    # 必须在 compile_expr 前填充 _TS_FUND（layer_of/_compile 读取它）。
    global _TS_FUND
    _TS_FUND = _ts_fundamental_fields(ast) & fields

    expr, layer = compile_expr(ast)
    assert layer == "cs", "compiled factor must resolve to cross-section series"

    max_window = _max_window(ast)
    lookback = max(30, max_window + 10)
    n_hist = max_window + 1  # 基本面字段历史天数（std/mean 需完整窗口）

    # get_price 字段（money/volume 视需要；amount 必带 volume 作 money 兜底）
    price_fields = ["open", "close", "low"]
    if "high" in fields:
        # 2026-11-12 修复（b496e42d/ddc1ef2a 真机实锤）：high 一直可被 AST 引用
        # （FIELD_KEYS/_FIELD_DECL 均接受），但请求清单缺 high、unwrap 也不赋值
        # D['high'] -> 生成代码每周 field None 后 return，0 成交 0 IC。
        price_fields.append("high")
    if "amount" in fields:
        price_fields += ["money", "volume"]
    if "volume" in fields or "turnover_rate" in fields:
        price_fields.append("volume")
    price_fields = list(dict.fromkeys(price_fields))
    # 静态断言（2026-11-12）：AST 引用的价格面板字段必须在请求清单内，
    # 否则生成代码必然 field-None 空仓（high 缺陷的同类回归防线）。
    _need_price = {f for f in fields if f in ("open", "close", "low", "high")}
    if "amount" in fields:
        _need_price.add("money")  # amount 由 money 派生
    _missing_price = _need_price - set(price_fields)
    if _missing_price:
        raise ValueError("price fields required by AST but not requested: %s"
                         % sorted(_missing_price))

    price_unwrap = [
        "close_df = _unwrap_panel(px, 'close')",
        "D['close'] = close_df  # 因子表达式统一经 D 访问，close 必须入 D",
    ]
    for f in ("open", "low", "high", "money", "volume"):
        if f in price_fields:
            price_unwrap.append("D['%s'] = _unwrap_panel(px, '%s')" % (f, f))

    ts_fund = set(_TS_FUND)
    hist_fields = ts_fund & {"float_shares", "free_shares"}
    need_circ = bool({"float_shares", "free_shares", "turnover_rate"} & fields)
    cs_circ_need = need_circ and not hist_fields
    need_circ_hist = bool(hist_fields)
    derived = []
    if "amount" in fields:
        derived.append("D['amount'] = D['money']  # 研究侧 amount == 聚宽 money")
    circ_fetch = ""
    if cs_circ_need:
        # 2026-11-02 log(9)(10)(11) 实证：全市场一次查询版仍坏死——circ finite=1
        # （0->1 修复有微弱效果但匹配仍失败），且无 FAIL 日志 = 查询成功但 circ_map
        # 与 universe 几乎无交集（仿真：单行表/单值列恰好产生 finite=1）。
        # 四层修复：
        #   ① _norm_code_circ 归一化（聚宽 code 列可能纯数字/带后缀两种格式）；
        #   ② 双字段冗余：circulating_market_cap(亿元)/close 与 circulating_cap
        #      (流通股本,万股) 任一有值即得流通股本数（股），主路径 market_cap/close
        #      换算、备路径 circulating_cap 直接股本，两口径量纲一致（股）；
        #      2026-11-02 真机 DIAG 实证：valuation 表无 circulating_capitalization
        #      字段（AttributeError），正确字段名是 circulating_cap；
        #   ③ 显式 DIAG（行数/列名/circ_map 大小/匹配数/样本），下一轮日志直接定位；
        #   ④ 全市场一次查询 + 行数<100 时分块 in_ 兜底（防无 filter 查询被引擎
        #      限制返回极少行，上一轮 finite=1 疑似此因）。
        circ_fetch = (
            "def _norm_code_circ(c):\n"
            "    c = str(c)\n"
            "    if c.endswith('.0'):\n"
            "        c = c[:-2]  # numpy.float64 字符串化剥尾零\n"
            "    if '.' in c:\n"
            "        return c\n"
            "    if c.startswith(('6', '9', '5')):\n"
            "        return c + '.XSHG'\n"
            "    return c + '.XSHE'\n"
            "try:\n"
            "    _q = query(valuation.code, valuation.circulating_market_cap,\n"
            "               valuation.circulating_cap)\n"
            "    _fund = get_fundamentals(_q, date=prev_date)\n"
            "    circ_map = {}\n"
            "    _nf = len(_fund) if _fund is not None else 0\n"
            "    if _nf < 100:\n"
            "        log.info('[DIAG] circ nf=%d too few, fallback chunked in_' % _nf)\n"
            "        _fl = []\n"
            "        for _i in range(0, len(universe), 500):\n"
            "            _q2 = query(valuation.code, valuation.circulating_market_cap,\n"
            "                        valuation.circulating_cap).filter(\n"
            "                valuation.code.in_(list(universe[_i:_i + 500])))\n"
            "            try:\n"
            "                _f2 = get_fundamentals(_q2, date=prev_date)\n"
            "                if _f2 is not None and len(_f2):\n"
            "                    _fl.append(_f2)\n"
            "            except Exception:\n"
            "                pass\n"
            "        if _fl:\n"
            "            _fund = pd.concat(_fl)\n"
            "            _nf = len(_fund)\n"
            "    _close_last = close_df.iloc[-1]\n"
            "    for _, _row in _fund.iterrows():\n"
            "        _c = _row.get('code')\n"
            "        _vm = _row.get('circulating_market_cap')\n"
            "        _vc = _row.get('circulating_cap')\n"
            "        if _c is None:\n"
            "            continue\n"
            "        _k = _norm_code_circ(_c)\n"
            "        _done = False\n"
            "        if _vm is not None and _vm == _vm:\n"
            "            try:\n"
            "                _px = _close_last.get(_k)\n"
            "                if _px is not None and _px == _px and float(_px) > 0:\n"
            "                    circ_map[_k] = float(_vm) * 1e8 / float(_px)  # 亿/元 -> 股本(股)\n"
            "                    _done = True\n"
            "            except Exception:\n"
            "                pass\n"
            "        if not _done and _vc is not None and _vc == _vc:\n"
            "            try:\n"
            "                circ_map[_k] = float(_vc) * 1e4  # 万股 -> 股本(股)\n"
            "            except Exception:\n"
            "                pass\n"
            "    circ_s = pd.Series(circ_map, dtype=float).reindex(universe)\n"
            "    _n_match = int(np.isfinite(circ_s).sum())\n"
            "    if not getattr(g, 'diag_circ_shape', False):\n"
            "        g.diag_circ_shape = True\n"
            "        log.info('[DIAG] circ rows=%d cols=%s map=%d match=%d uni=%d at %s' % (\n"
            "            _nf, list(_fund.columns) if _nf else [], len(circ_map),\n"
            "            _n_match, len(universe), prev_date))\n"
            "        if _nf:\n"
            "            log.info('[DIAG] circ sample fund=%r uni=%r' % (\n"
            "                _fund[['code', 'circulating_market_cap',\n"
            "                       'circulating_cap']].head(3).to_dict('records'),\n"
            "                list(universe[:3])))\n"
            "except Exception as _ce:\n"
            "    circ_s = pd.Series(np.nan, index=universe, dtype=float)\n"
            "    g.diag_circ_err = getattr(g, 'diag_circ_err', 0) + 1\n"
            "    if g.diag_circ_err <= 3 or g.diag_circ_err % 13 == 0:\n"
            "        log.info('[DIAG] circ fetch FAIL %r at %s' % (_ce, prev_date))\n")
        # circ_s 已是流通股本数（股）：market_cap(亿)*1e8 或 capitalization(万)*1e4，
        # 不再除 close（2026-11-02 改：避免停牌股 close NaN 的次生缺失）
        derived.append("D['float_shares'] = circ_s")
        if "free_shares" in fields:
            derived.append("D['free_shares'] = D['float_shares']  # 近似，见口径声明")
        if "turnover_rate" in fields:
            # float_shares 可能为 0（circ 缺失），裸除产生 inf 会连坐整个截面，走 _safe_div
            derived.append("D['turnover_rate'] = _safe_div(D['volume'], D['float_shares'])")
        # 模板缩进补偿：首行继承模板 4 空格，其余行整体 +4
        _lines = circ_fetch.split("\n")
        circ_fetch = _lines[0] + "\n" + "\n".join("    " + ln for ln in _lines[1:])

    circ_hist_fetch = ""
    if need_circ_hist:
        # 2026-11-09 修复：std/mean/return 直接消费 float_shares/free_shares 时，
        # 逐日 get_fundamentals 取 20 日历史（单日无 filter 查询，全市场 x 多日 >
        # get_fundamentals_continuously 10000 行上限，不可用）。主路径 circulating_cap
        # (万股)x1e4（无价格依赖，跨日口径一致），兜底 circulating_market_cap/当日 close
        # 换算。reindex 到 close_df.index 对齐价格面板，使 .rolling(w).std().iloc[-1] 正确。
        circ_hist_fetch = (
            "def _norm_code_ch(c):\n"
            "    c = str(c)\n"
            "    if c.endswith('.0'):\n"
            "        c = c[:-2]\n"
            "    if '.' in c:\n"
            "        return c\n"
            "    if c.startswith(('6', '9', '5')):\n"
            "        return c + '.XSHG'\n"
            "    return c + '.XSHE'\n"
            "def _circ_day_map(_fund, _close_s):\n"
            "    _m = {}\n"
            "    if _fund is None:\n"
            "        return _m\n"
            "    for _, _row in _fund.iterrows():\n"
            "        _c = _row.get('code')\n"
            "        _vm = _row.get('circulating_market_cap')\n"
            "        _vc = _row.get('circulating_cap')\n"
            "        if _c is None:\n"
            "            continue\n"
            "        _k = _norm_code_ch(_c)\n"
            "        _done = False\n"
            "        if _vc is not None and _vc == _vc:\n"
            "            try:\n"
            "                _m[_k] = float(_vc) * 1e4  # 万股 -> 股本(股)，主路径（无价格依赖）\n"
            "                _done = True\n"
            "            except Exception:\n"
            "                pass\n"
            "        if not _done and _vm is not None and _vm == _vm:\n"
            "            try:\n"
            "                _px = _close_s.get(_k)\n"
            "                if _px is not None and _px == _px and float(_px) > 0:\n"
            "                    _m[_k] = float(_vm) * 1e8 / float(_px)  # 亿/元 -> 股本(股)，兜底\n"
            "            except Exception:\n"
            "                pass\n"
            "    return _m\n"
            "D['float_shares'] = None\n"
            "try:\n"
            "    _chdays = get_trade_days(end_date=prev_date, count=@NH@)\n"
            "    _chpan = pd.DataFrame(np.nan, index=_chdays, columns=universe, dtype=float)\n"
            "    for _ci, _day in enumerate(_chdays):\n"
            "        _close_s = close_df.loc[_day] if _day in close_df.index else close_df.iloc[-1]\n"
            "        _day_map = {}\n"
            "        try:\n"
            "            _q = query(valuation.code, valuation.circulating_market_cap,\n"
            "                valuation.circulating_cap)\n"
            "            _fund = get_fundamentals(_q, date=str(_day))\n"
            "            _day_map = _circ_day_map(_fund, _close_s)\n"
            "        except Exception:\n"
            "            pass\n"
            "        if len(_day_map) < 100:\n"
            "            _pl = []\n"
            "            for _i in range(0, len(universe), 500):\n"
            "                _q2 = query(valuation.code, valuation.circulating_market_cap,\n"
            "                    valuation.circulating_cap).filter(\n"
            "                    valuation.code.in_(list(universe[_i:_i + 500])))\n"
            "                try:\n"
            "                    _f2 = get_fundamentals(_q2, date=str(_day))\n"
            "                    _mm = _circ_day_map(_f2, _close_s)\n"
            "                    if len(_mm) >= 10:\n"
            "                        _pl.append(_mm)\n"
            "                except Exception:\n"
            "                    pass\n"
            "            if _pl:\n"
            "                _agg = {}\n"
            "                for _d in _pl:\n"
            "                    _agg.update(_d)\n"
            "                _day_map = _agg\n"
            "        _chpan.iloc[_ci] = pd.Series(_day_map, dtype=float).reindex(universe)\n"
            "    _chpan = _chpan.reindex(close_df.index)\n"
            "    D['float_shares'] = _chpan\n"
            "    if not getattr(g, 'diag_ch_shape', False):\n"
            "        g.diag_ch_shape = True\n"
            "        log.info('[DIAG] circ_hist rows=%d cols=%d finite_last=%d uni=%d at %s' % (\n"
            "            _chpan.shape[0], _chpan.shape[1],\n"
            "            int(np.isfinite(_chpan.iloc[-1]).sum()),\n"
            "            len(universe), prev_date))\n"
            "except Exception as _che:\n"
            "    g.diag_ch_err = getattr(g, 'diag_ch_err', 0) + 1\n"
            "    if g.diag_ch_err <= 3 or g.diag_ch_err % 13 == 0:\n"
            "        log.info('[DIAG] circ_hist fetch FAIL %r at %s' % (_che, prev_date))\n"
        )
        circ_hist_fetch = circ_hist_fetch.replace("@NH@", str(n_hist))
        # D['float_shares'] 已由 circ_hist_fetch 块赋值（成功=_chpan / 失败=None），此处不重复赋值，
        # 避免 try 失败时 _chpan 未定义导致 NameError。
        if "free_shares" in fields:
            if "free_shares" in hist_fields:
                derived.append("D['free_shares'] = D['float_shares']  # 近似，20 日历史")
            else:
                derived.append("D['free_shares'] = D['float_shares'].iloc[-1] if D['float_shares'] is not None else None  # 取末日截面")
        if "turnover_rate" in fields:
            derived.append("D['turnover_rate'] = _safe_div(D['volume'], D['float_shares'])")
        # 模板缩进补偿：首行继承模板 4 空格，其余行整体 +4
        _lines = circ_hist_fetch.split("\n")
        circ_hist_fetch = _lines[0] + "\n" + "\n".join("    " + ln for ln in _lines[1:])

    # ---- total_shares 两端点取数（仅表达式用到时注入）----
    # 2026-11-03 log(15) 实锤：get_fundamentals(date=<list>) 真机 parse_date 报
    # ValueError("Unknown [...] for parse_date") -> 全程空仓（traded=0）。而 circ 已证明
    # 单日无 filter 查询可行（rows=4140）。get_fundamentals_continuously 有 10000 条
    # 总行数上限（全市场x21天超限），不可用。
    # 内核语义 return(ts,w)=ts[t]/ts[t-w]-1 只依赖两个端点。修复：t-20 与 t 各一次
    # 单日查询，reindex 到 close_df.index（30 交易日），t-20 填倒数第 21 行——
    # JQ 侧 return 编译为 x.shift(w).iloc[-1]，恰好取到该行，逐位对齐内核。
    # 任一查询失败/行数<100 -> 分块 in_ 兜底 -> 仍失败 D['total_shares']=None
    # （字段检查空仓 + DIAG，诚实失败）。
    ts_fetch = ""
    if "total_shares" in fields:
        ts_fetch = (
            "def _norm_code_ts(c):\n"
            "    c = str(c)\n"
            "    if c.endswith('.0'):\n"
            "        c = c[:-2]\n"
            "    if '.' in c:\n"
            "        return c\n"
            "    if c.startswith(('6', '9', '5')):\n"
            "        return c + '.XSHG'\n"
            "    return c + '.XSHE'\n"
            "def _ts_rows_to_map(_f):\n"
            "    _m = {}\n"
            "    if _f is None:\n"
            "        return _m\n"
            "    for _, _row in _f.iterrows():\n"
            "        _c = _row.get('code')\n"
            "        _v = _row.get('capitalization')\n"
            "        if _c is None or _v is None or _v != _v:\n"
            "            continue\n"
            "        _m[_norm_code_ts(_c)] = float(_v) * 1e4  # 万股 -> 股\n"
            "    return _m\n"
            "D['total_shares'] = None\n"
            "try:\n"
            "    _tsdays = get_trade_days(end_date=prev_date, count=21)\n"
            "    _tsd0 = str(_tsdays[0])   # t-20 端点\n"
            "    _tsd1 = str(prev_date)    # t 端点\n"
            "    _m0 = {}\n"
            "    _m1 = {}\n"
            "    try:\n"
            "        _f0 = get_fundamentals(query(valuation.code, valuation.capitalization),\n"
            "                                date=_tsd0)\n"
            "        _m0 = _ts_rows_to_map(_f0)\n"
            "    except Exception as _e0:\n"
            "        if not getattr(g, 'diag_ts0_err', False):\n"
            "            g.diag_ts0_err = True\n"
            "            log.info('[DIAG] total_shares t-20 fetch FAIL %r at %s' % (_e0, prev_date))\n"
            "    try:\n"
            "        _f1 = get_fundamentals(query(valuation.code, valuation.capitalization),\n"
            "                                date=_tsd1)\n"
            "        _m1 = _ts_rows_to_map(_f1)\n"
            "    except Exception as _e1:\n"
            "        if not getattr(g, 'diag_ts1_err', False):\n"
            "            g.diag_ts1_err = True\n"
            "            log.info('[DIAG] total_shares t fetch FAIL %r at %s' % (_e1, prev_date))\n"
            "    if len(_m0) < 100 or len(_m1) < 100:\n"
            "        log.info('[DIAG] total_shares rows t-20=%d t=%d too few, fallback chunked in_' % (\n"
            "            len(_m0), len(_m1)))\n"
            "        for _slot, _day in ((0, _tsd0), (1, _tsd1)):\n"
            "            _pl = []\n"
            "            for _i in range(0, len(universe), 500):\n"
            "                _q2 = query(valuation.code, valuation.capitalization).filter(\n"
            "                    valuation.code.in_(list(universe[_i:_i + 500])))\n"
            "                try:\n"
            "                    _f2 = get_fundamentals(_q2, date=_day)\n"
            "                    _mm = _ts_rows_to_map(_f2)\n"
            "                    if len(_mm) >= 10:\n"
            "                        _pl.append(_mm)\n"
            "                except Exception:\n"
            "                    pass\n"
            "            if _pl:\n"
            "                _agg = {}\n"
            "                for _d in _pl:\n"
            "                    _agg.update(_d)\n"
            "                if _slot == 0:\n"
            "                    _m0 = _agg\n"
            "                else:\n"
            "                    _m1 = _agg\n"
            "    if len(_m0) >= 100 and len(_m1) >= 100:\n"
            "        _ix = close_df.index\n"
            "        _pan = pd.DataFrame(np.nan, index=_ix, columns=universe, dtype=float)\n"
            "        _r0 = _ix[-21] if len(_ix) >= 21 else _ix[0]\n"
            "        _pan.loc[_r0] = pd.Series(_m0, dtype=float)\n"
            "        _pan.loc[_ix[-1]] = pd.Series(_m1, dtype=float)\n"
            "        _pan = _pan.ffill().bfill()\n"
            "        D['total_shares'] = _pan\n"
            "        if not getattr(g, 'diag_ts_shape', False):\n"
            "            g.diag_ts_shape = True\n"
            "            log.info('[DIAG] total_shares rows=%d cols=%d finite_last=%d uni=%d at %s' % (\n"
            "                _pan.shape[0], _pan.shape[1],\n"
            "                int(np.isfinite(_pan.iloc[-1]).sum()),\n"
            "                len(universe), prev_date))\n"
            "    else:\n"
            "        log.info('[DIAG] total_shares insufficient t-20=%d t=%d at %s' % (\n"
            "            len(_m0), len(_m1), prev_date))\n"
            "except Exception as _te:\n"
            "    g.diag_ts_err = getattr(g, 'diag_ts_err', 0) + 1\n"
            "    if g.diag_ts_err <= 3 or g.diag_ts_err % 13 == 0:\n"
            "        log.info('[DIAG] total_shares fetch FAIL %r at %s' % (_te, prev_date))\n"
        )
        _lines = ts_fetch.split("\n")
        ts_fetch = _lines[0] + "\n" + "\n".join("    " + ln for ln in _lines[1:])

    # 字段完整性检查：表达式需要的键必须全部非 None（缺失即 DIAG 日志 + return，
    # 宁可空仓也要留下可诊断日志，避免"无组合收益"却无迹可寻）
    # 只检查表达式真正读到的键：amount 的内部实现键 money 不入清单（其空值由
    # POST_DERIVED 的 volume*close 兜底处理并打 DIAG）；volume 只在 turnover_rate
    # 派生需要时才检查——free_shares/float_shares 派生不需要 volume（2026-11-01
    # 实证：误加 volume 检查导致 combine/free_shares 因子每周 field volume None
    # 直接 return、全程空仓）。
    check_keys = set(fields)
    if "turnover_rate" in fields:
        check_keys.add("volume")
    check_lines = []
    for f in sorted(check_keys):
        check_lines += [
            "if D.get('%s') is None:" % f,
            "    if not getattr(g, 'diag_field_none', False):",
            "        log.info('[DIAG] field %s None at %%s' %% prev_date)" % f,
            "        g.diag_field_none = True",
            "    return",
        ]
    check_code = "\n    ".join(check_lines)

    # 派生后置检查：circ 有限值 DIAG + money 兜底（均在字段检查之前执行）
    post = []
    if need_circ:
        # 2026-11-09 修正：float_shares 被 TS 消费（need_circ_hist）时为 20 日 DataFrame，
        # 对末日截面数有限值；否则为单行 Series，直接数。
        _circ_fin_expr = ("int(np.isfinite(D['float_shares'].iloc[-1]).sum())"
                          if need_circ_hist
                          else "int(np.isfinite(D['float_shares']).sum())")
        post += [
            # 2026-11-02 log 实证：D['float_shares'] 是单行 Series，
            # .iloc[-1] 取成标量 -> isfinite(标量).sum() 恒为 0/1 -> 每周误杀 return。
            # 正确写法：直接对 Series 数有限值。
            "n_circ_fin = " + _circ_fin_expr,
            "if n_circ_fin < 100:",
            "    g.diag_circ_low = getattr(g, 'diag_circ_low', 0) + 1",
            "    if g.diag_circ_low <= 3 or g.diag_circ_low % 13 == 0:",
            "        log.info('[DIAG] circ finite=%d < 100 at %s (low_weeks=%d)' % (n_circ_fin, prev_date, g.diag_circ_low))",
            "    return",
        ]
    if "amount" in fields:
        # 2026-11-01 log(7) 实锤：旧阈值数全窗口矩阵（30天×全池），零星正值即>=30，
        # 兜底永不触发（money_fb=0）而因子实际消费的是最后一行。
        # 修正：只数最后一行（iloc[-1]）；errstate 压掉 NaN>0 的 RuntimeWarning。
        post += [
            "with np.errstate(invalid='ignore'):",
            "    n_money_pos = int(np.nansum(D['amount'].iloc[-1].values > 0)) if D.get('amount') is not None else 0",
            "if D.get('amount') is None or n_money_pos < 30:",
            "    g.diag_money_fb = getattr(g, 'diag_money_fb', 0) + 1",
            "    if g.diag_money_fb <= 3 or g.diag_money_fb % 13 == 0:",
            "        log.info('[DIAG] money_pos=%d < 30 -> fallback volume*close at %s' % (n_money_pos, prev_date))",
            "    if D.get('volume') is not None and D.get('close') is not None:",
            "        D['amount'] = D['volume'] * D['close']",
            "        with np.errstate(invalid='ignore'):",
            "            n_v_pos = int(np.nansum(D['volume'].iloc[-1].values > 0))",
            "    else:",
            "        n_v_pos = 0",
            "    if n_v_pos < 30:",
            "        g.diag_vol_dead = getattr(g, 'diag_vol_dead', 0) + 1",
            "        if g.diag_vol_dead <= 3 or g.diag_vol_dead % 13 == 0:",
            "            log.info('[DIAG] volume_pos=%d also dead -> amount unusable at %s' % (n_v_pos, prev_date))",
        ]
    post_code = post[0] + "\n" + "\n".join("    " + ln for ln in post[1:]) if post else ""

    decl_lines = []
    for f in sorted(fields):
        decl_lines.append(_FIELD_DECL[f])
    field_decl = "\n".join(decl_lines) if decl_lines else "#  (none)"

    repl = {
        "FACTOR_ID": factor_id,
        "FACTOR_LABEL": label,
        "WINDOW_START": window[0],
        "WINDOW_END": window[1],
        "LOOKBACK": lookback,
        "TOP_N": top_n,
        "HOLD_DAYS": int(horizon) if horizon is not None else 5,
        "TIER": tier if tier is not None else "-",
        "HORIZON": str(horizon) if horizon is not None else "-",
        "FIELD_DECL": field_decl,
        "PRICE_FIELDS": ", ".join("'%s'" % f for f in price_fields),
        "PRICE_UNWRAP": "\n    ".join(price_unwrap),
        "CIRC_FETCH": circ_fetch,
        "CIRC_HIST_FETCH": circ_hist_fetch,
        "TOTAL_TS_FETCH": ts_fetch,
        "DERIVED": "\n    ".join(derived) if derived else "",
        "POST_DERIVED": post_code,
        "FIELD_CHECKS": check_code,
        "EXPR": expr,
    }
    script = TEMPLATE
    for key, val in repl.items():
        script = script.replace("%%(%s)s" % key, str(val))
    leftover = re.findall(r"%\([A-Z_]+\)s", script)
    if leftover:
        raise ValueError("unresolved template placeholders: %s" % leftover)

    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(script)
    return out_path


def _max_window(ast):
    if not isinstance(ast, dict):
        return 0
    w = int(ast.get("window", 0))
    return max([w] + [_max_window(a) for a in ast.get("args", [])])


# ---------------------------------------------------------------------------
# CLI：批量编译 6 个候选
# ---------------------------------------------------------------------------

CANDIDATES = [
    # (bundle_dir, label, top_n, tier)
    # 宽度定档来自研究侧 E1 topn_curve（2026-11-01 N 扫描，h=5 label 研究窗）：
    #   A 档头部集中（N*<=20）→ 10；B 档缓降/驼峰（20<N*<500）→ 50；
    #   C 档头部有毒（top5<全池）→ 100 仅作宽组合对照证据，不做 top 纯多头。
    ("run_2d21af1c28714bc3a5a89e94838b8882", "close_std2_over_mean2_neg", 10, "A"),
    ("run_e0ca84ff9f9f476c9bdf39436f3bf3dd", "close_ret10_neg", 100, "C"),
    ("run_57e322eff63c4f58ba4e793d04c87f1b", "combine_std_cv_free_shares", 10, "A"),
    ("run_97178829082749ef892c5b2993cd6382", "amount_ret20_zscore_neg", 10, "A"),
    ("run_9becb7a68ddc48ae91c3da92f82bc87c", "free_shares_x_amount_low_rank", 10, "A"),
    ("run_d473502a199e472bb74998f7ed9d93ad", "turnover_ma5_over_ma20_neg", 50, "B"),
]

BUNDLES_ROOT = ("data/fuxi_unified/runs/unified_c7646748be5a721fe7b0ad2d/"
                "research/campaign_c7646748be5a721fe7b0ad2d/bundles")


def build_all(out_dir="research/factor_alchemy/jq_live_20261101"):
    for bundle, label, top_n, tier in CANDIDATES:
        cand_path = os.path.join(BUNDLES_ROOT, bundle, "candidate.json")
        with open(cand_path, encoding="utf-8") as fh:
            cand = json.load(fh)
        ast = cand["canonical_ast"]
        fid = cand["candidate_id"][:16]
        out = os.path.join(out_dir, "jq_live_%s_%s.py" % (label, fid))
        generate(ast, cand["candidate_id"], label, out, top_n=top_n, tier=tier)
        print("generated:", out, "top_n=%d tier=%s" % (top_n, tier))


# ---------------------------------------------------------------------------
# CLI：批量编译 2026-11-03 批次（5 个 JQ candidate，unified_98b5ec0458add2b4166e3cea）
# ---------------------------------------------------------------------------

CANDIDATES_20261103 = [
    # (bundle_dir, label, top_n, tier, horizon)
    # 宽度定档来自研究侧 E1 topn_curve（2026-11-03 N 定档，485 sessions 研究窗）：
    #   5 个 candidate 全部 tier=A（head_concentrated，N*=5x2 / 10x3）-> TOP_N=10。
    # horizon = 研究侧 preferred_horizon（只写头注释；脚本仍按历史库口径周频）。
    ("run_662643a5e99a43069dbe0d42ee7fad98", "close_ret5_sq_neg", 10, "A", 10),
    ("run_a1d7f85a4b744d8a82bd4c8847836b6d", "free_neg_plus_ret5sq_neg", 10, "A", 20),
    ("run_b5248053f61a4501adfe91a2ef2a3276", "totalshare_cv10_amt_combo", 10, "A", 10),
    ("run_db430c272a2a4ead90555b710f8a6596", "free_neg_x_cv10_amt", 10, "A", 10),
    ("run_32ac1918a330412ca3aea7bb14bfbeee", "cv10_free_log_div_amt_sq", 10, "A", 10),
]

BUNDLES_ROOT_20261103 = ("data/fuxi_unified/runs/unified_98b5ec0458add2b4166e3cea/"
                         "research/campaign_98b5ec0458add2b4166e3cea/bundles")


def build_all_20261103(out_dir="research/factor_alchemy/jq_live_20261103"):
    manifest = []
    for bundle, label, top_n, tier, horizon in CANDIDATES_20261103:
        cand_path = os.path.join(BUNDLES_ROOT_20261103, bundle, "candidate.json")
        with open(cand_path, encoding="utf-8") as fh:
            cand = json.load(fh)
        ast = cand["canonical_ast"]
        fid = cand["candidate_id"]
        out = os.path.join(out_dir, "jq_live_%s_%s.py" % (label, fid[:16]))
        generate(ast, fid, label, out, top_n=top_n, tier=tier, horizon=horizon)
        sha = hashlib.sha256(open(out, "rb").read()).hexdigest()
        manifest.append({
            "candidate_id": fid,
            "label": label,
            "top_n": top_n,
            "tier": tier,
            "preferred_horizon": horizon,
            "file": os.path.basename(out),
            "script_sha256": sha,
        })
        print("generated:", out, "top_n=%d tier=%s h=%d" % (top_n, tier, horizon))
    with open(os.path.join(out_dir, "_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "generated_at": "2026-11-03",
            "run_id": "unified_98b5ec0458add2b4166e3cea",
            "compiler": "jq_ast_live.py (2026-11-03 square/log/add/total_shares 扩展)",
            "window": ["2021-01-01", "2026-09-30"],
            "pool": "全市场 universe_filter 四层口径，无代码序截断",
            "items": manifest,
        }, fh, ensure_ascii=False, indent=2)
    print("manifest written:", os.path.join(out_dir, "_manifest.json"))


if __name__ == "__main__":
    # 注意：不重跑 build_all()——11-01 六因子已定案（jq_live_20261101/ 字节冻结），
    # 新模板（_safe_log/HORIZON）再生成会改变其 sha256。旧批次如需再生成请显式调用。
    build_all_20261103()
