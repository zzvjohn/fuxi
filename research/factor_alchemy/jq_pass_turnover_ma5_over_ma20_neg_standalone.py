# -*- coding: utf-8 -*-
# ============================================================
# 伏羲现场计算型 JQ standalone（AST 编译产物）
# 因子: turnover_ma5_over_ma20_neg
# factor_id: factor_dad0485ca59d78cf9525c70e21d3c390561079fb26f1753e084935a7b202402b
# 生成器: research/factor_alchemy/jq_ast_live.py (2026-11-01 窗口对齐铁律)
#
# 【回测区间】2021-01-01 ~ 2026-09-30（与历史因子库 JQ 因子对齐）
# 【选股】全市场 universe_filter 四层口径（板块0/3/6 + 上市>=250天 + 非ST/退 + 成交额20日均值>=截面30%分位），无代码序截断
# 【宽度档位】topn_curve tier=B
# 【调仓】周频（开盘），top_n=50 等权（N 由研究侧 E1 topn_curve 三档宽度定档）
# 【成本】对齐历史因子库：佣金万1、印花税千1(卖)、FixedSlippage(0.003)
# 【口径声明】
#  * turnover_rate: volume/float_shares（与 tushare daily_basic 定义同形）
# 【超时自救】若撞 1800s：先缩短回测区间，其次降低 LOOKBACK，绝不用代码序截断换速度
# ============================================================
import json
import numpy as np
import pandas as pd
from jqdata import *
from scipy.stats import spearmanr

WINDOW_START = "2021-01-01"
WINDOW_END = "2026-09-30"
LOOKBACK = 30
TOP_N = 50
FACTOR_ID = "factor_dad0485ca59d78cf9525c70e21d3c390561079fb26f1753e084935a7b202402b"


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


def _factor_vals(D):
    """AST 编译因子表达式，返回截面 Series（index=universe）。"""
    vals = (-(_rank_pct((_safe_div((D['turnover_rate']).rolling(5, min_periods=5).mean(), (D['turnover_rate']).rolling(20, min_periods=20).mean())).iloc[-1])))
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
    run_weekly(rebalance, 1, time="open", reference_security="000300.XSHG")
    run_daily(record_nav, time="after_close")
    log.info("Fuxi live AST factor=%s id=%s window=%s..%s top_n=%d" % (
        "turnover_ma5_over_ma20_neg", FACTOR_ID, WINDOW_START, WINDOW_END, TOP_N))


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
    # L4 成交额流动性门控：近20日均值 >= 截面30%分位（查询失败保持未过滤池，绝不滤空）
    _thr = -1.0
    try:
        _m = get_price(universe, count=20, end_date=prev_date, frequency="daily",
                       fields=["money"], skip_paused=False, fq="pre")
        _mdf = _unwrap_panel(_m, "money")
        if _mdf is not None and _mdf.shape[0] >= 10 and _mdf.shape[1] > 0:
            _amt20 = _mdf.mean(axis=0)
            _thr = float(_amt20.quantile(0.30))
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
                       fields=['open', 'close', 'low', 'volume'], skip_paused=False, fq="pre")
    except Exception as _e:
        if not getattr(g, "diag_px_err", False):
            log.info("[DIAG] get_price FAILED at %s: %r" % (prev_date, _e))
            g.diag_px_err = True
        return
    D = {}
    close_df = _unwrap_panel(px, 'close')
    D['close'] = close_df  # 因子表达式统一经 D 访问，close 必须入 D
    D['open'] = _unwrap_panel(px, 'open')
    D['low'] = _unwrap_panel(px, 'low')
    D['volume'] = _unwrap_panel(px, 'volume')
    if close_df is None or close_df.shape[0] < 22 or close_df.shape[1] == 0:
        if not getattr(g, "diag_no_data", False):
            log.info("[DIAG] get_price empty/insufficient at %s" % prev_date)
            g.diag_no_data = True
        return

    def _norm_code_circ(c):
        c = str(c)
        if c.endswith('.0'):
            c = c[:-2]  # numpy.float64 字符串化剥尾零
        if '.' in c:
            return c
        if c.startswith(('6', '9', '5')):
            return c + '.XSHG'
        return c + '.XSHE'
    try:
        _q = query(valuation.code, valuation.circulating_market_cap,
                   valuation.circulating_cap)
        _fund = get_fundamentals(_q, date=prev_date)
        circ_map = {}
        _nf = len(_fund) if _fund is not None else 0
        if _nf < 100:
            log.info('[DIAG] circ nf=%d too few, fallback chunked in_' % _nf)
            _fl = []
            for _i in range(0, len(universe), 500):
                _q2 = query(valuation.code, valuation.circulating_market_cap,
                            valuation.circulating_cap).filter(
                    valuation.code.in_(list(universe[_i:_i + 500])))
                try:
                    _f2 = get_fundamentals(_q2, date=prev_date)
                    if _f2 is not None and len(_f2):
                        _fl.append(_f2)
                except Exception:
                    pass
            if _fl:
                _fund = pd.concat(_fl)
                _nf = len(_fund)
        _close_last = close_df.iloc[-1]
        for _, _row in _fund.iterrows():
            _c = _row.get('code')
            _vm = _row.get('circulating_market_cap')
            _vc = _row.get('circulating_cap')
            if _c is None:
                continue
            _k = _norm_code_circ(_c)
            _done = False
            if _vm is not None and _vm == _vm:
                try:
                    _px = _close_last.get(_k)
                    if _px is not None and _px == _px and float(_px) > 0:
                        circ_map[_k] = float(_vm) * 1e8 / float(_px)  # 亿/元 -> 股本(股)
                        _done = True
                except Exception:
                    pass
            if not _done and _vc is not None and _vc == _vc:
                try:
                    circ_map[_k] = float(_vc) * 1e4  # 万股 -> 股本(股)
                except Exception:
                    pass
        circ_s = pd.Series(circ_map, dtype=float).reindex(universe)
        _n_match = int(np.isfinite(circ_s).sum())
        if not getattr(g, 'diag_circ_shape', False):
            g.diag_circ_shape = True
            log.info('[DIAG] circ rows=%d cols=%s map=%d match=%d uni=%d at %s' % (
                _nf, list(_fund.columns) if _nf else [], len(circ_map),
                _n_match, len(universe), prev_date))
            if _nf:
                log.info('[DIAG] circ sample fund=%r uni=%r' % (
                    _fund[['code', 'circulating_market_cap',
                           'circulating_cap']].head(3).to_dict('records'),
                    list(universe[:3])))
    except Exception as _ce:
        circ_s = pd.Series(np.nan, index=universe, dtype=float)
        g.diag_circ_err = getattr(g, 'diag_circ_err', 0) + 1
        if g.diag_circ_err <= 3 or g.diag_circ_err % 13 == 0:
            log.info('[DIAG] circ fetch FAIL %r at %s' % (_ce, prev_date))
    
    D['float_shares'] = circ_s
    D['turnover_rate'] = _safe_div(D['volume'], D['float_shares'])
    n_circ_fin = int(np.isfinite(D['float_shares']).sum())
    if n_circ_fin < 100:
        g.diag_circ_low = getattr(g, 'diag_circ_low', 0) + 1
        if g.diag_circ_low <= 3 or g.diag_circ_low % 13 == 0:
            log.info('[DIAG] circ finite=%d < 100 at %s (low_weeks=%d)' % (n_circ_fin, prev_date, g.diag_circ_low))
        return
    if D.get('turnover_rate') is None:
        if not getattr(g, 'diag_field_none', False):
            log.info('[DIAG] field turnover_rate None at %s' % prev_date)
            g.diag_field_none = True
        return
    if D.get('volume') is None:
        if not getattr(g, 'diag_field_none', False):
            log.info('[DIAG] field volume None at %s' % prev_date)
            g.diag_field_none = True
        return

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

    # ---- Step 4: 滞后 IC（上周 rank -> 本周收益 spearmanr，历史库口径）----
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
    # 科创板(688)引擎拒绝市价单（"科创板市价单需指定对手方限价"，2026-11-01 日志实锤），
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
            if s.startswith("688") and _cd5 is not None:
                try:
                    order_target(s, 0, LimitOrderStyle(_cd5[s].low_limit))
                except Exception:
                    order_target_value(s, 0)
            else:
                order_target_value(s, 0)
    # 买入：按 available_cash/剩余只数 预算，逐笔刷新；不足最小申报单位(100/688为200股)即跳过，
    # 消除 log(8) 中"资金不足、下单数量<N股"的尾单报错（2026-11-01 实锤）。
    _cash = context.portfolio.available_cash
    for _i, s in enumerate(targets):
        _n_left = len(targets) - _i
        _value = _cash / _n_left if _n_left > 0 else 0.0
        if _value <= 0:
            continue
        if s.startswith("688") and _cd5 is not None:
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
        log.info("[IC] %s NO IC RECORDS" % "turnover_ma5_over_ma20_neg")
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
        "turnover_ma5_over_ma20_neg", n, ic_mean, icir, pos_ratio * 100, ic_std))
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
