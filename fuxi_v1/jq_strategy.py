"""A single StrategyIR compiled into a JQ historical replay and parity export.

Diagnostic scripts log intent only. Backtest orders require an authority receipt,
and the generated script refuses simulation/live run types.
"""

import hashlib
from pathlib import Path
from .contracts import canonical, digest, require


RUNTIME = '''
# 科创板市价单的保护限价对象。聚宽回测环境一般已注入全局名，这里再做一次显式
# 导入兜底：本地 py3 只 compile 不执行，jqdata 不存在导致的 ImportError 被吞掉。
try:
    from jqdata import MarketOrderStyle
except Exception:
    pass

DAY_EXPORT = {}

# ===== P-20261031-003 主动冲击成本：金额维度计提 =====
# 聚宽日线 09:30 撮合的成交价恒等于当日开盘价。2026-10-31 实测 ff6fec7f 真实回传
# 950/950 笔成交价 == 快照 open，隐含滑点 0.0000bp（逐笔反算，负值 0 笔，
# ≥5bp 也是 0 笔）。原因是价格格点太粗：一跳(0.01 元)在本策略实际持仓价位上折合
# <3 元 53bp / 3-6 元 25bp / 6-12 元 15bp，10bp 的 set_slippage 在任何一档都小于
# 一跳，被 0.01 格点抹成 0。**价格维度能表达的最小成本是 15bp，不是 5bp**——
# 所以这里不存在「调大滑点参数」这种修法，只能是金额维度计提：
# 每笔成交按「成交额 × slippage_bps」计入 IMPACT_RESERVE，该储备永久不参与再投资
# （等价于把成本付给市场），并作为下一期尺仓本金的扣减项。平台滑点同时置 0，
# 保证成本只有一个来源、可逐笔对账。
IMPACT_BPS = float(FROZEN["execution"]["slippage_bps"])
IMPACT_RESERVE = 0.0
IMPACT_TODAY = 0.0
TRADED_TODAY = 0.0

def _accrue_impact(receipt, reference):
    """按成交额计提单边主动冲击成本，返回本笔金额。

    优先用回执的 filled/price（真实成交额）；拿不到就退回委托参考价估算。
    只对已成交部分计提——被拒/未成交的委托没有成本，不能按意图计费。
    """
    global IMPACT_RESERVE, IMPACT_TODAY, TRADED_TODAY
    qty = getattr(receipt, "filled", None)
    price = getattr(receipt, "price", None)
    if qty is None or not (float(qty) > 0):
        return 0.0
    px = float(price) if price else float(reference)
    if not (px > 0):
        return 0.0
    notional = float(qty) * px
    fee = notional * IMPACT_BPS / 10000.0
    IMPACT_RESERVE += fee
    IMPACT_TODAY += fee
    TRADED_TODAY += notional
    return fee

def _signal_scores(signal_session):
    # 选股信号：纯因子截面已内嵌为 dense rank 数组（FROZEN["factor_ranks"]，按
    # FROZEN["instruments"] 顺序，-1=缺失）。选股(等权 top_n)与 IC(Spearman) 都只依赖
    # 值的相对顺序，存整数排名与存原始浮点值完全等价，体积却从每截面 5169 个
    # code+float 压到 5169 个整数，满足聚宽 10240KB 代码上限。
    rows = [r for r in FROZEN["ir"]["decisions"] if r["signal_session"] == signal_session]
    require(len(rows) == 1, "unregistered/duplicate signal session")
    ranks = FROZEN["factor_ranks"][signal_session]
    return {c: (None if r < 0 else r) for c, r in zip(FROZEN["instruments"], ranks)}

def planned_targets(signal_session, prior_weights=None):
    require(digest(FROZEN) == FROZEN_HASH, "frozen plan changed")
    return target_weights(_signal_scores(signal_session), FROZEN["ir"]["strategy"], prior_weights)

def _set_execution_cost(day):
    cost = FROZEN["execution"]
    rate = cost["sell_tax"]
    for effective, scheduled in sorted(cost.get("sell_tax_schedule", [])):
        if effective <= day:
            rate = scheduled
    set_order_cost(OrderCost(open_tax=0, close_tax=float(rate),
                            open_commission=float(cost["buy_commission"]), close_commission=float(cost["sell_commission"]),
                            min_commission=float(cost["minimum_commission"])), type="stock")

def _declared_window(context):
    params = getattr(context, "run_params", None)
    start = str(getattr(params, "start_date", "") or "")
    end = str(getattr(params, "end_date", "") or "")
    return start[:10], end[:10]

def announce_window(context):
    """P-20261030-012：回测区间与冻结决策窗口不重叠时，`rebalance` 会因
    `rows` 为空逐日 return，日志只剩 holdings:{} / orders:[] / nav 恒为初始
    资金——与「因子没有收益」在表面上完全一致，极易误判。此处把 IR 窗口显式
    打进日志，越界直接 ERROR，杜绝这种沉默失败。
    """
    span = [r["execution_session"] for r in FROZEN["ir"]["decisions"]]
    first, last = span[0], span[-1]
    log.info("Fuxi frozen IR window = " + first + " .. " + last
             + " (" + str(len(span)) + " rebalance sessions, "
             + str(len(FROZEN["instruments"])) + " instruments)")
    start, end = _declared_window(context)
    if not start or not end:
        return
    if end < first or start > last:
        log.error("Fuxi WINDOW MISMATCH: backtest " + start + ".." + end
                  + " does not intersect frozen IR window " + first + ".." + last
                  + "; every rebalance will be skipped and the account stays flat. "
                  + "Re-run with the backtest range inside the IR window.")
    elif start < first:
        log.info("Fuxi WINDOW PARTIAL: backtest starts " + start
                 + " before the IR window; no orders until " + first + ".")
    elif end > last:
        log.info("Fuxi WINDOW PARTIAL: backtest ends " + end
                 + " after the IR window; no orders after " + last + ".")

def initialize(context):
    require(context.run_params.type in ("simple_backtest", "full_backtest"),
            "this frozen historical plan only supports backtests")
    set_option("avoid_future_data", True)
    set_option("use_real_price", True)
    cost = FROZEN["execution"]
    _set_execution_cost(str(context.current_dt.date()))
    # P-20261031-003: 平台滑点置 0。实测 PriceRelatedSlippage(2 倍 5bp) 在日线开盘撮合下
    # 完全无效（950/950 笔成交价 == open，0.0000bp），留着只会让「声明成本」与「实收
    # 成本」继续脱钩；成本一律由 IMPACT_RESERVE 显式计提，单一来源、可对账。
    set_slippage(FixedSlippage(0))
    run_daily(rebalance, time="open")
    _ic_init(context)
    log.info("Fuxi frozen IR; orders enabled=" + str(FROZEN["backtest_orders_allowed"]))
    announce_window(context)

def _normalize_lot(delta, current, buy_lot, sell_lot):
    """P-20261030-001 (D3): 把委托量归一化到聚宽可接受的整手。

    `target` 本身是 buy_lot 整数倍，但 `current` 经送转/配股后可能带零股，差值
    因此不是整手，聚宽会以「开仓/平仓数量不能小于100」直接拒单（不报错、静默
    少成交）。买入向下取整到 buy_lot；卖出向下取整到 sell_lot；仅当要卖光全部
    持仓时保留零股（聚宽允许整笔清仓卖出零股，不允许部分卖出零股）。
    """
    if not delta:
        return 0
    if delta > 0:
        return int(delta//max(int(buy_lot), 1))*max(int(buy_lot), 1)
    if abs(delta) >= int(current):
        return delta
    return -int((-delta)//max(int(sell_lot), 1))*max(int(sell_lot), 1)


def _signal_summary(scores):
    """导出瘦身：signal 原本是 5169 项全量 {code: rank}，单行到 153KB 量级，正好撞上
    聚宽单行日志上限（实测截断在 151,784-151,899 字符，末尾补 ...），把字母序排在
    signal 之后的
    target_weights 整段切掉——2026-10-30 ff6fec7f 的 93/93 条决策日导出全部中招，
    表面上像是「权重全算成 null」。对账只需要可复现的指纹，不需要逐票快照。
    """
    import hashlib
    codes = sorted(scores)
    payload = "|".join([c + ":" + ("-" if scores[c] is None else str(scores[c])) for c in codes])
    return {"n": len(codes), "rank_sha": hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]}


def _slim_weights(weights):
    """target_weights 只保留非零项（等权 top_n，实际 6-8 只），浮点截到 1e-6。"""
    if weights is None:
        return None
    return dict((k, round(float(v), 6)) for k, v in sorted(weights.items()) if abs(float(v)) > 1e-9)


def _protective_style(code, delta, reference, data):
    """科创板(688)市价单必须带保护限价，否则聚宽直接拒单：
    error=科创板市价单需要指定保护限价，取值必须大于 0 且小于 1 万元。

    2026-10-30 ff6fec7f 实测 930 笔委托里 47 笔被拒、688 委托 100% 失败
    （688119 21 次 / 688055 17 次），组合因此缺腿（目标 7 只实际只成交 6 只）。
    这是下单参数问题，不是信号问题。

    保护价取当日涨跌停价：买入用 high_limit、卖出用 low_limit，是规则允许范围内
    最宽的保护，语义等价于「不限滑点」的市价单——只解除平台参数校验，不改变撮合
    结果。涨跌停取不到时按参考价上下 2% 兜底。非 688 返回 (None, 0.0) 走默认市价单。
    """
    if not code.startswith("688"):
        return None, 0.0
    limit = 0.0
    try:
        item = data[FROZEN["instrument_mapping"][code]]
        limit = float(item.high_limit if delta > 0 else item.low_limit)
    except Exception:
        limit = 0.0
    if not (limit > 0):
        limit = float(reference) * (1.02 if delta > 0 else 0.98)
    try:
        return MarketOrderStyle(limit), limit
    except NameError:
        log.warn("Fuxi STAR protective-limit style unavailable; 688 orders will be rejected")
        return None, 0.0


def rebalance(context):
    global DAY_EXPORT, IMPACT_TODAY, TRADED_TODAY
    require(digest(FROZEN) == FROZEN_HASH, "frozen plan changed")
    day = str(context.current_dt.date())
    _set_execution_cost(day)
    IMPACT_TODAY = 0.0
    TRADED_TODAY = 0.0
    DAY_EXPORT = {"key":day,"signal":None,"target_weights":None,"orders":[]}
    rows = [r for r in FROZEN["ir"]["decisions"] if r["execution_session"] == day]
    if not rows:
        return
    row = rows[0]
    require(row["signal_session"] < day, "future or same-day signal")
    inverse = {v:k for k,v in FROZEN["instrument_mapping"].items()}
    require(set(context.portfolio.positions) <= set(inverse), "unregistered position mapping")
    positions = {inverse[c]:p for c,p in context.portfolio.positions.items()}
    codes = sorted(set(FROZEN["instruments"]) | set(positions))
    references, volumes = {}, {}
    for code in codes:
        frame = get_price(FROZEN["instrument_mapping"][code], start_date=row["signal_session"], end_date=row["signal_session"],
                          frequency="daily", fields=["close", "volume"], skip_paused=False, fq=None)
        # P-20261029: 停牌/退市整理股 get_price 可返回空 frame 或 NaN/0 close；沿用 IC
        # 结算的 o>0/c>0 防御口径，跳过无法定价的股票，而非 require 中断整个回测。
        if frame is None or len(frame) != 1:
            continue
        close = float(frame.iloc[0]["close"])
        vol = float(frame.iloc[0]["volume"])
        if not (close > 0):
            continue
        references[code], volumes[code] = close, vol
    nav = float(context.portfolio.available_cash) + sum(float(p.total_amount)*references[c] for c,p in positions.items() if c in references)
    require(nav > 0, "nonpositive sizing NAV")
    # P-20261031-003: 尺仓本金 = 毛净值 - 已计提冲击成本。聚宽账户里的这笔钱仍是现金，
    # 但语义上已经付给市场了，必须从可投资本金里永久剔除，否则净值被系统性高估 5bp/边
    # 的冲击成本（全窗口 950 笔 = 6.8 万元 = 期末净值 3.96%）。
    investable = nav - IMPACT_RESERVE
    require(investable > 0, "nonpositive investable NAV after impact reserve")
    prior = {c: float(p.total_amount)*references[c]/investable for c,p in positions.items() if c in references}
    scores = _signal_scores(row["signal_session"])
    weights = target_weights(scores, FROZEN["ir"]["strategy"], prior)
    slim = _slim_weights(weights)
    DAY_EXPORT.update(signal=_signal_summary(scores),target_weights=slim)
    # 独立通道：即使主导出行将来又被别的字段撑爆，目标权重仍有一条小行可对账。
    log.info("FUXI_TARGETS " + json.dumps({"session":day,"signal_session":row["signal_session"],
        "target_weights":slim,"ir_hash":FROZEN["ir"]["ir_hash"],
        "nav_gross":round(nav,2),"investable":round(investable,2),
        "impact_reserve":round(IMPACT_RESERVE,2)}, sort_keys=True))
    if weights is None:
        return
    cost, intents = FROZEN["execution"], []
    for code in sorted(set(weights) | set(positions)):
        if code not in references or not (references[code] > 0):
            continue
        current = positions[code].total_amount if code in positions else 0
        rule = rule_for(code) if cost.get("rule_source") == "board" else None
        target = desired_shares(investable*weights.get(code,0),references[code],rule) if rule else int(investable*weights.get(code,0)/references[code]/cost["buy_lot"])*cost["buy_lot"]
        delta = target-current
        cap = int(volumes[code]*float(cost["participation"])/cost["buy_lot"])*cost["buy_lot"]
        delta = max(-cap, min(cap, delta))
        if rule:
            raw_cap=int(volumes[code]*float(cost['participation']))
            if delta>0:delta=buy_quantity(min(target-current,raw_cap),rule,order_type='market')
            elif delta<0:
                settled=int(positions[code].closeable_amount) if code in positions else 0
                delta=-board_sell_quantity(current-target,int(current),settled,raw_cap,rule,order_type='market')
        if delta:
            # P-20261030-001 (D3): 主板路径 target 已按 buy_lot 取整，但 current 经送转/
            # 配股后可能是零股（如 11900→14280），delta 因此不是整手，聚宽直接拒单
            # （"开仓/平仓数量不能小于100"，12c72aa2 日志 403/449 条）。此处把 delta
            # 归一化到整手；仅"整笔清仓"放行零股（聚宽允许全部卖出，不允许部分卖零股）。
            # 板块规则路径由 buy_quantity/board_sell_quantity 自带手数合约，不再覆盖。
            if rule is None:
                delta = _normalize_lot(delta, current, int(cost["buy_lot"]),
                                       int(cost.get("sell_lot", cost["buy_lot"])))
            if delta:
                intents.append((code, delta))
    try:
        data = get_current_data()
    except Exception:
        data = {}
    for code, delta in sorted(intents, key=lambda x:(x[1]>0,x[0])):
        style, protect = _protective_style(code, delta, references[code], data)
        log.info(json.dumps({"kind":"order_intent","session":day,"instrument":code,"shares":delta,
                             "protective_limit":round(protect,4) if protect else None,
                             "ir_hash":FROZEN["ir"]["ir_hash"]}, sort_keys=True))
        if FROZEN["backtest_orders_allowed"]:
            jq_code = FROZEN["instrument_mapping"][code]
            receipt = order(jq_code, delta) if style is None else order(jq_code, delta, style)
            log.info("order_receipt="+str(receipt))
            fee = _accrue_impact(receipt, references[code])
            DAY_EXPORT["orders"].append({"instrument":code,"requested_shares":delta,
              "protective_limit":round(protect,4) if protect else None,
              "order_id":str(getattr(receipt,"order_id","unavailable")),
              "filled":getattr(receipt,"filled",None),"price":getattr(receipt,"price",None),
              "impact_fee":round(fee,4)})

def _emit(row):
    """单行日志有硬上限（实测截断在 151,784-151,899 字符），超出部分被静默切掉，
    且切掉的恰好是
    字母序靠后的字段——target_weights 排在 signal 之后，于是「权重全空」与「策略
    没算」在日志上无法区分（2026-10-30 实际误判了整整一轮）。这里加一道总量
    保险：超过 60,000 字符就把 signal 明细降级成占位符，宁可丢明细不丢权重。
    """
    body = json.dumps(row, sort_keys=True)
    if len(body) > 60000:
        over = len(body)
        trimmed = dict(row)
        trimmed["signal"] = {"n": -1, "rank_sha": "omitted_by_size_guard"}
        trimmed["export_chars"] = over
        body = json.dumps(trimmed, sort_keys=True)
        log.warn("FUXI_EXPORT_SIZE_GUARD: session " + str(row.get("session")) + " export was "
                 + str(over) + " chars; signal detail dropped so target_weights survives")
    log.info("FUXI_ACCOUNT_EXPORT " + body)


def after_trading_end(context):
    """P-20261031-003: 同时输出毛净值与补成本后净值。

    `nav` 是聚宽账户口径（未收冲击成本，平台报告也只看这个），`nav_net` 才是与研究侧
    同口径的可比数——研究引擎每笔按 open*(1±5bp) 成交，聚宽按 open 成交，差额就是
    IMPACT_RESERVE。两个数都发，禁止只留一个让别人猜。
    """
    inverse = {v:k for k,v in FROZEN["instrument_mapping"].items()}
    row = dict(DAY_EXPORT)
    row.update({"key":str(context.current_dt.date()),"session":str(context.current_dt.date()),
                "cash":float(context.portfolio.available_cash),
                "nav":float(context.portfolio.total_value),
                "nav_net":float(context.portfolio.total_value)-IMPACT_RESERVE,
                "impact_reserve":round(IMPACT_RESERVE,2),
                "impact_today":round(IMPACT_TODAY,2),
                "traded_notional_today":round(TRADED_TODAY,2),
                "impact_bps_per_side":IMPACT_BPS,
                "holdings":{inverse[str(c)]:int(p.total_amount) for c,p in context.portfolio.positions.items()},
                "receivables":None,"receivable_evidence_status":"requires_independent_event_reconciliation",
                "ir_hash":FROZEN["ir"]["ir_hash"]})
    _emit(row)
    _ic_on_day(context)


# ===================== P-001 单因子 Rank IC/ICIR =====================
# 在运行期（after_trading_end）累积每个 signal_session 的 forward return，on_strategy_end
# 只做汇总输出。forward return 对齐研究侧 E1 label：close[t+6]/open[t+1]-1（horizon=5），
# raw 价（fq=None）。起点 open[t+1] 取 execution_session（下单日）开盘价，终点 close[t+6]
# 取 execution_session 之后第 5 个交易日收盘价。
# 倒计时在 after_trading_end 里推进（聚宽保证每个交易日调用一次），完全绕开交易日历 API：
# get_trade_days/get_all_trade_days 都属 jqdata 模块，回测环境默认未导入会 NameError
# （历史三版 no_trade_calendar → get_all_trade_days_failed → get_trade_days_failed 均栽于此）。
# 选股与单因子 IC 统一读 FROZEN["factor_ranks"]（纯因子 dense rank，编译期由 factor_scores
# 显式传入，或在其缺省时从 decisions.scores 回退生成——落地 1 后两者口径一致，均为纯因子）。
# decisions.scores 已在 frozen 里被剥掉（P-20261029 体积），不参与运行期计算。

IC_PENDING = {}
IC_LIST = []
IC_ERROR = None

def _rank_spearman(a, b):
    n = len(a)
    if n < 2:
        return None
    def _rank(x):
        order = sorted(range(n), key=lambda i: x[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and x[order[j + 1]] == x[order[i]]:
                j += 1
            avg = (i + j) / 2.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    ra, rb = _rank(a), _rank(b)
    ma = sum(ra) / n
    mb = sum(rb) / n
    da = [x - ma for x in ra]
    db = [y - mb for y in rb]
    va = sum(x * x for x in da)
    vb = sum(y * y for y in db)
    if va == 0 or vb == 0:
        return None
    import math
    return sum(x * y for x, y in zip(da, db)) / math.sqrt(va * vb)


def _ic_init(context):
    global IC_PENDING, IC_LIST, IC_ERROR
    IC_PENDING = {}
    IC_LIST = []
    IC_ERROR = None


def _ic_on_day(context):
    global IC_PENDING, IC_LIST
    today = str(context.current_dt.date())
    decisions = FROZEN["ir"]["decisions"]
    # 1) 先推进倒计时并结算到期截面（today 即 close 终点 t+6）
    due = []
    for t in list(IC_PENDING.keys()):
        st = IC_PENDING[t]
        st["countdown"] -= 1
        if st["countdown"] <= 0:
            due.append(t)
    for t in due:
        st = IC_PENDING.pop(t)
        _ic_settle(t, st["t1"], today)
    # 2) 今天是否是新下单日（execution_session），是则登记 t1 与倒计时
    for dec in decisions:
        if dec["execution_session"] == today:
            IC_PENDING[dec["signal_session"]] = {"t1": today, "countdown": 5}


def _ic_settle(t, t1, today):
    global IC_LIST
    ranks = FROZEN["factor_ranks"][t]
    scores = dict((c, v) for c, v in zip(FROZEN["instruments"], ranks) if v is not None and v >= 0)
    fwd = {}
    for code, jq_code in FROZEN["instrument_mapping"].items():
        try:
            frame = get_price(jq_code, start_date=t1, end_date=today,
                              frequency="daily", fields=["open", "close"],
                              skip_paused=False, fq=None)
            if frame is not None and len(frame) >= 2:
                o = float(frame.iloc[0]["open"])
                c = float(frame.iloc[-1]["close"])
                if o > 0 and c > 0:
                    fwd[code] = c / o - 1.0
        except Exception:
            pass
    common = sorted(set(scores) & set(fwd))
    if len(common) >= 3:
        ic = _rank_spearman([scores[c] for c in common], [fwd[c] for c in common])
        if ic is not None:
            IC_LIST.append(ic)


def _ic_report():
    result = {
        "factor_name": FROZEN["ir"]["strategy"].get("candidate_id", "unknown"),
        "rank_ic_mean": None,
        "rank_icir": None,
        "rank_ic_std": None,
        "rank_ic_median": None,
        "rank_ic_min": None,
        "rank_ic_max": None,
        "pos_ic_ratio": None,
        "n_pos_ic": 0,
        "n_neg_ic": 0,
        "n_sections": len(IC_LIST),
        "pending_remaining": len(IC_PENDING),
        "universe_size": len(FROZEN["instrument_mapping"]),
        "horizon": 5,
        "label_definition": "next_session_open_to_horizon_session_close",
    }
    if IC_ERROR:
        result["reason"] = IC_ERROR
    elif IC_LIST:
        n = len(IC_LIST)
        mean_ic = sum(IC_LIST) / float(n)
        result["rank_ic_mean"] = round(mean_ic, 6)
        pos = [x for x in IC_LIST if x > 0]
        neg = [x for x in IC_LIST if x < 0]
        result["n_pos_ic"] = len(pos)
        result["n_neg_ic"] = len(neg)
        result["pos_ic_ratio"] = round(len(pos) / float(n), 6)
        sorted_ics = sorted(IC_LIST)
        result["rank_ic_min"] = round(sorted_ics[0], 6)
        result["rank_ic_max"] = round(sorted_ics[-1], 6)
        if n % 2 == 1:
            med = sorted_ics[n // 2]
        else:
            med = (sorted_ics[n // 2 - 1] + sorted_ics[n // 2]) / 2.0
        result["rank_ic_median"] = round(med, 6)
        if n >= 2:
            var = sum((x - mean_ic) ** 2 for x in IC_LIST) / (n - 1)
            sd = var ** 0.5
            result["rank_ic_std"] = round(sd, 6)
            result["rank_icir"] = round(mean_ic / sd, 6) if sd > 0 else None
    else:
        result["reason"] = "no_settled_sections"
    log.info("FUXI_FACTOR_IC " + json.dumps(result, sort_keys=True))


def on_strategy_end(context):
    _ic_report()
'''


def _py27_compat(source):
    """Shim Python-3-only syntax/API for JoinQuant's Python 2.7 backtest engine.

    The frozen plan inlines fuxi_v1 module sources that are written in Python 3;
    JoinQuant's cloud backtest runs Python 2.7, so a handful of constructs would
    fail to parse (``def f(*, kw)`` keyword-only args, dict unpacking ``{**d}``,
    ``raise ... from``) or resolve (``collections.abc``, ``math.isfinite``,
    ``re.fullmatch``) and surface as JQ's ``编译失败: undefined``. We also
    normalise ``context.portfolio.positions`` dict keys from ``Security`` objects
    to code strings, because JQ keys positions by ``Security`` not ``str``.
    """
    # ``collections.abc`` only exists on Python 3.3+ and ``collections.Mapping`` was
    # removed in Python 3.10, so no single import works on both JQ's Python 2.7 and
    # the local Python 3.11 exec validation. Emit a runtime-version-conditional import
    # instead of a hard rewrite, so the same emitted script parses on both engines.
    source = source.replace(
        "from collections.abc import Mapping",
        "try:\n    from collections.abc import Mapping\nexcept ImportError:\n    from collections import Mapping")
    source = source.replace(
        "and math.isfinite(value)",
        "and not (math.isinf(value) or math.isnan(value))")
    source = source.replace(
        'raise ContractError("invalid ISO timestamp") from exc',
        'raise ContractError("invalid ISO timestamp")')
    # keyword-only argument marker (PEP 3102) -> plain positional-with-default
    source = source.replace(", *, ", ", ")
    source = source.replace(
        "re.fullmatch(pattern, code)",
        're.match(pattern + r"\\Z", code)')
    # JQ keys positions by Security objects, not code strings.
    source = source.replace(
        'require(set(context.portfolio.positions) <= set(inverse), "unregistered position mapping")\n'
        '    positions = {inverse[c]:p for c,p in context.portfolio.positions.items()}',
        'require(set(str(c) for c in context.portfolio.positions) <= set(inverse), "unregistered position mapping")\n'
        '    positions = {inverse[str(c)]:p for c,p in context.portfolio.positions.items()}')
    # P-20261031-003: `after_trading_end` 的导出行已改成 dict()+update() 直接构造，
    # 不再依赖这里对 `{**DAY_EXPORT, ...}` 的整段字符串替换——那种替换一旦 RUNTIME
    # 改一个字就静默失效，py2.7 上会直接编译失败，属于最不该留的隐形耦合。
    return source


def _factor_ranks(ir, factor_scores, instruments):
    """Dense-rank the pure single-factor cross-sections into compact integer arrays.

    Selection (equal-weight top_n) and IC (Spearman) depend only on the *relative
    order* of factor values, never the raw floats, so bundling integer dense ranks
    (indexed by ``instruments``) is exactly equivalent to bundling ``{code: float}``
    while shrinking the frozen plan from ~10MB to ~2MB — required to fit JoinQuant's
    10240 KB code-size limit (full-market sections are ~5169 codes).

    Ranks are monotone in value (larger value -> larger rank; tied values share a
    rank). A missing value maps to ``-1``. ``instruments`` is the sorted code list,
    so ``ranks[i]`` corresponds to ``instruments[i]``.
    """
    index = {c: i for i, c in enumerate(instruments)}
    sections = {}
    for row in ir["decisions"]:
        day = row["signal_session"]
        section = factor_scores[day]
        if not isinstance(section, dict):
            section = dict(section)  # ScoreRow -> {code: value}
        # P-20261030-001 (D1): 曾用 round(value, 6) 做并列判定，对 1e-10 量级的指数
        # 衰减因子会把整个截面压成 0.0 → 全池并列 → 目标权重按 tied 规则摊成整池
        # （12c72aa2 实测 62-64 只，IC 截面从 239 掉到 12 且符号翻转）。并列判定必须
        # 用未取整的原值：frozen 里存的是整数 rank，不存在浮点序列化回环风险。
        non_null = [(c, float(section.get(c))) for c in instruments
                    if section.get(c) is not None]
        non_null.sort(key=lambda x: (x[1], x[0]))  # value asc, code asc (tiebreak irrelevant)
        ranks = [-1] * len(instruments)
        r = 0
        prev = None
        for c, v in non_null:
            if prev is not None and v != prev:
                r += 1
            prev = v
            ranks[index[c]] = r
        sections[day] = ranks
    return sections


def compile_jq_strategy(ir, market, store=None, acceptance_receipt=None, research_ir=None, factor_scores=None):
    require(ir["execution_hash"] == digest(market["execution"]), "JQ execution contract mismatch")
    require(ir["strategy"]["industry_cap"] == 1., "JQ industry constraint adapter not admitted")
    allowed = False
    mapping = {}
    for code in {s for row in ir["decisions"] for s in row["scores"]}:
        require(len(code.split(".")[0]) == 6 and code.split(".")[0].isdigit(),"invalid A-share instrument")
        if code.endswith((".XSHE",".XSHG")):
            mapping[code] = code
        elif code.endswith(".SZ"):
            mapping[code] = code[:-3]+".XSHE"
        elif code.endswith(".SH"):
            mapping[code] = code[:-3]+".XSHG"
        else:
            raise ValueError("unsupported JQ venue mapping")
    require(len(set(mapping.values())) == len(mapping),"ambiguous instrument aliases")
    bound_ir = research_ir if research_ir is not None else ir
    if acceptance_receipt is not None:
        require(store is not None, "authority store required")
        receipt = store.consume_receipt(acceptance_receipt, "research_acceptance")
        require(receipt["ir_hash"] == bound_ir["ir_hash"] and receipt["jq_candidate_allowed"], "JQ acceptance/IR mismatch")
        allowed = True
    # P-20261029: identity_aliases only maps BSE code migrations (430xxx.BJ->920xxx.BJ);
    # after venue stripping the JQ runtime never consults it, so drop it to stay under
    # JoinQuant's upload limit. The research IR binding is preserved via research_ir_hash.
    # instrument_rules carries one entry per instrument including BSE (.BJ); after venue
    # stripping the JQ runtime never looks up a BJ code, so drop those entries too (dead
    # weight, and keeps the frozen plan BJ-free).
    execution = dict(market["execution"])
    execution.pop("identity_aliases", None)
    # P-20261029-体积: instrument_rules 每只股票重复存板块模板(5262×~450B≈2.4MB)，
    # 板块级数量合约由内联的 rule_for(board(code)) 运行时现算完全等价；显式 dict 不进
    # frozen，只留轻量标志 rule_source="board" 供 RUNTIME 区分(主板 legacy 场景无此标志)。
    has_rules = execution.get("instrument_rules") is not None
    if has_rules:
        execution["rule_source"] = "board"
    execution.pop("instrument_rules", None)
    # P-20261029-体积: decisions.scores(50/50 baseline 混合)与纯因子截面重复；RUNTIME
    # 选股/IC 已改用 factor_ranks，decisions 仅保留信号/执行会话两个日期。
    ir_min = dict(ir)
    ir_min["decisions"] = [{"signal_session": r["signal_session"],
                            "execution_session": r["execution_session"]} for r in ir["decisions"]]
    # RUNTIME 用 FROZEN["ir"]["ir_hash"] 做 order_intent/DAY_EXPORT 对账绑定，指向研究侧原始 hash。
    ir_min["ir_hash"] = bound_ir["ir_hash"]
    instruments = sorted(mapping.keys())
    frozen = {"ir": ir_min, "execution": execution, "backtest_orders_allowed": allowed,
              "instrument_mapping":mapping,
              "instruments": instruments,
              "acceptance_receipt": acceptance_receipt, "purpose": "research_backtest" if allowed else "strategy_diagnostic",
              "research_ir_hash": bound_ir["ir_hash"],
              "observed_on_jq": False, "live_execution_allowed": False}
    factor_ranks_origin = "explicit"
    if factor_scores is None:
        # P-20261030: operations.py 的 compile-jq 动作（operator 手动入口）不传 factor_scores，
        # 曾生成缺 factor_ranks 的 frozen——RUNTIME 选股(_signal_scores)与单因子 IC(_ic_settle)
        # 硬依赖 FROZEN["factor_ranks"]，JQ 上一跑 rebalance 即 KeyError。落地 1 后
        # decisions[].scores 已是纯因子截面（compile_strategy 直接内嵌传入的纯因子 scores），
        # 口径与 factor_scores 完全一致，故从 decisions.scores 回退生成 dense rank 安全。
        factor_scores = {row["signal_session"]: row["scores"] for row in ir["decisions"]}
        factor_ranks_origin = "fallback_from_decisions"
    # P-001 单因子 IC 归因 + P-20261029 体积：frozen 里的 decisions 已被剥成仅信号/执行会话，
    # 选股与 IC 的唯一信号来源就是 factor_ranks（纯因子 dense rank），故必须存在。
    frozen["factor_ranks"] = _factor_ranks(ir, factor_scores, instruments)
    frozen["factor_ranks_origin"] = factor_ranks_origin
    root, sources = Path(__file__).parent, []
    for name in ("contracts.py", "portfolio.py"):
        source = (root/name).read_text(encoding="utf-8")
        source = "\n".join(line for line in source.splitlines() if not line.startswith("from ."))
        # mix_scores is a research helper whose local import is never used by the adapter.
        source = source.split("\ndef mix_scores(")[0]
        sources.append(source)
    if market['execution'].get('instrument_rules') is not None:
        # P-20261029-体积: 全市场含创业板/科创板/主板，手数合约因板块而异，需 rule_for
        # 运行时现算；内联 a_share.py(含 rule_for/board/desired_shares/buy/sell 数量合约)。
        require(market['execution'].get('order_type')=='market','explicit instrument rules require the supported market-order JQ adapter')
        import inspect
        from .pit_universe import canonical_code
        from .a_share import instrument_rule
        for code in mapping:instrument_rule(market['execution'],code)  # 本地一致性校验(原始 execution 仍含 rules)
        source=(root/'a_share.py').read_text(encoding='utf-8')
        source='\n'.join(line for line in source.splitlines() if not line.startswith('from .'))
        sources += [inspect.getsource(canonical_code),source,'board_sell_quantity=sell_quantity']
    source = "\n\n".join(sources)+"\nFROZEN=json.loads("+repr(canonical(frozen).decode())+")\nFROZEN_HASH="+repr(digest(frozen))+"\n"+RUNTIME
    source = _py27_compat(source)
    compile(source, "jq_strategy.py", "exec")
    return source.encode(), {"purpose": frozen["purpose"], "ir_hash": ir["ir_hash"],
                             "script_sha256": hashlib.sha256(source.encode()).hexdigest(),
                             "backtest_orders_allowed": allowed, "observed_on_jq": False,
                             "factor_ranks_origin": factor_ranks_origin,
                             "parity_status": "requires_external_signal_order_account_reconciliation",
                             "model_serving": "frozen_historical_walk_forward_plan_not_live_retraining"}
