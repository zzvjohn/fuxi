"""Registered holdings count: ``top_n`` as a registered parameter, not a free knob.

2026-10-31 (P-20261031-005)。``top_n`` 目前一个常数担三职——``n_prod``（生产持仓）/
``n_eval``（评估口径）/ ``n_eff``（并列平台下实际持仓），而 ``validate_strategy`` 只要求它
是正 int（portfolio.py:19-20），没有任何一侧给过推导。实测（
reports/jq_recheck_20261030/E3_HOLDINGS_NUMBER_SCIENCE_20261031.md）显示：在 82 个不重叠
5 日期的样本上，"回测出来的最优 n"与噪声不可区分（bootstrap 下 n=3 与 n=80 各有 15%
概率成为绝对 Sharpe 最优），所以 n **不能**由收益定。

本模块只用两条不读候选回测收益的约束给池级登记值划区间：

    B1 capacity   n >= AUM / (participation_cap * ADV_median)      mandate + 市场容量
    B3 detection  z * sd_basket(n) / sqrt(periods) <= target/2      市场分散度 + 相关性

``sd_basket(n) = sigma_active * sqrt((1 + (n-1) * rho_active) / n)`` —— 等权、平均两两相关
``rho_active`` 的单因子近似。n 增大时它收敛到 ``sigma_active * sqrt(rho_active)``，所以
``rho_active`` 单独就给可检出尺度设了一个**地板**：若地板已高于目标，任何 n 都测不出来，
此时 ``detection.n`` 为 None 并带 ``detection_target_unreachable`` 告警，登记值退回 B1。

B2（并列分辨率，R/A/B 三判据）**不参与池级登记**：它取决于候选自己的分数面板，把候选级
的不识别算进池级，等于让一个坏因子绑架全池口径。B2 留在 E3 逐候选手上（``resolution``）。

口径纪律：本模块不读任何 account/nav/收益序列，只吃已经算好的标量输入；``pool_registration``
的输出 hash 绑定全部输入，改任一输入即换登记值。
"""

import json
import math
import os
from pathlib import Path
from statistics import median

from .contracts import digest, require

SCHEMA = "fuxi.holdings.1"
DETECTION_Z = 1.96          # 双侧 95%
BAND_MULTIPLES = (1, 2, 10)  # n 敏感性带：声明值 / 2x / 10x

# 并列平台三判据（2026-10-31 有界化）。
#   R 分辨率   distinct(median) >= n                     整数计数，无比值 → 有下界
#   A 相对平台 median >= 2n or max >= 5n                  倍数，但受 B 约束才不至于无上界
#   B 绝对广度 median >= POOL_FRAC * eligible_pool       比例，值域 [0,1] → 有上界
# 只有 A 一条时，top_n 越接近池规模，退化账户比值越趋近 1，判据失效（69846fa5de5e 的
# 870x 正是顶到 pool/top_n 天花板的数字，不携带因子信息）。B 是那条有自然量纲的上界。
TIE_MEDIAN_MULT = 2.0
TIE_MAX_MULT = 5.0
POOL_FRAC = 0.5


def band(n):
    """n 敏感性带的三个口径，升序去重。"""
    require(type(n) is int and n > 0, "holdings band needs a positive integer n")
    return tuple(sorted({n * m for m in BAND_MULTIPLES}))


def capacity_floor(*, aum, participation_cap, adv_median):
    """B1：等权 n 只时单票建仓额 AUM/n 不超过 ``participation_cap`` 份 ADV 的最小 n。

    这是**一天建完**的下界；分多日建仓可放宽，但 E3/E4 的账户口径是单期调仓，按单日算。
    """
    require(isinstance(aum, (int, float)) and aum > 0, "capacity floor needs a positive AUM")
    require(isinstance(participation_cap, (int, float)) and 0 < participation_cap <= 1,
            "participation cap must be in (0, 1]")
    require(isinstance(adv_median, (int, float)) and adv_median > 0,
            "capacity floor needs a positive median ADV")
    raw = aum / (participation_cap * adv_median)
    n = max(1, int(math.ceil(raw)))
    return {"n": n, "raw": raw, "aum": aum, "participation_cap": participation_cap,
            "adv_median": adv_median, "participation_at_n": aum / (n * adv_median)}


def detection_floor(*, sigma_active, rho_active, periods, target_effect, z=DETECTION_Z):
    """B3：使一期等权组合超额均值的 z 置信半宽 ≤ ``target_effect``/2 的最小 n。

    ``halfwidth(n) = z * sigma_active * sqrt((1+(n-1)rho)/n) / sqrt(periods)``，
    周期数取**不重叠**调仓期数（本项目的 label horizon 与之对齐）。

    当 ``rho_active > 0`` 时 halfwidth 有正的下确界 ``z*sigma*sqrt(rho)/sqrt(periods)``：
    目标低于这个地板就**任何 n 都达不到**。这不是实现缺陷，是 A 股同涨同跌 + 样本长度的
    硬约束——它解释了为什么 E3 在 n=50 上对 68cedf84 给出 t=-0.59（测不出而不是无效应）。
    """
    require(isinstance(sigma_active, (int, float)) and sigma_active > 0,
            "detection floor needs a positive active dispersion")
    require(isinstance(rho_active, (int, float)) and -1 < rho_active < 1,
            "average pairwise correlation must be in (-1, 1)")
    require(type(periods) is int and periods >= 2, "detection floor needs at least two periods")
    require(isinstance(target_effect, (int, float)) and target_effect > 0,
            "detection floor needs a positive target effect")
    require(z > 0, "invalid z multiplier")
    # halfwidth(n) <= target/2  <=>  sigma^2 (1+(n-1)rho)/n <= c^2,  c = target*sqrt(T)/(2z)
    c = target_effect * math.sqrt(periods) / (2.0 * z)
    spread = sigma_active ** 2
    numerator = spread * (1.0 - rho_active)
    denominator = c ** 2 - spread * rho_active
    floor_sd = sigma_active * math.sqrt(max(rho_active, 0.0))
    floor_halfwidth = z * floor_sd / math.sqrt(periods)
    if denominator <= 0:
        # 地板半宽已经高于目标：加大 n 只让 halfwidth 逼近 floor_halfwidth，永远达不了标。
        return {"n": None, "raw": None, "reachable": False,
                "sigma_active": sigma_active, "rho_active": rho_active, "periods": periods,
                "target_effect": target_effect, "z": z,
                "floor_halfwidth": floor_halfwidth, "halfwidth_target": target_effect / 2.0,
                "implied_halfwidth": None}
    raw = max(1.0, numerator / denominator)
    n = int(math.ceil(raw))
    implied = z * sigma_active * math.sqrt((1 + (n - 1) * rho_active) / n) / math.sqrt(periods)
    return {"n": n, "raw": raw, "reachable": True,
            "sigma_active": sigma_active, "rho_active": rho_active, "periods": periods,
            "target_effect": target_effect, "z": z,
            "floor_halfwidth": floor_halfwidth, "halfwidth_target": target_effect / 2.0,
            "implied_halfwidth": implied}


def pool_registration(*, aum, participation_cap, adv_median, sigma_active, rho_active,
                      periods, target_effect, n_cap=None, evidence=None):
    """把 B1/B3 合成一条池级登记值（全候选共用、冻结、带 hash）。

    ``n_cap`` 是 mandate 侧的上界（跟踪误差/主动份额/换手预算折算的只数）。被 cap 截断时
    记 ``truncated_by_cap``——这时登记值不再是约束的解，E3 必须知道自己在用一个妥协值。
    """
    capacity = capacity_floor(aum=aum, participation_cap=participation_cap, adv_median=adv_median)
    detection = detection_floor(sigma_active=sigma_active, rho_active=rho_active,
                                periods=periods, target_effect=target_effect)
    lower = max(capacity["n"], detection["n"] or 1)
    warnings = []
    if not detection["reachable"]:
        warnings.append("detection_target_unreachable")
    if n_cap is not None:
        require(type(n_cap) is int and n_cap > 0, "n_cap must be a positive integer")
    truncated = n_cap is not None and lower > n_cap
    if truncated:
        warnings.append("truncated_by_cap")
    registered = lower if not truncated else n_cap
    record = {"schema_version": SCHEMA, "registered_top_n": registered,
              "components": {"capacity": capacity, "detection": detection,
                             "lower_bound": lower},
              "n_cap": n_cap, "truncated": truncated,
              "target_effect": target_effect, "periods": periods,
              "warnings": warnings,
              "rule": "registered_top_n = clamp(max(B1_capacity, B3_detection), 1, n_cap)",
              "evidence": evidence or {}}
    record["registration_hash"] = digest(record)
    return record


def verify(spec_top_n, registration):
    """声明值与登记值是否一致。无登记时 ``match`` 为 None（不是通过，也不是失败）。"""
    if registration is None:
        return {"registered": False, "match": None, "reason_code": "no_registration"}
    require(registration.get("schema_version") == SCHEMA, "holdings registration schema mismatch")
    registered = registration["registered_top_n"]
    match = int(spec_top_n) == int(registered)
    return {"registered": True, "match": match, "declared_top_n": int(spec_top_n),
            "registered_top_n": int(registered),
            "registration_hash": registration["registration_hash"],
            "components": {k: registration["components"][k].get("n")
                           for k in ("capacity", "detection")},
            "lower_bound": registration["components"]["lower_bound"],
            "warnings": list(registration.get("warnings", [])),
            "reason_code": "top_n_matches_registration" if match else "top_n_differs_from_registration"}


def resolution(holdings, distinct, pool, n):
    """B2：给定声明 n，前 n 名是否被分数识别。三条判据各自有界，任一成立即平台。

    ``holdings``/``distinct``/``pool`` 是逐决策日的三个整数序列：
    切点持仓只数（含并列）、当日不同分数值的个数、当日可选池规模。
    """
    require(type(n) is int and n > 0, "resolution needs a positive declared n")
    need = [len(x) for x in (holdings, distinct, pool)]
    require(min(need) > 0 and len(set(need)) == 1, "resolution series must be non-empty and aligned")
    med_h, max_h = median(holdings), max(holdings)
    med_d = median(distinct)
    med_pool = median(pool)
    readable = med_d >= n
    relative = (med_h >= TIE_MEDIAN_MULT * n) or (max_h >= TIE_MAX_MULT * n)
    absolute = med_pool > 0 and med_h >= POOL_FRAC * med_pool
    plateau = (not readable) or relative or absolute
    return {"declared_top_n": n, "sessions": len(holdings),
            "median_holdings": med_h, "max_holdings": max_h, "min_holdings": min(holdings),
            "median_distinct_scores": med_d, "median_pool": med_pool,
            "R_readable": readable, "A_relative": relative, "B_absolute": absolute,
            "plateau": plateau,
            "expansion_ratio": (med_h / n) if n else None,
            "reason_code": ("selection_plateau_unidentifiable" if plateau
                            else "selection_identified_at_declared_n")}


def measure_series(scores_by_session, n):
    """从 ``{session: {instrument: score}}`` 直接量出 ``resolution`` 的三个序列。

    对 columnar ``ScoreRow`` 走 numpy 快路径（逐 session 5000 次 Mapping 取值换成一次切片），
    语义与 Mapping 路径一致：非有限值视为缺失、不参与并列计数。
    """
    require(type(n) is int and n > 0, "resolution needs a positive declared n")
    holdings, distinct, pool = [], [], []
    for day in sorted(scores_by_session):
        row = scores_by_session[day] or {}
        grid, index = getattr(row, "grid", None), getattr(row, "index", None)
        if grid is not None and index is not None:
            import numpy as np
            members = np.flatnonzero(grid.membership[index])
            raw = np.asarray(grid.matrix[index])[members]
            values = raw[np.isfinite(raw)].tolist()
            total = int(members.size)
        else:
            values = [v for v in row.values() if v is not None]
            total = len(row)
        pool.append(total)
        distinct.append(len(set(values)))
        if not values:
            holdings.append(0)
            continue
        if len(values) < n:
            holdings.append(len(values))
            continue
        cutoff = sorted(values, reverse=True)[n - 1]
        holdings.append(sum(1 for v in values if v >= cutoff))
    require(bool(holdings), "no sessions to measure")
    return resolution(holdings, distinct, pool, n)


def note(spec_top_n, registration):
    """E3 诊断段：登记核对 + 三项组件读数（只记录，不改判定）。"""
    check = verify(spec_top_n, registration)
    if not check["registered"]:
        return None
    detection = registration["components"]["detection"]
    check["detection"] = {"reachable": detection["reachable"],
                          "floor_halfwidth": detection["floor_halfwidth"],
                          "halfwidth_target": detection["halfwidth_target"],
                          "target_effect": detection["target_effect"],
                          "periods": detection["periods"]}
    check["capacity"] = {"participation_at_n": registration["components"]["capacity"]["participation_at_n"]}
    return check


MODES = ("off", "note", "enforce")


def protocol_problems(registration_check, identifiability, band, band_mode):
    """enforce 档下要拒的三类事实，按严重度排序（登记不符最根本）。

    ``band`` 只在 ``band_mode == "enforce"`` 时才升级为问题：带本身默认只记录（off/note），
    不能因为"没人开带"就把所有候选判成不可识别。
    """
    problems = []
    if registration_check is not None and registration_check.get("match") is False:
        problems.append("top_n_differs_from_registration")
    if identifiability is not None and identifiability.get("plateau"):
        problems.append("top_n_selection_unidentifiable")
    if band_mode == "enforce" and band is not None and band.get("stable") is False:
        problems.append("top_n_band_unstable")
    return problems


def protocol_mode():
    """``FUXI_TOP_N_PROTOCOL``：off=不算 / note=只记录（默认）/ enforce=不一致即拒。

    默认 note 而不是 off：这个开关的消费者是 E3 diagnostics，计算零成本、不改任何判定，
    却是「实现了但没有接线」与「已记录但未启用」之间的分界。翻 enforce 需先看翻转清单。
    """
    mode = os.environ.get("FUXI_TOP_N_PROTOCOL", "note")
    require(mode in MODES, "unknown FUXI_TOP_N_PROTOCOL mode: " + str(mode))
    return mode


def band_mode():
    """``FUXI_TOP_N_BAND``：n 敏感性带。默认 off——每多一个 n 就是两次账户回放。"""
    mode = os.environ.get("FUXI_TOP_N_BAND", "off")
    require(mode in MODES, "unknown FUXI_TOP_N_BAND mode: " + str(mode))
    return mode


def load(path):
    """读一份冻结的登记记录（磁盘上的是唯一事实源，不做任何重算）。"""
    require(path is not None and Path(path).is_file(), "holdings registration file missing: " + str(path))
    with Path(path).open(encoding="utf-8") as stream:
        record = json.load(stream)
    require(isinstance(record, dict) and record.get("schema_version") == SCHEMA,
            "holdings registration schema mismatch")
    body = {k: v for k, v in record.items() if k != "registration_hash"}
    require(digest(body) == record["registration_hash"], "holdings registration hash mismatch")
    return record


def env_registration():
    """``FUXI_TOP_N_REGISTRATION_FILE`` 指向的登记记录；未设置时为 None。"""
    path = os.environ.get("FUXI_TOP_N_REGISTRATION_FILE")
    return load(path) if path else None
