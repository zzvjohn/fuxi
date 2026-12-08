"""E3 layered baseline (2026-10-30): matched-control + random-null + absolute-excess floor.

Replaces the single frozen straw-man ``rank(return(close,20))`` baseline with a
three-tier economic reference, so that a factor's economic increment is judged
against factors that already exist in its own archetype rather than against a
collapsed momentum baseline.

    Tier 1 · same-archetype matched control
        The candidate's archetype is mapped from ``hypothesis.mechanism``. The
        already-admitted pool members in that archetype are combined into an
        equal-weight rank-composite control; the candidate's pure-factor account
        is compared against the control account for a strictly positive paired
        increment (the "economic spanning" test).

    Tier 2 · random-null distribution (fallback when the archetype has no
        admitted member yet). A deterministic population of catalog-legal random
        factors (calibration.random_population) is evaluated and each run through
        the same account engine; the candidate's pure-factor total return is
        positioned in that distribution. This is the unbiased placebo reference.

    Tier 3 · absolute-excess floor (kept from 2026-10-19). A non-positive
        absolute return must additionally beat both CSI300 and CSI500.

Scope discipline: this module only *reads* scores/pool and *builds* references;
it never grants acceptance, never modifies thresholds, and the random-null cache
is keyed by the frozen snapshot/market identity so the distribution is immutable
per campaign vintage.
"""

import os

from .contracts import digest, require

NULL_SEED = 20261030          # fixed protocol seed: null distribution is a frozen reference
DEFAULT_NULL_COUNT = 20       # population size for the random-null reference
NULL_PERCENTILE_FLOOR = 0.50  # candidate economic return must be >= the null median


def candidate_archetype(candidate):
    """candidate -> archetype id (same mapping as campaign diversity accounting)."""
    from .archetypes import mechanism_archetype
    return mechanism_archetype((candidate.get("hypothesis") or {}).get("mechanism"))


def raw_level_exposure(ast):
    """True when the factor's signal is a raw field *level* (a size/price exposure).

    A bare field leaf -- ``{"field": "high"}`` or ``{"field": "total_shares"}`` --
    orders the cross-section by that field's *level*, not by a change / ratio /
    interaction. Wrapping it in rank/zscore/neg/abs does not change the fact that
    the economic signal is still a raw level. Returns True exactly for those
    degenerate trees, False for anything with a real operator at the top (mul/div/
    add/sub or a time operator).
    """
    tree = ast
    while isinstance(tree, dict):
        if "field" in tree and "op" not in tree:
            return True
        if tree.get("op") in ("neg", "abs", "rank", "zscore") and tree.get("args"):
            tree = tree["args"][0]
            continue
        return False
    return False


def matched_pool(pool_scores, archetype):
    """Already-admitted pool members in the candidate's archetype."""
    return [m for m in pool_scores if m.get("archetype") == archetype]


def matched_control_scores(pool_scores, archetype):
    """Equal-weight rank composite of the same-archetype admitted members.

    Returns None when the archetype has no admitted member (the caller falls back
    to the random-null distribution). The composite is built with mix_scores so
    columnar (ScoreGrid) and legacy (dict) score shapes are both handled, and each
    member ends up with equal 1/K weight.
    """
    members = matched_pool(pool_scores, archetype)
    if not members:
        return None
    from .portfolio import mix_scores
    result = members[0]["scores"]
    for i, member in enumerate(members[1:], start=1):
        result = mix_scores(result, member["scores"], 1.0 / (i + 1))
    return result


_NULL_CACHE = {}


def _null_count():
    n = int(os.environ.get("FUXI_E3_NULL_COUNT", DEFAULT_NULL_COUNT))
    require(n >= 10, "random-null population must be at least 10")
    return n


def null_key(snapshot, market, request, *, top_n, rebalance_sessions, engine=None):
    """Identity of one null distribution: dataset × execution × axes × **engine**.

    P-20261031-004：原口径只把 snapshot/market/axes 放进 key，漏了引擎本身。成交价模型
    一变（如 v2.5 去掉 tick 单向量化），同一个 key 下的零分布就是另一台引擎算出来的，
    缓存命中即静默串味——而 E3 的 null floor 恰恰是拿候选与这组零账户比绝对收益。
    引擎版本必须进 key，否则「每个 vintage 一份不可变参照」这句话在引擎变化时是假的。
    """
    from . import __version__ as engine_version
    return digest([snapshot.hash, digest(market.get("execution", {})), NULL_SEED, _null_count(),
                   top_n, rebalance_sessions, request.get("research_start"),
                   request.get("research_end"), engine or engine_version])


def null_distribution_returns(snapshot, market, request, *, top_n, rebalance_sessions):
    """Deterministic random-null account total returns (immutable per vintage).

    The distribution is cached in-process keyed by the frozen snapshot/market
    identity + the account axes **+ the engine version**, so every candidate in the
    same campaign vintage shares one null reference and it is computed at most once
    per worker process. Raw-level-exposure random factors are excluded: their
    account return is a size/price tilt, not a legitimate alpha placebo.
    """
    execution_hash = digest(market.get("execution", {}))
    key = null_key(snapshot, market, request, top_n=top_n, rebalance_sessions=rebalance_sessions)
    cached = _NULL_CACHE.get(key)
    if cached is not None:
        return cached
    from .calibration import random_population
    from .dsl import evaluate_ast
    from .portfolio import compile_strategy, strategy_spec
    from .simulation import run_account
    fields = snapshot.payload["fields"]
    candidates, _report = random_population(fields, _null_count(), NULL_SEED)
    start, end = request["research_start"], request["research_end"]
    returns = []
    for spec in candidates:
        if raw_level_exposure(spec["canonical_ast"]):
            continue
        scores = evaluate_ast(spec["canonical_ast"], snapshot)
        ir = compile_strategy(
            strategy_spec("null_" + spec["candidate_id"], top_n=top_n,
                          max_weight=min(1., 1. / top_n), rebalance_sessions=rebalance_sessions),
            scores, snapshot, execution_hash)
        account = run_account(ir, market, start=start, end=end)
        perf = account.get("daily")
        if perf and account.get("eval_status") == "valid":
            returns.append(float(perf[-1]["nav"]) / float(perf[0]["nav"]) - 1.0)
    # Filtering raw-level factors can drop the population below the requested size
    # in degenerate fieldsets; a smaller but non-empty reference is still usable.
    _NULL_CACHE[key] = returns
    return returns


def tie_expansion(scores, top_n):
    """第 ``top_n`` 名分数上并列组的大小 —— 选择可识别性的直接度量。

    2026-10-31 实证：`neg(rank(div(std(close,2),mean(close,2))))` 的极端值是一整块
    「两日价格不动」的并列平台（std=0 → CV=0 → rank 同值），`equal_rank_ties_prorata`
    把声明 top_n=6 的组合扩成 min/med/max = 6/128/293 只。同一因子换 8 个确定性
    tie-break 种子，全窗口总收益在 -16.2% ~ +96.3% 之间摆动，E3 分位 0.19~1.00 ——
    即「买哪 6 只」完全没被识别，经济读数不能作为接受依据。

    返回值 = 分数 ≥ 第 top_n 名的只数（严格大于者 + 并列者）。它是诊断量：
    目前只记录、不改 E3 判定；把「平台过大 → 不可识别」写成门是另一个提案。
    """
    vals = sorted((v for v in scores.values() if v is not None), reverse=True)
    if not vals:
        return 0
    if len(vals) < top_n:
        return len(vals)
    cutoff = vals[top_n - 1]
    return sum(1 for v in scores.values() if v is not None and v >= cutoff)


def null_percentile(candidate_total_return, null_returns):
    """Descriptive position of the candidate's economic return in the null distribution."""
    if not null_returns:
        return None
    from .calibration import percentile_of
    return percentile_of(candidate_total_return, null_returns)


def null_floor_pass(candidate_total_return, null_returns):
    """Tier 2 decision: candidate economic return must clear the null median.

    Returns (passed, reason). A missing/empty distribution returns
    (False, "null_distribution_unavailable") -- fail-closed rather than silently
    admitting an unevaluated candidate.
    """
    if not null_returns:
        return False, "null_distribution_unavailable"
    pct = null_percentile(candidate_total_return, null_returns)
    if pct is None:
        return False, "null_distribution_unpositionable"
    if pct >= NULL_PERCENTILE_FLOOR:
        return True, "null_distribution_at_or_above_median"
    return False, "null_distribution_below_median"
