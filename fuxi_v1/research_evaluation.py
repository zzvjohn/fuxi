"""Native E0-E4 evidence. Research diagnostics and identified account evidence stay separate."""

from statistics import mean
import os

from .contracts import evaluation, digest, require
from .evaluation import DEFAULT_POLICY, factor_statistics, correlation
from .statistics import block_inference, performance
from .portfolio import compile_strategy, strategy_spec, mix_scores
from .simulation import run_account
from .dsl import evaluate_ast
from .search import node


def single_field_channels(ast):
    """Unwrap combinations/ranks to maximal computable subtrees of exactly one source field."""
    def fields(tree):
        return {tree["field"]} if "field" in tree else set().union(*(fields(c) for c in tree.get("args",[])))
    found = {}
    def visit(tree):
        names = fields(tree)
        if len(names) == 1:
            found[digest(tree)] = {"ast":tree,"fields":sorted(names)}
        else:
            for child in tree.get("args",[]):
                visit(child)
    visit(ast)
    return list(found.values())


def paired_scores(left, right, start, end):
    from .columnar import ScoreGrid, paired_scores_columnar
    if isinstance(left, ScoreGrid):
        return paired_scores_columnar(left, right, start, end)
    require(set(left) == set(right), "paired feature windows differ")
    sections = []
    for day in sorted(left):
        if not start <= day <= end:
            continue
        require(set(left[day]) == set(right[day]), "paired feature universes differ")
        pairs = [(left[day][s], right[day][s]) for s in left[day] if left[day][s] is not None and right[day][s] is not None]
        corr = correlation(*zip(*pairs)) if len(pairs) >= 3 else None
        sections.append({"session": day, "n_pairs": len(pairs), "pearson": corr,
                         "missing_pattern_equal": {s for s, v in left[day].items() if v is None} ==
                                                  {s for s, v in right[day].items() if v is None}})
    require(sum(x["n_pairs"] for x in sections) > 0, "zero feature pairs")
    valid = [abs(x["pearson"]) for x in sections if x["pearson"] is not None]
    return {"sections": sections, "mean_abs_correlation": mean(valid) if valid else None,
            "n_pairs": sum(x["n_pairs"] for x in sections)}


def paired_accounts(candidate, baseline, request, *, enforce_absolute_excess=False, benchmark_root=None):
    require([r["session"] for r in candidate["daily"]] == [r["session"] for r in baseline["daily"]],
            "account/benchmark date window mismatch")
    require(candidate["market_hash"] == baseline["market_hash"] and candidate["assumptions"] == baseline["assumptions"],
            "account/benchmark data or costs mismatch")
    a, b = performance(candidate["daily"]), performance(baseline["daily"])
    if a is None or b is None or candidate["eval_status"] != "valid" or baseline["eval_status"] != "valid":
        return evaluation("E3", "data_insufficient", "account_path_not_identifiable", scope="account",
                          diagnostics={"candidate_gaps": candidate["gaps"], "baseline_gaps": baseline["gaps"],
                                       "candidate_performance": a, "baseline_performance": b})
    require(len(a["returns"]) == len(b["returns"]) > 0, "zero/mismatched paired account returns")
    delta = [x-y for x, y in zip(a["returns"], b["returns"])]
    from .research_protocol import inference
    interval = inference(delta, request, 731)
    readings = {"candidate": a, "baseline": b, "paired_net_delta": delta, "inference": interval,
                "paired_mean_increment": mean(delta),
                # 2026-10-19: paired increment and absolute excess are reported separately.
                "paired_increment": {"mean": mean(delta), "lower": interval.get("lower"),
                                     "status": interval.get("status"),
                                     "threshold": request.get("minimum_net_increment_daily")}}
    if not candidate["formal_evidence"] or not baseline["formal_evidence"]:
        return evaluation("E3", "data_insufficient", "market_evidence_not_certified", scope="account",
                          diagnostics=readings, n_pairs=len(delta))
    passed = interval["status"] == "valid" and interval["lower"] > request["minimum_net_increment_daily"]
    reason = "paired_account_increment"
    if enforce_absolute_excess:
        from .benchmarks import absolute_excess, excess_gate
        excess = absolute_excess(candidate["daily"], root=benchmark_root)
        readings["absolute_excess"] = excess
        gate_ok, gate_reason = excess_gate(excess, a["total_return"])
        readings["absolute_excess_gate"] = {"passed": gate_ok, "reason": gate_reason}
        if not gate_ok:
            # Paired increment alone is not enough when the candidate loses money
            # in absolute terms: it must also beat both CSI300 and CSI500.
            passed = False
            reason = gate_reason
    result = evaluation("E3", "valid", reason, decision="pass" if passed else "reject",
                        reject_class=None if passed else "economic", scope="account", metrics=readings, n_pairs=len(delta))
    # Consumers additionally verify source schema, scope, paired counts and data provenance.
    result["economic_reward_eligible"] = True
    return result


def _e3_annotate(e3, **fields):
    """把 E3 注解写进 metrics；metrics=None 时改写 diagnostics 并标记 guard。

    2026-11-15：paired_accounts 在 data_insufficient（account_path_not_identifiable /
    market_evidence_not_certified）分支不返回 metrics（None）。调用方原先无条件
    写 e3["metrics"][...]，会抛 TypeError 让整条候选落进 engineering_errors。这里统一
    兜底：不补数、不改判定，只把注解放到 diagnostics 并显式标记 `metrics_none_guard`。
    """
    target = e3.get("metrics")
    if not isinstance(target, dict):
        target = dict(e3.get("diagnostics") or {})
        target.setdefault("metrics_none_guard", "2026-11-15: paired_accounts returned metrics=None")
        e3["diagnostics"] = target
    target.update(fields)
    return target


def signal_rank_correlation(left, right, snapshot, start, end):
    """Mean |daily cross-sectional rank correlation| between two score grids.

    A redundancy descriptor, not a decision: measures how much two signals order
    the cross-section alike. Returns None when no day has >=3 matched pairs.
    """
    from .columnar import ScoreGrid
    if isinstance(left, ScoreGrid):
        import numpy as np
        from .columnar import _same_grids, rank_vector, correlation_array
        _same_grids(left, right)
        vals = []
        for day in left:
            if not start <= day <= end:
                continue
            i = left.day_indices[day]
            a, b = left.matrix[i], right.matrix[i]
            valid = left.membership[i] & np.isfinite(a) & np.isfinite(b)
            n = int(valid.sum())
            if n < 3:
                continue
            c = correlation_array(rank_vector(a[valid]), rank_vector(b[valid]))
            if c is not None:
                vals.append(abs(c))
        return mean(vals) if vals else None
    from .dsl import ranks
    vals = []
    for day in sorted(left):
        if not start <= day <= end or day not in right:
            continue
        common = {s: (left[day][s], right[day][s]) for s in left[day]
                  if left[day][s] is not None and right[day].get(s) is not None}
        if len(common) < 3:
            continue
        ra = ranks({s: v[0] for s, v in common.items()})
        rb = ranks({s: v[1] for s, v in common.items()})
        c = correlation(list(ra.values()), list(rb.values()))
        if c is not None:
            vals.append(abs(c))
    return mean(vals) if vals else None


def residual_rank_ic(scores, other_scores, snapshot, labels, clock, start, end):
    """Daily rank IC of the candidate after orthogonalizing against one pool factor.

    The candidate's cross-sectional rank is regressed on the pool factor's rank;
    the residual is then correlated with the forward label. A strictly positive
    residual IC means the candidate still carries alpha the pool factor does not.
    Returns a list of daily residual rank ICs (possibly empty).
    """
    from .contracts import timestamp
    if isinstance(clock, str):
        clock = timestamp(clock)
    from .columnar import ScoreGrid
    if isinstance(scores, ScoreGrid):
        import numpy as np
        from .columnar import _same_grids, rank_vector, correlation_array
        _same_grids(scores, other_scores)
        rows = []
        for day in scores:
            if not start <= day <= end:
                continue
            i = scores.day_indices[day]
            y = labels.values_at(i, clock)
            a, b = scores.matrix[i], other_scores.matrix[i]
            valid = scores.membership[i] & np.isfinite(a) & np.isfinite(b) & np.isfinite(y)
            n = int(valid.sum())
            if n < 5:
                continue
            ra = rank_vector(a[valid]); rb = rank_vector(b[valid]); ry = rank_vector(y[valid])
            ra_c = ra - ra.mean(); rb_c = rb - rb.mean()
            denom = float(np.dot(rb_c, rb_c))
            if denom == 0:
                continue
            beta = float(np.dot(ra_c, rb_c)) / denom
            residual = ra_c - beta * rb_c
            c = correlation_array(residual, ry)
            if c is not None:
                rows.append(c)
        return rows
    from .dsl import ranks
    rows = []
    for day in sorted(scores):
        if not start <= day <= end or day not in other_scores:
            continue
        common = {s: (scores[day][s], other_scores[day][s], labels.value(day, s, clock))
                  for s in scores[day]}
        common = {s: v for s, v in common.items() if None not in v}
        if len(common) < 5:
            continue
        ra = ranks({s: v[0] for s, v in common.items()})
        rb = ranks({s: v[1] for s, v in common.items()})
        ry = ranks({s: v[2] for s, v in common.items()})
        x = list(ra.values()); z = list(rb.values()); y = list(ry.values())
        n = len(x)
        mx = sum(x) / n; mz = sum(z) / n
        xc = [v - mx for v in x]; zc = [v - mz for v in z]
        denom = sum(v * v for v in zc)
        if denom == 0:
            continue
        beta = sum(xi * zi for xi, zi in zip(xc, zc)) / denom
        residual = [xc[i] - beta * zc[i] for i in range(n)]
        c = correlation(residual, y)
        if c is not None:
            rows.append(c)
    return rows


def _semantic_redundancy_note(candidate_ast, pool_ast):
    """G3: 候选与 pool 因子是否同 family（note-only 诊断，供观察误杀率）。

    FUXI_TYPE_NOTES=off 返回 None（不改任何 decision）；on 时返回诊断 dict。
    观察期语义：同 family + 相关>0.7 的候选标注 redundancy_semantic，但仅诊断、
    不升门控——待误杀率（被标注但 E1-E4 全过的候选占比）< 5% 才考虑升门控。
    """
    if os.environ.get("FUXI_TYPE_NOTES", "off") != "on":
        return None
    from .types_core import infer_ast, resolve
    cand_spec, _ = infer_ast(candidate_ast, lambda n: resolve(n, kind="field"))
    pool_spec, _ = infer_ast(pool_ast, lambda n: resolve(n, kind="field"))
    same = cand_spec.family == pool_spec.family and cand_spec.family != "none"
    return {"same_family": same, "candidate_family": cand_spec.family,
            "pool_family": pool_spec.family, "redundancy_semantic": same}


# 2026-10-30 (落地2): 秩相关阈值 0.7 以下的"灰色区"（0.5~0.7）曾被经济冗余漏网
# （A/B 实测 0.619/0.655 两对 short_reversal 因子双双录取）。降到 0.7 以下不再直接
# pass，而是标记 economic_overlap_required，交由 E3 账户层做「经济账户重叠 + 双向
# 增量」的第二道判定。灰色区下界取 0.5：低于 0.5 的秩相关不足以构成经济重叠嫌疑。
ECONOMIC_OVERLAP_GRAY = 0.5


def pool_redundancy(scores, pool_scores, snapshot, labels, clock, start, end, request, *, corr_threshold=0.7, candidate_ast=None):
    """E2 pool-redundancy gate: reject candidates that duplicate an admitted factor.

    A candidate with max |rank correlation| against the pool below corr_threshold
    is independent (pass). Above it, the candidate must still deliver a strictly
    positive residual alpha after orthogonalizing against the most-correlated pool
    factor; otherwise it is redundant and rejected. An empty pool passes by
    definition (no reference yet).

    Note on "new peaks": a correlated candidate that is *materially higher
    quality* than its pool member (a cleaner estimate of the same signal) is
    kept by the residual-alpha branch, not a separate path. In rank space
    ``candidate_ic = corr * pool_ic + residual_ic * sqrt(1 - corr**2)``, so a
    higher-quality correlated factor necessarily carries a positive residual IC;
    the residual test already admits it, and any additional "IC gap" test would
    be strictly weaker (its series is a sub-unit-shrunk copy of the residual
    series). Rejecting therefore fires only for genuine duplicates that add no
    orthogonal alpha.

    The ``economic_overlap_required`` flag (grey zone, 0.5 <= max_corr <
    corr_threshold) requests a second, *economic* redundancy check in the caller:
    a rank correlation below the hard threshold can still be economically
    redundant (two different wrappings of the same signal), so the caller runs a
    paired account increment against the matched control and rejects when the
    candidate adds no independent economic return.
    """
    if not pool_scores:
        return {"decision": "pass", "reject_class": None, "reason_code": "empty_pool_no_reference",
                "pool_size": 0, "corr_threshold": corr_threshold}
    best = None
    for member in pool_scores:
        c = signal_rank_correlation(scores, member["scores"], snapshot, start, end)
        if c is None:
            continue
        if best is None or c > best["corr"]:
            best = {"candidate_id": member["candidate_id"], "corr": c, "scores": member["scores"],
                    "canonical_ast": member.get("canonical_ast")}
    if best is None:
        return {"decision": "pass", "reject_class": None, "reason_code": "no_comparable_pool_member",
                "pool_size": len(pool_scores), "corr_threshold": corr_threshold}
    max_corr = best["corr"]
    # G3 语义冗余诊断（note-only，不影响 decision）：同 family + 相关>0.7 标注 redundancy_semantic，
    # 观察 2 周误杀率后再决定是否升门控。
    semantic = (_semantic_redundancy_note(candidate_ast, best.get("canonical_ast"))
                if candidate_ast is not None else None)
    if max_corr < corr_threshold:
        # 落地2：灰色区（0.5~0.7）秩相关不足以定性，但可能经济冗余，交由调用方
        # 在 E3 账户层做「经济账户重叠 + 双向增量」第二道判定。
        return {"decision": "pass", "reject_class": None, "reason_code": "independent_of_pool",
                "pool_size": len(pool_scores), "max_corr": max_corr, "corr_threshold": corr_threshold,
                "economic_overlap_required": max_corr >= ECONOMIC_OVERLAP_GRAY}
    residual_ic = residual_rank_ic(scores, best["scores"], snapshot, labels, clock, start, end)
    if not residual_ic:
        return {"decision": "reject", "reject_class": "redundancy",
                "reason_code": "redundant_no_residual_support", "redundant_with": best["candidate_id"],
                "pool_size": len(pool_scores), "max_corr": max_corr, "corr_threshold": corr_threshold,
                "economic_overlap_required": False, "semantic_redundancy": semantic}
    from .research_protocol import inference
    interval = inference(residual_ic, request, 20261018)
    if interval["status"] == "valid" and interval["lower"] > 0:
        # This is also how a "new peak" is admitted: a strictly higher-quality
        # correlated factor (a cleaner estimate of the same signal) has a
        # positive residual IC by construction, so it passes here rather than
        # being rejected as a duplicate.
        return {"decision": "pass", "reject_class": None,
                "reason_code": "high_corr_but_independent_residual_alpha", "redundant_with": best["candidate_id"],
                "pool_size": len(pool_scores), "max_corr": max_corr, "residual_alpha": interval,
                "corr_threshold": corr_threshold, "economic_overlap_required": False,
                "semantic_redundancy": semantic}
    return {"decision": "reject", "reject_class": "redundancy",
            "reason_code": "redundant_with_pool_factor", "redundant_with": best["candidate_id"],
            "pool_size": len(pool_scores), "max_corr": max_corr, "residual_alpha": interval,
            "corr_threshold": corr_threshold, "economic_overlap_required": False,
            "semantic_redundancy": semantic}


def _output_type_note(candidate):
    """FUXI_TYPE_NOTES=on 时返回 output_type 诊断 dict，off 返回 None（note-only）。

    治理 C8 断头：compile_ast 产出的量纲/语义类型信息此前算完即弃；此处把
    TypeSpec（dim/form/family/horizon/shape/direction）+ soft 违规码上浮进
    factor_notes，供多因子合成阶段按 family 做条件化，不影响 pass/reject。
    """
    if os.environ.get("FUXI_TYPE_NOTES", "off") != "on":
        return None
    from .types_core import infer_ast, resolve
    spec, type_violations = infer_ast(candidate["canonical_ast"],
                                      lambda n: resolve(n, kind="field"))
    return {
        "dim": list(spec.dim), "form": spec.form, "family": spec.family,
        "horizon": spec.horizon, "shape": spec.shape, "direction": spec.direction,
        "soft_violations": [v.code for v in type_violations if v.severity == "soft"],
    }


def _account_total_return(account):
    """纯因子账户总收益（落地4：E1 IC 与 E3 账户之间的断层诊断用）。"""
    perf = performance(account["daily"]) if account.get("daily") and account.get("eval_status") == "valid" else None
    return perf["total_return"] if perf else None


def _n_band_verdicts(spec, scores, control_scores, snapshot, market, request, *, enforce_excess):
    """n 敏感性带：同一候选在 {n, 2n, 10n} 三个口径上重新判定一次。

    只改 ``top_n``，其余 spec 字段保持声明值。``max_weight`` 有个坑必须处理：声明式等权时
    它是 ``1/top_n``，n 变了必须同步，否则 n=60 仍被 1/6 的单票上限压住，gross 只剩 1/6，
    比较的是两个不同仓位水平的账户；若声明值本身小于 ``1/n``（真实 mandate 约束），则保留
    声明值不动。判定沿用 ``paired_accounts``，与主口径同一套推断。

    成本：每多一个 n 就是候选 + 基准两次账户回放，故默认关闭（``FUXI_TOP_N_BAND=off``）。
    """
    from .holdings import band
    execution = digest(market["execution"])
    start, end = request["research_start"], request["research_end"]
    base_n = spec["top_n"]
    equal_weight = abs(spec["max_weight"] - min(1.0, 1.0 / base_n)) < 1e-12
    rows = []
    for n in band(base_n):
        spec_n = dict(spec, top_n=n,
                      max_weight=(min(1.0, 1.0 / n) if equal_weight else spec["max_weight"]))
        ir = compile_strategy(spec_n, scores, snapshot, execution)
        account = run_account(ir, market, start=start, end=end)
        base_ir = compile_strategy(dict(spec_n, candidate_id="band_baseline_" + str(n)),
                                   control_scores, snapshot, execution)
        base_account = run_account(base_ir, market, start=start, end=end)
        event = paired_accounts(account, base_account, request, enforce_absolute_excess=enforce_excess)
        rows.append({"n": n, "decision": event["decision"], "eval_status": event["eval_status"],
                     "reason_code": event["reason_code"],
                     "total_return": _account_total_return(account),
                     "paired_increment": (event.get("metrics") or {}).get("paired_increment")})
    verdicts = {row["decision"] for row in rows if row["eval_status"] == "valid"}
    stable = len(verdicts) == 1
    return {"base_n": base_n, "multiples": list(band(base_n)), "rows": rows,
            "stable": stable, "verdicts": sorted(verdicts),
            "reason_code": "top_n_band_stable" if stable else "top_n_band_unstable"}


def evaluate_candidate(candidate, scores, baseline_scores, snapshot, labels, market, policy, clock, *, top_n=6, baseline_cache=None, pool_scores=(), industry_map=None, regime_by_session=None, cap_by_session=None, holdings_registration=None):
    request = policy["request"]
    start, end = request["research_start"], request["research_end"]
    selected = {d: v for d, v in scores.items() if start <= d <= end}
    e0 = evaluation("E0", "valid", "catalog_and_PIT_contract_supported", decision="pass")
    if snapshot.payload.get("schema_version") == "fuxi.columnar_snapshot.1":
        e0["reason_code"] = "declared_latest_vintage_contract_research_only"
    e1 = factor_statistics(selected, snapshot, labels, DEFAULT_POLICY, clock)
    ic = [r["rank_ic"] for r in e1["diagnostics"]["sections"] if r["rank_ic"] is not None]
    from .research_protocol import inference
    interval = inference(ic, request, 1729) if ic else None
    e1["diagnostics"]["time_uncertainty"] = interval
    e1["diagnostics"]["power_required_sections"] = policy["minimum_effective_sections"]
    e1['diagnostics']['tail_resolution_adequate'] = (request['bootstrap_replicates']+1)*request['alpha']/request['max_trials']/2 >= 1
    require(request.get('research_gate_version') == 'history_research_v2',
            'E1 requires history_research_v2 screen; legacy calibrated power gate is retired')
    from types import SimpleNamespace
    from .research_protocol import screen
    sections=e1['diagnostics']['sections']
    yearly={y:{'n':len(v),'mean_rank_ic':mean(v) if v else None} for y in sorted({r['session'][:4] for r in sections})
            for v in [[r['rank_ic'] for r in sections if r['session'].startswith(y) and r['rank_ic'] is not None]]}
    exchanges={}
    for exchange in ('XSHG','XSHE'):
        subset={d:{s:v for s,v in row.items() if s.endswith(exchange)} for d,row in selected.items()}
        if not all(subset.values()):
            # 单交易所数据（如 synthetic fixture）：记 n=0，交由 screen 的
            # screen_positive_exchange_count=2 自然 reject，而非 fail-closed。
            # 数据完整性由快照认证负责，不在评估阶段 require。
            exchanges[exchange]={'n':0,'mean_rank_ic':None}
            continue
        proxy=SimpleNamespace(universe={d:list(v) for d,v in subset.items()},clocks=snapshot.clocks)
        e=factor_statistics(subset,proxy,labels,DEFAULT_POLICY,clock)
        exchanges[exchange]={'n':e['diagnostics']['valid_section_count'],'mean_rank_ic':e['diagnostics']['spearman']['mean']}
    screen(e1,request,yearly,exchanges)
    # E1 单调性诊断（P-20261019 → 2026-10-20 降级为 note-only）：不再作为 pass/reject
    # 门槛。A 股日频/周频单因子层的分组收益 Spearman 真实量级 ≈0.05~0.1，硬卡（如
    # spearman≥0.8）会误杀（Patton & Timmermann 2010 JFE 报告单调性检验低信噪比下
    # 功效仅 11-13%）。改为产出分组收益 + PT MR test 相邻差 p 值，仅作 factor_notes
    # 里的形状诊断，供多因子合成阶段做相对比较（IC 相近时选单调性更强者）。
    from .monotonicity import monotonicity_diagnostics, monotonicity_note
    monotonicity = monotonicity_note(monotonicity_diagnostics(
        scores, snapshot, labels, clock, start, end,
        block_length=request["block_length"], alpha=request["alpha"],
        replicates=request["bootstrap_replicates"]))
    e1["diagnostics"]["monotonicity"] = monotonicity  # note-only，不影响 decision
    # top-N 宽度诊断（note-only，2026-11-01 内嵌）：N 扫描不再作为独立研究，
    # 每个新因子入库自动获得 top-N 曲线 + N* + 三档宽度建议（A/B/C），供 JQ
    # 模板 TOP_N 参数化。与 monotonicity 同属形状诊断、不设硬门槛。
    from .monotonicity import topn_curve
    topn = topn_curve(scores, snapshot, labels, clock, start, end)
    e1["diagnostics"]["topn_curve"] = topn  # note-only，不影响 decision
    # 稳健性因子备注（note-only，不参与 pass/reject）：行业/市场状态/市值适用性，
    # 供多因子合成阶段做条件化限制。行业映射缺省时 best-effort 加载申万映射
    # （缺失则如实标注 unavailable），regime 标签需外部提供。
    from .applicability import applicability_notes, default_shenwan_industry_map
    if industry_map is None:
        industry_map = default_shenwan_industry_map()
    if regime_by_session is None:
        # regime 标签 best-effort 从缓存加载（不触网）；缓存缺失则如实 unavailable。
        from .regime import default_csi300_regime
        regime_by_session = default_csi300_regime()
    if cap_by_session is None:
        # 市值分段 best-effort 从缓存加载（不触网）；缓存缺失则如实 unavailable。
        from .cap_data import default_cap_by_session
        cap_by_session = default_cap_by_session()
    factor_notes = applicability_notes(scores, snapshot, labels, clock, start, end,
                                       industry_map=industry_map, regime_by_session=regime_by_session,
                                       cap_by_session=cap_by_session)
    factor_notes["monotonicity"] = monotonicity  # note-only 形状诊断，与 regime/cap/industry 并列
    factor_notes["topn_curve"] = topn  # note-only 宽度诊断（A/B/C 三档），供 JQ TOP_N 参数化
    # 落地3：裸字段水平暴露标注（raw field leaf = size/价格暴露，非可交易 alpha）。
    # note-only 诊断，录取门控在 acceptance 层（raw_level_exposure_cannot_grant_alpha）。
    from .e3_baseline import raw_level_exposure
    factor_notes["raw_level_exposure"] = raw_level_exposure(candidate["canonical_ast"])
    # P2 类型信息上浮（C8 治理）：output_type 段（note-only，不改 decision）。
    output_type = _output_type_note(candidate)
    if output_type is not None:
        factor_notes["output_type"] = output_type
    try:
        similarity = paired_scores(scores, baseline_scores, start, end)
        e2 = evaluation("E2", "valid", "independence_description_pending_economic_increment",
                        scope="research", metrics=similarity, n_pairs=similarity["n_pairs"])
        from .attribution import style_attribution
        close = {"field":"close"}
        style = evaluate_ast(node("div",node("std",close,window=20),node("mean",close,window=20)),snapshot)
        e2["diagnostics"]["style_attribution"] = style_attribution(selected,
                {"frozen_momentum20":baseline_scores,"raw_price_cv20":style},labels,snapshot,clock)
        # E2 is now a real pool-redundancy gate (P-20261018-014): the decision is
        # made independently against the already-admitted pool, never mirrored from E3.
        redundancy = pool_redundancy(scores, pool_scores, snapshot, labels, clock, start, end, request,
                                     candidate_ast=candidate["canonical_ast"])
        e2["diagnostics"]["pool_redundancy"] = redundancy
        e2.update(decision=redundancy["decision"], reject_class=redundancy["reject_class"],
                  reason_code=redundancy["reason_code"])
    except ValueError as exc:
        e2 = evaluation("E2", "data_insufficient", "independence_zero_pairs", diagnostics={"error": str(exc)})
    spec = strategy_spec(candidate["candidate_id"], top_n=top_n, max_weight=min(1., 1/top_n),
                         rebalance_sessions=labels.payload["label_spec"]["horizon_sessions"])
    # 落地1：候选账户改为纯因子账户（不再 50/50 混合病态动量 straw-man），与 JQ
    # 导出口径一致（JQ 只内嵌纯因子 dense rank）。
    ir = compile_strategy(spec, scores, snapshot, digest(market["execution"]))
    candidate_account = run_account(ir, market, start=start, end=end)

    from .e3_baseline import (candidate_archetype, matched_control_scores,
                              null_distribution_returns, null_floor_pass, null_percentile)
    archetype = candidate_archetype(candidate)
    control_scores = matched_control_scores(pool_scores, archetype)
    # 2026-10-19: certified historical runs also require absolute excess (CSI300 +
    # CSI500) whenever the candidate's absolute return is non-positive. Synthetic and
    # uncertified fixtures keep the historical paired-only decision.
    enforce_excess = (snapshot.payload.get("exposure") != "synthetic"
                      and bool(market.get("event_coverage_certified"))
                      and bool(market.get("tradability_certified")))

    def baseline_run(cost=1., capacity=1.):
        key = digest([baseline_ir['ir_hash'], market['market_hash'], start, end, cost, capacity])
        if baseline_cache is not None and key in baseline_cache:
            return baseline_cache[key]
        value = run_account(baseline_ir, market, start=start, end=end,
                            cost_multiplier=cost, participation_multiplier=capacity)
        if baseline_cache is not None:
            baseline_cache[key] = value
        return value

    if control_scores is not None:
        # Tier1：同 archetype 已录取因子匹配控制（主基线）。
        control_spec = dict(spec, candidate_id="matched_control_" + archetype)
        baseline_ir = compile_strategy(control_spec, control_scores, snapshot, digest(market["execution"]))
        baseline_account = run_account(baseline_ir, market, start=start, end=end)
        e3 = paired_accounts(candidate_account, baseline_account, request,
                             enforce_absolute_excess=enforce_excess)
        # 2026-11-15 (P-20261115-00x)：paired_accounts 在 data_insufficient 分支
        # （account_path_not_identifiable / market_evidence_not_certified）返回 metrics=None；
        # 原实现直接写 e3["metrics"][...] 会抛 TypeError 让整条候选进 engineering_errors。
        # 这里改为：有 metrics 写 metrics，否则写 diagnostics 并显式标记 guard（不补数、不改判定）。
        _e3_annotate(e3, baseline_kind="same_archetype_matched_control",
                     matched_control_archetype=archetype)
    else:
        # Tier2：空 archetype → 随机零分布分位（无偏 placebo 参照）。
        null_returns = null_distribution_returns(snapshot, market, request, top_n=top_n,
                                                 rebalance_sessions=spec["rebalance_sessions"])
        cand_total = _account_total_return(candidate_account)
        floor_ok, floor_reason = null_floor_pass(cand_total, null_returns)
        from .benchmarks import absolute_excess, excess_gate
        excess = absolute_excess(candidate_account["daily"]) if enforce_excess else None
        gate_ok, gate_reason = (excess_gate(excess, cand_total) if enforce_excess
                                else (True, "excess_not_enforced"))
        passed = floor_ok and gate_ok
        if not floor_ok:
            reason = floor_reason
        elif not gate_ok:
            reason = gate_reason
        else:
            reason = "null_distribution_and_absolute_excess"
        e3 = evaluation("E3", "valid", reason, decision="pass" if passed else "reject",
                        reject_class=None if passed else "economic", scope="account",
                        metrics={"baseline_kind": "random_null_distribution",
                                 "null_distribution": {"returns": null_returns,
                                                       "candidate_total_return": cand_total,
                                                       "percentile": null_percentile(cand_total, null_returns)},
                                 "absolute_excess": excess,
                                 "absolute_excess_gate": {"passed": gate_ok, "reason": gate_reason}},
                        n_pairs=len(null_returns))
        # 返回结构需非空 baseline_ir/baseline_account：回退全局动量并显式标记 fallback。
        baseline_spec = dict(spec, candidate_id="frozen_baseline_" + digest(baseline_scores))
        baseline_ir = compile_strategy(baseline_spec, baseline_scores, snapshot, digest(market["execution"]))
        baseline_account = run_account(baseline_ir, market, start=start, end=end)
        _e3_annotate(e3, baseline_fallback="legacy_momentum_straw_man")

    # 落地4：纯因子组合收益快照（E1 IC 与 E3 账户之间的断层诊断）。
    _e3_annotate(e3, candidate_pure_factor_total_return=_account_total_return(candidate_account))

    # ── top_n 登记 + 选择可识别性（P-20261031-005）
    # 2026-10-31：top_n 从「自由参数」降级为「登记参数」。池级登记值由 B1 容量 + B3 检出
    # 两条不读收益的约束算得（fuxi_v1/holdings.py），全候选共用、冻结、带 hash；B2 并列
    # 分辨率是候选级量，留在这里逐候选判。默认 note：只记录不改判定。
    from . import holdings as holdings_module
    protocol = holdings_module.protocol_mode()
    registration_check = None
    if protocol != "off":
        registration = holdings_registration
        if registration is None:
            registration = holdings_module.env_registration()
        registration_check = holdings_module.note(top_n, registration)
        if registration_check is not None:
            e3["diagnostics"]["holdings_registration"] = registration_check
    identifiability = None
    if selected:
        identifiability = holdings_module.measure_series(selected, top_n)
        identifiability["expanded"] = identifiability["max_holdings"] > top_n
        e3["diagnostics"]["selection_identifiability"] = identifiability
    band = None
    band_mode = holdings_module.band_mode()
    band_cost_note = None
    if band_mode != "off":
        if control_scores is None:
            band_cost_note = "null_tier_band_not_run"   # 零分布档每换一个 n 要重算整组 placebo
        elif e3["eval_status"] != "valid":
            band_cost_note = "band_not_run_on_nonvalid_account"
        else:
            band = _n_band_verdicts(spec, scores, control_scores, snapshot, market, request,
                                    enforce_excess=enforce_excess)
            e3["diagnostics"]["top_n_band"] = band
    if band_cost_note is not None:
        e3["diagnostics"]["top_n_band"] = {"mode": band_mode, "skipped": band_cost_note}
    if protocol == "enforce" and e3["eval_status"] == "valid" \
            and snapshot.payload.get("exposure") != "synthetic":
        problems = holdings_module.protocol_problems(registration_check, identifiability,
                                                     band, band_mode)
        if problems:
            e3["diagnostics"]["top_n_protocol"] = {"problems": problems, "enforced": True}
            if e3["decision"] == "pass":
                e3["decision"], e3["reject_class"] = "reject", "protocol"
                e3["reason_code"] = problems[0]

    if snapshot.payload["exposure"] == "synthetic":
        e3["economic_reward_eligible"] = False
        e3["evidence_scope"] = "diagnostic"
        e3["decision"], e3["reject_class"] = "not_applicable", None
        e3["reason_code"] = "synthetic_account_engineering_only"
    # 落地2：灰色区（0.5~0.7）经济账户重叠第二道判定。Tier1 时 E3 的配对增量正是
    # 「候选 vs 同 archetype 匹配控制」的经济增量；若增量不显著，候选只是同信号的
    # 另一包装，经济冗余 → E2 reject（堵 0.619/0.655 的秩相关漏网）。
    redundancy = e2.get("diagnostics", {}).get("pool_redundancy", {})
    if redundancy.get("economic_overlap_required") and e3["eval_status"] == "valid" and e3["decision"] != "not_applicable":
        inc = e3.get("metrics", {}).get("paired_increment") or {}
        if control_scores is not None and inc.get("status") == "valid" and (inc.get("lower") is None or inc.get("lower") <= 0):
            e2.update(decision="reject", reject_class="redundancy",
                      reason_code="economic_account_overlap_no_increment")
            e2["diagnostics"]["economic_overlap"] = {"decision": "reject",
                                                     "reason_code": "economic_account_overlap_no_increment",
                                                     "paired_increment": inc}
        else:
            e2["diagnostics"]["economic_overlap"] = {"decision": "pass",
                                                     "reason_code": "economic_increment_present_or_not_applicable"}
    ablations = []
    ast = candidate["canonical_ast"]
    # Multi-field candidates must expose each individually computable child channel.
    if len(candidate["required_fields"]) > 1:
        channels = single_field_channels(ast)
        for index, channel in enumerate(channels):
            child = channel["ast"]
            try:
                child_scores = evaluate_ast(child, snapshot)
                result = factor_statistics({d:v for d,v in child_scores.items() if start <= d <= end},
                                           snapshot, labels, DEFAULT_POLICY, clock)
                ablations.append({"child_index": index, "ast": child, "fields":channel["fields"], "evaluation": result,
                                  "paired_against_full": paired_scores(scores, child_scores, start, end)})
                # 落地1：单通道剥离账户也走纯因子（不再 50/50 混合动量），与候选纯因子账户同口径。
                ablated_ir = compile_strategy(dict(spec,candidate_id=candidate["candidate_id"]+":channel:"+str(index)),
                      child_scores,snapshot,digest(market["execution"]))
                ablated_account = run_account(ablated_ir,market,start=start,end=end)
                ablations[-1]["full_vs_channel_account"] = paired_accounts(candidate_account,ablated_account,request)
            except ValueError as exc:
                ablations.append({"child_index": index, "eval_status": "error", "reason": str(exc)})
        e2["diagnostics"]["single_channel_ablation"] = ablations
        complete = len(ablations) >= 2 and set(candidate["required_fields"]) == {f for c in channels for f in c["fields"]}
        identified = complete and all(x.get("full_vs_channel_account",{}).get("eval_status") == "valid" for x in ablations)
        # 单通道剥离降级为诊断告警：组合因子的价值常来自低相关组件的叠加，
        # 不再要求每个单字段通道独立建立账户增量（E2 最终 decision 仍 = e3.pass）。
        e2["diagnostics"]["single_channel_complete"] = complete
        e2["diagnostics"]["single_channel_identified"] = identified
        e2["diagnostics"]["single_channel_all_pass"] = (
            identified and all(x["full_vs_channel_account"]["decision"] == "pass" for x in ablations))
    stress = []
    for name, cost, capacity in (("double_cost", request["cost_stress_multiplier"], 1.),
                                 ("reduced_capacity", 1., request["capacity_stress_multiplier"])):
        a = run_account(ir, market, start=start, end=end, cost_multiplier=cost, participation_multiplier=capacity)
        b = baseline_run(cost,capacity)
        stress.append({"scenario": name, "evaluation": paired_accounts(a, b, request)})
    valid = all(x["evaluation"]["eval_status"] == "valid" for x in stress)
    passed = valid and all(x["evaluation"]["decision"] == "pass" for x in stress)
    e4 = evaluation("E4", "valid" if valid else "data_insufficient", "cost_capacity_stress_and_selection_accounting",
                    decision=("pass" if passed else "reject") if valid else "not_applicable",
                    reject_class="economic" if valid and not passed else None,
                    metrics={"stress": stress} if valid else None,
                    diagnostics={"stress": stress, "selection_scope": "adaptive_research_diagnostic", "max_trials": request["max_trials"]},
                    scope="research")
    e5 = evaluation("E5", "not_evaluated", "future_acceptance_requires_registered_freeze_and_mature_observations",
                    scope="forward_acceptance")
    return {"candidate_id": candidate["candidate_id"], "evaluations": [e0,e1,e2,e3,e4,e5],
            "strategy_ir": ir, "baseline_ir": baseline_ir,
            "candidate_account": candidate_account, "baseline_account": baseline_account,
            "policy_hash": policy["policy_hash"], "snapshot_hash": snapshot.hash,
            "source_scope": snapshot.payload["exposure"],
            "factor_notes": factor_notes,
            "selection_audit": snapshot.payload.get('provenance',{}).get('selection_audit')}
