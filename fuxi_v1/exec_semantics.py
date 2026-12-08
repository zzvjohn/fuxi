"""L2 delta-order smoke checks for JQ return rows (record-only, never adjudicates).

P-20261126-001: 三道检查之 L2。研究结论（execution_contract 2026-11）：执行通道收益
在日线撮合平台上的主要风险源是账户语义漂移（重复加仓/持仓数超过 top_n/目标未变仍买入）。
伏羲原生引擎与 JQ 编译策略已实现 delta-order（P-20261030-001/002），本模块只做**回传侧
冒烟核对**：把同一条判据施加到已回传的逐日账户行上。违反时仅报告，不改变
import-jq-parity 的裁决。
"""


def smoke_delta_order(rows, top_n, *, nav_ref=None, nav_tolerance=0.05):
    """对逐日账户行做三条 delta-order 冒烟判据，返回记录型报告。

    rows: import-jq-parity 的 observed/expected 行列表；每行为 dict，可能含
      target_weights（dict, code->weight 或 None）、orders（list，元素含
      requested_shares，买入为正）、holdings（dict, code->shares）、nav（float）、
      key/session（str）。字段缺失时该行相应检查跳过，不算违反。
    判据：
      1) holdings_le_top_n：任一行持仓数 <= top_n（delta-order 承诺持仓不漂移）；
      2) unchanged_target_zero_buys：连续两个"有目标权重"的行目标权重相同
         -> 后一行不得出现 requested_shares>0 的买入订单（连续目标不变应零买入）；
      3) first_nav_matches_local：首行 nav 与本地预期首日 nav 相对差 <= nav_tolerance
         （nav_ref 为 None 时跳过）。
    返回 {"smoke_pass":bool, "checks":[{"check","ok","detail"}...],
          "violations":[{"check","session","detail"}...]}。
    """
    checks = []
    violations = []
    prev_targets = None
    prev_targets_session = None
    n_holdings_rows = 0
    n_holdings_violations = 0
    n_unchanged_violations = 0
    first_nav = None
    first_session = None
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        session = row.get("key") or row.get("session")
        holdings = row.get("holdings")
        if isinstance(holdings, dict):
            n_holdings_rows += 1
            if len(holdings) > top_n:
                n_holdings_violations += 1
                violations.append({"check": "holdings_le_top_n", "session": session,
                                   "detail": "holdings %d > top_n %d" % (len(holdings), top_n)})
        targets = row.get("target_weights")
        if isinstance(targets, dict) and targets:
            if prev_targets is not None and targets == prev_targets:
                buys = [o for o in (row.get("orders") or []) if isinstance(o, dict)
                        and (o.get("requested_shares") or 0) > 0]
                if buys:
                    n_unchanged_violations += 1
                    violations.append({"check": "unchanged_target_zero_buys", "session": session,
                                       "detail": "targets unchanged since %s but %d buy order(s)"
                                       % (prev_targets_session, len(buys))})
            prev_targets = targets
            prev_targets_session = session
        nav = row.get("nav")
        if first_nav is None and isinstance(nav, (int, float)):
            first_nav = float(nav)
            first_session = session
    checks.append({"check": "holdings_le_top_n", "ok": n_holdings_violations == 0,
                   "detail": "%d/%d rows above top_n" % (n_holdings_violations, n_holdings_rows)})
    checks.append({"check": "unchanged_target_zero_buys", "ok": n_unchanged_violations == 0,
                   "detail": "%d violations" % n_unchanged_violations})
    if nav_ref is not None and first_nav is not None:
        rel = abs(first_nav - float(nav_ref)) / float(nav_ref) if nav_ref else None
        ok = rel is not None and rel <= nav_tolerance
        checks.append({"check": "first_nav_matches_local", "ok": ok,
                       "detail": "first_nav=%s nav_ref=%s rel=%s"
                       % (first_nav, nav_ref, None if rel is None else round(rel, 6))})
        if not ok:
            violations.append({"check": "first_nav_matches_local", "session": first_session,
                               "detail": "first_nav=%s nav_ref=%s rel=%s"
                               % (first_nav, nav_ref, None if rel is None else round(rel, 6))})
    else:
        checks.append({"check": "first_nav_matches_local", "ok": None,
                       "detail": "skipped: nav_ref missing or no first nav"})
    return {"smoke_pass": not violations, "checks": checks, "violations": violations}


EXEC_CHANNEL_CLASSES = ("reversal", "size", "momentum", "lowvol", "value", "quality",
                        "liquidity", "other")


def channel_advisory(factor_class, rebalance_sessions):
    """L1 通道建议（警示级，不构成裁决）。

    依据 stage_d/l1_model.json（execution_contract 阶段C 定案）：
    reversal × 5日 调仓是唯一有信号特异 T+1 增益的组合（+9.6pp 点估/保守 +4.8pp，
    WA 窗、超同窗置换 null 上确界 p=0.048）；其余类别默认当日通道。WC/WD 样本外
    A/B 结果出来前，此建议仅是记录。
    """
    if factor_class == "reversal" and rebalance_sessions == 5:
        return {"channel": "dual_channel_ab_recommended", "gap_hat_pp": 9.6,
                "conservative_pp": 4.8, "source": "l1_model.json 2026-11-25",
                "status": "advisory_record_only"}
    return {"channel": "default_same_session", "gap_hat_pp": None,
            "status": "advisory_record_only"}
