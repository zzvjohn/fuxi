"""Candidate-level rebalance-frequency adaptation (P4 rule, 2026-10-26).

Production landing, Phase 1. Gated by ``FUXI_V1_HORIZON_ADAPT`` (default
``off``): when off the production path is bit-identical to the pre-adaptation
code. When on, ``settle_candidate`` scans a candidate that already passed the
h=5 E0-E4 admission and — for the largest horizon in ``{20, 10}`` whose
E0-E4 admission still passes — re-generates the JQ standalone at that horizon.
h=5 stays the fallback (it is the already-admitted native default).

The one hard rule fixed in P4: preferred_horizon is "paired-increment
significant (E3 lower > 0 AND E4 double-stress pass) + maximal horizon", NOT
"max absolute return". Monthly (h=20) maximises absolute return but erodes the
paired increment signal-to-noise (candidate and the monthly-momentum baseline
converge), so absolute return systematically over-picks h=20.
"""
import json

from .contracts import digest
from .data import Labels
from .datasets import materialize_labels
from .policy import calibration_request, register_calibration
from .research_evaluation import evaluate_candidate
from .acceptance import AcceptanceService
from .evidence import now

SCAN_HORIZONS = (20, 10)  # descending; 5 is the already-admitted fallback

# P-20261027-016: horizon overrides for candidates whose real JQ backtest refutes
# the research-side "paired-increment + maximal horizon" pick. Content-addressed
# (digest(candidate)) and scoped to the exact verified factor — NOT a family-wide
# rule ("只判所测不推全族": one verified reversal does not generalise to a family).
#   947ecf5c... = factor_40f3f5f8e4d6d1c811e (价格水平/低振幅, sub(low,high)):
#     real JQ backtest is monotonically decreasing h5(201.57%) > h10(193.92%) >
#     h20(145.19%); P4 wrongly upgraded 10->20. Force h5 fallback.
FORCED_H5_CANDIDATES = frozenset({
    "947ecf5c18aa2e246ce08d4976eae35b3f6b23fc9f97b3156ff40ffcdb5722c4",
})


def adaptive_cal_index(snapshot, horizon):
    """h>=10 needs calibration mature-sections >= 2*(horizon+1); the h=5
    ``cal_index=80`` leaves ~40 sections, too few for h=20 (needs >=42)."""
    return max(80, snapshot.start + 3 * (horizon + 1) + 3)


def scan_preferred_horizon(store, campaign_id, candidate, scores, baseline_scores,
                           snapshot, market, clock, *, top_n=6, max_trials=80,
                           minimum_detectable_ic=None, pool_scores_by_horizon=None):
    """Scan ``SCAN_HORIZONS`` descending; return the first horizon whose E0-E4
    admission passes.

    Returns ``{"preferred_horizon": h, "final": {...}}`` or
    ``{"preferred_horizon": None, "final": None}`` when no scanned horizon
    passes (the caller falls back to the already-admitted h=5 result).

    ``pool_scores_by_horizon``: optional ``{h: [pool_score_dict, ...]}``.
    Phase 1 passes ``None`` (empty pool) — the E2 redundancy gate is horizon
    weak (P4: all 11 candidates pass E2 under their preferred horizon) and the
    real E2 gate already ran on the h=5 worker result. The preferred_horizon
    decision is driven by E3/E4 paired increment, not E2.
    """
    pool_scores_by_horizon = pool_scores_by_horizon or {}
    if digest(candidate) in FORCED_H5_CANDIDATES:
        # Real-backtest-refuted candidate: bypass the scan and force the h=5
        # fallback (the caller keeps the already-admitted h=5 result).
        return {"preferred_horizon": None, "final": None, "forced_h5_revert": True}
    for h in SCAN_HORIZONS:
        labels = Labels(materialize_labels(snapshot, market, horizon=h), snapshot)
        cal_index = adaptive_cal_index(snapshot, h)
        research_index = cal_index + h + 2
        kwargs = ({"minimum_detectable_ic": minimum_detectable_ic}
                  if minimum_detectable_ic is not None else {})
        request = calibration_request(snapshot, calibration_end=snapshot.sessions[cal_index],
                                      research_start=snapshot.sessions[research_index],
                                      max_trials=max_trials, horizon=h, **kwargs)
        # register_calibration is idempotent per campaign_id; each horizon owns a
        # distinct sub-campaign id so a re-scan never collides with another horizon.
        # P-20261026-015: the sub-campaign id must ALSO bind the candidate identity —
        # settle_candidate shares one run-level campaign_id across all candidates, so
        # a horizon-only suffix collides on the frozen-campaign contract as soon as a
        # second candidate scans the same horizon. Bind digest(candidate) into the id
        # and reuse the stored registered_at on re-scan so the config digest stays
        # stable (no now() drift across resume / repeated scans).
        h_campaign_id = campaign_id + ":h" + str(h) + ":" + digest(candidate)
        existing = store.db.execute("SELECT config FROM campaigns WHERE id=?",
                                    (h_campaign_id,)).fetchone()
        registered_at = json.loads(existing[0])["registered_at"] if existing else now()
        store.campaign(h_campaign_id, {"schema_version": "fuxi.campaign.1",
                                       "campaign_id": h_campaign_id,
                                       "registered_at": registered_at})
        policy = register_calibration(store, h_campaign_id, request, baseline_scores,
                                      snapshot, labels, clock)
        result = evaluate_candidate(candidate, scores, baseline_scores, snapshot, labels,
                                    market, policy, clock, top_n=top_n,
                                    pool_scores=pool_scores_by_horizon.get(h, ()))
        evaluation_id = store.append("evaluation", result)
        admission = AcceptanceService(store).research(evaluation_id)
        if admission["jq_candidate_allowed"]:
            return {"preferred_horizon": h,
                    "final": {"result": result, "admission": admission,
                              "evaluation_id": evaluation_id, "labels": labels,
                              "policy": policy}}
    return {"preferred_horizon": None, "final": None}
