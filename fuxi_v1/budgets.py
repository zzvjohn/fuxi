"""Single source of truth for worker wall-clock budgets.

2026-10-19 (user-authorized): the native worker window was raised from 300s to
420s because the certified ledger_v1 snapshot needs ~110-255s per candidate and
the parent-measured settlement could exceed the reservation by <1s, which used
to poison the campaign permanently (``campaigns.status='budget_overrun'``).

2026-10-20 (user-authorized): raised again to 600s after the round-4 halt at
429.7s/438.9s against the 428.4s tolerance. The LLM arm evaluates one candidate
in ~410-440s, which sits at the edge of the 420s window; 600s gives ~160-190s
of headroom. FIXED_OVERHEAD_SECONDS stays 420 (independent one-time settle buffer).

2026-10-28 (user-authorized): raised again to 800s after the round-18 halt at
691.6s/700.1s/784.71s against the 612s tolerance. The fixed arm evaluates a
jq_eligible fixed_template candidate through E0-E4 plus JQ bundle generation in
~690-785s, which sits beyond the 600s window; 800s gives ~115-125s of headroom
(2% tolerance admits up to 816s). FIXED_OVERHEAD_SECONDS stays 420.

2026-11-08 (user-authorized): raised to 850s and the overrun tolerance to 5%
after the round-2 halt at 830.0s against the 816s tolerance, which left the
2026-11-08 fuxi v2.4 cycle run unified_3f49a78cc3a2f6cd254bb978 refused with
only 12/80 candidates attempted. The same fixed arm hit the E0-E4 + JQ bundle
cost (~830s) again, so 850s gives ~20s of headroom and 5% admits measurement
jitter up to 892.5s per attempt. FIXED_OVERHEAD_SECONDS stays 420; 80x850+420
= 68420 stays below the 70000s workflow cap.

Two numbers must stay consistent wherever they are consumed:
  * ``worker_timeout_seconds()`` — the actual per-attempt wall clock;
  * ``budget_units(rounds, candidates)`` — the reservation the campaign freezes.

``OVERRUN_TOLERANCE`` keeps measurement jitter (parent spawn/teardown) from
being reported as a real budget breach. It does not relax the total cap: the
campaign still stops when cumulative spend exceeds ``budget_units``.
"""
import os

DEFAULT_WORKER_TIMEOUT_SECONDS = 850
MIN_WORKER_TIMEOUT_SECONDS = 120
FIXED_OVERHEAD_SECONDS = 420
OVERRUN_TOLERANCE = 0.05


def worker_timeout_seconds(environ=None):
    source = os.environ if environ is None else environ
    raw = source.get("FUXI_V1_WORKER_TIMEOUT")
    try:
        value = int(raw) if raw not in (None, "") else DEFAULT_WORKER_TIMEOUT_SECONDS
    except (TypeError, ValueError):
        value = DEFAULT_WORKER_TIMEOUT_SECONDS
    return max(MIN_WORKER_TIMEOUT_SECONDS, value)


def budget_units(rounds, candidates, worker_timeout=None):
    timeout = worker_timeout if worker_timeout is not None else worker_timeout_seconds()
    return int(rounds) * int(candidates) * int(timeout) + FIXED_OVERHEAD_SECONDS


def is_overrun(actual, reserved):
    """True only when the attempt genuinely exceeded its reservation.

    A 5% (and never less than the float noise of the measurement) tolerance is
    applied so that a 300.3s measurement against a 300s reservation no longer
    halts the whole campaign.
    """
    if actual is None or reserved is None:
        return False
    allowed = max(float(reserved) * (1.0 + OVERRUN_TOLERANCE), float(reserved) + 1e-6)
    return float(actual) > allowed
