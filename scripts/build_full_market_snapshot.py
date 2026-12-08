"""Build a full A-share columnar snapshot (fuxi.columnar_snapshot.1) from catalog_v3.

This is the missing build entry point for fuxi_v1.full_market_input.build_full_market_input
(the builder previously had zero callers across the repo). Run with the project interpreter
(pandafactor_env), which must have pyarrow installed (catalog partitions are parquet).

Output layout (per build_full_market_input):
    input.json / RECEIPT.json / AUDIT.json / MEMBERSHIP.json
    arrays/  (field_*.npy, barriers, membership, label_values, label_status, market_*)
    audit_arrays/ (active, reason_masks, name_states, full_halt, partial_halt, masks...)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fuxi_v1.full_market_input import build_full_market_input

DEFAULT_CATALOG = ROOT / "data" / "fuxi_v1" / "supplements" / "20261003" / "catalog_v3"
DEFAULT_OUT = ROOT / "data" / "fuxi_unified" / "snapshots" / "fullmarket_columnar"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog-root", type=str, default=str(DEFAULT_CATALOG))
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    ap.add_argument("--start", type=str, default="2024-01-02")
    ap.add_argument("--end", type=str, default="2026-09-24")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--listing-age-days", type=int, default=60)
    ap.add_argument("--fractional-share-policy", type=str, default="block",
                    choices=["block", "floor", "ceil"])
    args = ap.parse_args()
    payload = build_full_market_input(
        args.catalog_root, args.out,
        start=args.start, end=args.end, warmup=args.warmup, horizon=args.horizon,
        listing_age_calendar_days=args.listing_age_days,
        fractional_share_policy=args.fractional_share_policy,
    )
    audit = payload["audit"]
    print("BUILD_OK members=%d sessions=%d eligible_cells=%d channel_missing=%s"
          % (audit["members"], audit["sessions"], audit["eligible_cells"],
             audit["channel_missing"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
