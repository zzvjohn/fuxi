#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fuxi retention: strip regenerable bulk artifacts, keep auditable evidence.

Design doc: reports/fuxi_retention_plan_20261114.md

Tiers
-----
runs     : keep the newest N run dirs intact; older runs keep L1 evidence
           (COMPLETE/LAST_FAILURE/protocol/campaign report/bundle summaries/
           jq_strategy.py/catalog) and drop bulky regenerable artifacts
           (attempts result.json, bundles evaluation.json/strategy_ir.json/
           score_values.npy/score_membership.npy, stale evidence.sqlite).
qlib     : drop nuwa intermediate panels under research/qlib_daily/reports
           (_p15*/_p16*/_p18_panels/_p19*/_factor_panel*/_cn_all_ext_panels).
reports  : inside old campaign dirs (reports/fuxi_*), drop heavy .sqlite/.npy/
           .json (>20MB) while keeping REPORT*/manifest*/summary*/index* and all
           .md/.log/.csv/.txt/.py.
temp     : remove fuxi_v1/tests/_scratch, __pycache__ dirs and tmp/** (>3 days).

Safety: dry-run by default; only --apply deletes. Protected paths are hard-coded
and re-checked per file. A JSON log is written to reports/fuxi_retention_log_<date>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(r"E:/quant")
RUNS = ROOT / "data" / "fuxi_unified" / "runs"
QLIB = ROOT / "research" / "qlib_daily"
REPORTS = ROOT / "reports"
TESTS_SCRATCH = ROOT / "fuxi_v1" / "tests" / "_scratch"
TMP = ROOT / "tmp"
LOG_DIR = REPORTS

# Hard protection: absolute path fragments that must never be deleted.
PROTECTED_FRAGMENTS = (
    "/snapshots/",
    "/data/raw/",
    "/qlib_bin/",
    "/deliverables/",
    "/reports/daily/",
    "/.workbuddy/",
    "/factor_library/",
    "/data/jq_logs/",
    "/data/fuxi_unified/curated_memory/",
    "/pandafactor_env/",
)
PROTECTED_NAMES = {
    "COMPLETE.json",
    "LAST_FAILURE.json",
    "RUN_PROTOCOL.json",
    "WRITER_INVENTORY.json",
    "CAMPAIGN_REQUEST.json",
    "candidate.json",
    "admission.json",
    "compiler.json",
    "policy.json",
    "manifest.json",
    "scores.json",
    "jq_strategy.py",
}
PROTECTED_TOP_FILES = {
    "cycle_request.json",
    "policy.json",
    "runtime_policy.json",
}

RUN_DROP_NAMES_ATTEMPT = {"result.json"}
RUN_DROP_NAMES_BUNDLE = {
    "evaluation.json",
    "strategy_ir.json",
    "score_values.npy",
    "score_membership.npy",
}
QLIB_DROP_PATTERNS = (
    "_p15",
    "_p16",
    "_p18_panels",
    "_p19",
    "_factor_panel",
    "_cn_all_ext_panels",
    "_ff_cache",
)
REPORT_KEEP_RE = re.compile(r"(report|manifest|summary|index)", re.IGNORECASE)
REPORT_HEAVY_SUFFIX = {".sqlite", ".sqlite-shm", ".sqlite-wal", ".npy", ".json"}
REPORT_HEAVY_MIN = 20 * 1024 * 1024


def is_protected(path: Path) -> bool:
    posix = path.as_posix()
    if any(frag in posix for frag in PROTECTED_FRAGMENTS):
        return True
    if path.name in PROTECTED_NAMES:
        return True
    try:
        if path.parent == ROOT / "data" / "fuxi_unified" and path.name in PROTECTED_TOP_FILES:
            return True
    except OSError:
        pass
    return False


def run_dirs() -> list[Path]:
    dirs = [d for d in RUNS.iterdir() if d.is_dir()] if RUNS.exists() else []
    return sorted(dirs, key=lambda p: p.stat().st_mtime, reverse=True)


def collect_runs(keep: int, evidence_keep: int) -> list[tuple[Path, str, int]]:
    out: list[tuple[Path, str, int]] = []
    dirs = run_dirs()
    for idx, run in enumerate(dirs):
        if idx < keep:
            continue
        for camp_attempt in run.glob("research/campaign_*/attempts/*"):
            if not camp_attempt.is_dir():
                continue
            for name in RUN_DROP_NAMES_ATTEMPT:
                f = camp_attempt / name
                if f.is_file():
                    out.append((f, "runs.attempt_result", f.stat().st_size))
        for bundle in run.glob("research/campaign_*/bundles/*"):
            if not bundle.is_dir():
                continue
            for name in RUN_DROP_NAMES_BUNDLE:
                f = bundle / name
                if f.is_file():
                    out.append((f, "runs.bundle_bulk", f.stat().st_size))
        if idx >= evidence_keep:
            for ev in run.glob("research/campaign_*/evidence.sqlite"):
                if ev.is_file():
                    out.append((ev, "runs.stale_evidence_sqlite", ev.stat().st_size))
    return out


def collect_qlib() -> list[tuple[Path, str, int]]:
    out: list[tuple[Path, str, int]] = []
    if not QLIB.exists():
        return out
    for p in QLIB.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(QLIB).as_posix()
        if rel.startswith(("scores/", "receipts/", "signals/")):
            continue
        if any(part.startswith(QLIB_DROP_PATTERNS) for part in p.parts[len(QLIB.parts):]):
            out.append((p, "qlib.panel_cache", p.stat().st_size))
    return out


def collect_reports(age_days: int) -> list[tuple[Path, str, int]]:
    out: list[tuple[Path, str, int]] = []
    if not REPORTS.exists():
        return out
    cutoff = time.time() - age_days * 86400
    for camp in REPORTS.iterdir():
        if not camp.is_dir() or not camp.name.startswith("fuxi_"):
            continue
        try:
            if camp.stat().st_mtime > cutoff:
                continue
        except OSError:
            continue
        for p in camp.rglob("*"):
            if not p.is_file():
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size < REPORT_HEAVY_MIN:
                continue
            if p.suffix.lower() not in REPORT_HEAVY_SUFFIX:
                continue
            if REPORT_KEEP_RE.search(p.name):
                continue
            out.append((p, f"reports.old_campaign_bulk(>{age_days}d)", st.st_size))
    return out


def collect_temp() -> list[tuple[Path, str, int]]:
    out: list[tuple[Path, str, int]] = []
    if TESTS_SCRATCH.exists():
        for p in TESTS_SCRATCH.rglob("*"):
            if p.is_file():
                out.append((p, "temp.tests_scratch", p.stat().st_size))
    cutoff = time.time() - 3 * 86400
    if TMP.exists():
        for p in TMP.rglob("*"):
            if p.is_file():
                try:
                    if p.stat().st_mtime < cutoff:
                        out.append((p, "temp.tmp_dir", p.stat().st_size))
                except OSError:
                    continue
    for p in ROOT.rglob("__pycache__"):
        if not p.is_dir() or is_protected(p):
            continue
        for f in p.rglob("*"):
            if f.is_file():
                out.append((f, "temp.pycache", f.stat().st_size))
    return out


def collect(tiers: list[str], keep: int, evidence_keep: int, age_days: int) -> list[tuple[Path, str, int]]:
    items: list[tuple[Path, str, int]] = []
    if "runs" in tiers:
        items += collect_runs(keep, evidence_keep)
    if "qlib" in tiers:
        items += collect_qlib()
    if "reports" in tiers:
        items += collect_reports(age_days)
    if "temp" in tiers:
        items += collect_temp()
    # de-duplicate and filter protected paths
    seen: set[Path] = set()
    out: list[tuple[Path, str, int]] = []
    for p, reason, size in items:
        if p in seen:
            continue
        seen.add(p)
        if is_protected(p):
            continue
        out.append((p, reason, size))
    return out


def free_bytes() -> int:
    return shutil.disk_usage(ROOT).free


def main() -> int:
    ap = argparse.ArgumentParser(description="Fuxi retention (dry-run by default)")
    ap.add_argument("--apply", action="store_true", help="actually delete (default: dry-run)")
    ap.add_argument("--tier", default="all", choices=["all", "runs", "qlib", "reports", "temp"])
    ap.add_argument("--runs-keep", type=int, default=3)
    ap.add_argument("--evidence-keep", type=int, default=2)
    ap.add_argument("--report-age-days", type=int, default=7)
    ap.add_argument("--max-runs", type=int, default=0, help="limit run pruning to newest N old runs (0=all)")
    args = ap.parse_args()

    mode = os.environ.get("FUXI_RETENTION_MODE", "").strip().lower()
    if mode == "off":
        print("[retention] FUXI_RETENTION_MODE=off -> skip")
        return 0
    report_only = mode == "report"

    tiers = ["runs", "qlib", "reports", "temp"] if args.tier == "all" else [args.tier]
    items = collect(tiers, args.runs_keep, args.evidence_keep, args.report_age_days)
    if args.max_runs and "runs" in tiers:
        # keep only the newest `max_runs` run directories' worth of run-tier items
        dirs = run_dirs()[args.runs_keep:args.runs_keep + args.max_runs]
        allowed = {str(d) for d in dirs}
        items = [it for it in items if it[1].startswith("runs.") is False and it[1] not in ("runs.attempt_result", "runs.bundle_bulk", "runs.stale_evidence_sqlite") or any(str(it[0]).startswith(a + os.sep) for a in allowed)]

    total = sum(s for _, _, s in items)
    by_reason: dict[str, list[int]] = {}
    for _, reason, size in items:
        agg = by_reason.setdefault(reason, [0, 0])
        agg[0] += 1
        agg[1] += size

    free_before = free_bytes()
    print(f"[retention] mode={'apply' if args.apply and not report_only else 'dry-run'} tiers={tiers} "
          f"files={len(items)} reclaim={total/2**30:.2f} GiB free_before={free_before/2**30:.2f} GiB")
    for reason, (count, size) in sorted(by_reason.items(), key=lambda kv: -kv[1][1]):
        print(f"  {reason:36s} files={count:7d} size={size/2**30:9.2f} GiB")

    deleted: list[dict] = []
    failed: list[dict] = []
    if args.apply and not report_only:
        for p, reason, size in items:
            try:
                p.unlink()
                deleted.append({"path": str(p), "bytes": size, "rule": reason})
            except OSError as exc:  # noqa: BLE001
                failed.append({"path": str(p), "error": str(exc)})
        # remove empty dirs left behind
        for p in (TESTS_SCRATCH, TMP):
            if p.exists():
                for d in sorted(p.rglob("*"), key=lambda q: len(q.parts), reverse=True):
                    if d.is_dir():
                        try:
                            d.rmdir()
                        except OSError:
                            pass

    freed = sum(d["bytes"] for d in deleted)
    free_after = free_bytes()
    log = {
        "applied_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "apply" if args.apply and not report_only else "dry-run",
        "tiers": tiers,
        "runs_keep": args.runs_keep,
        "evidence_keep": args.evidence_keep,
        "report_age_days": args.report_age_days,
        "candidate_files": len(items),
        "candidate_bytes": total,
        "freed_bytes": freed,
        "deleted": deleted,
        "failed": failed,
        "free_before": free_before,
        "free_after": free_after,
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"fuxi_retention_log_{datetime.now():%Y%m%d}_{'_'.join(tiers)}.json"
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[retention] deleted={len(deleted)} failed={len(failed)} freed={freed/2**30:.2f} GiB "
          f"free_after={free_after/2**30:.2f} GiB log={log_path}")
    if free_after < 20 * 2**30:
        print("[retention][WARN] free space still < 20 GiB")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
