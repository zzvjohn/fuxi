# -*- coding: utf-8 -*-
"""把一轮（或多轮）fuxi run 中所有 JQ 准入候选编译为「现场计算型」JQ standalone。

背景（2026-11-08 用户指令）：`deliverables/jq_standalone_*` 里的冻结回放型脚本只在
E1–E4 研究窗口（2024-01-30 起）有冻结决策，拿去聚宽跑 2021–2026 时 2021–2023
必然空仓。冻结回放只用于 parity 验收；任何上传/多年回测必须使用本脚本产出的
现场计算型（全窗口按偏好 horizon 调仓、现场算因子，不依赖 FROZEN 决策）。

用法：
  python scripts/gen_jq_live_from_run.py --run unified_<id> [--run unified_<id2> ...]
      [--out deliverables/jq_live_YYYYMMDD] [--window-start 2021-01-01]
      [--window-end 2026-09-30] [--labels labels.json]

只读 bundle，只写 --out 目录（脚本 + _manifest.json）。--labels 为可选 JSON：
{candidate_id: label}，缺省从 canonical_ast 推导。

2026-11-15 用户批准修复：AST 渲染标签可达 200+ 字符，直接拼进文件名会超过 Windows
单组件 255 字符上限（2026-11-15 两次候选因此生成失败）。现在统一经 `safe_label()`
截断到 100 字符、剔除 Windows 非法字符后再拼文件名，完整标签保留在 manifest 的
`label_full` 字段（候选全 id 仍在文件名与 manifest 中）。
生成后做静态验收（编译/窗口/调仓门控/无 FROZEN/无 2024 门限/top_n/horizon），
任一失败 exit 1，不静默跳过。
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import py_compile
import sys
import re
import tempfile
from pathlib import Path

ROOT = Path(r"e:/quant")
RUNS = ROOT / "data" / "fuxi_unified" / "runs"
sys.path.insert(0, str(ROOT / "research" / "factor_alchemy"))
from jq_ast_live import generate  # noqa: E402


def label_from_ast(ast):
    """由 canonical_ast 生成稳定、可读的短标签（与历史命名习惯一致）。"""
    if not isinstance(ast, dict):
        return "ast"
    op = ast.get("op")
    if op == "field":
        return str(ast.get("field", "?"))
    if op in ("rank", "neg", "log", "abs", "sign"):
        return "%s_%s" % (op, label_from_ast(ast["args"][0]))
    if op in ("std", "mean", "sum", "min", "max", "ts_rank", "delta", "ret", "scale"):
        return "%s%s_%s" % (op, ast.get("window", ""), label_from_ast(ast["args"][0]))
    if op in ("div", "add", "sub", "mul", "gt", "lt", "ge", "le", "where"):
        return "%s_%s_%s" % (op, label_from_ast(ast["args"][0]), label_from_ast(ast["args"][1]))
    return str(op or "ast")


_LABEL_MAX = 100
_BAD_CHARS = re.compile(r'[\\/:*?"<>|\s]+')


def safe_label(label, limit=_LABEL_MAX):
    """把标签压成可安全拼进文件名的短串（Windows 单组件 ≤255）。

    2026-11-15：AST 标签可达 200+ 字符，必须截断；完整标签另存 manifest.label_full。
    """
    s = _BAD_CHARS.sub("_", str(label or "ast")).strip("_")
    if not s:
        s = "ast"
    return s[:limit]


def campaign_bundles(run_arg):
    run = Path(run_arg)
    if not run.is_absolute():
        run = RUNS / run_arg
    if not run.is_dir():
        raise SystemExit("run 不存在: %s" % run)
    camps = sorted(p for p in (run / "research").glob("campaign_*") if p.is_dir())
    if not camps:
        raise SystemExit("run 内无 research/campaign_*: %s" % run)
    camp = camps[-1]
    bundles = camp / "bundles"
    if not bundles.is_dir():
        raise SystemExit("campaign 内无 bundles: %s" % camp)
    return run.name, camp.name, bundles


def collect_items(runs, labels, window, out_dir):
    items = []
    for run_arg in runs:
        run_id, camp_id, bundles = campaign_bundles(run_arg)
        for b in sorted(p for p in bundles.iterdir() if p.is_dir()):
            try:
                adm = json.loads((b / "admission.json").read_text(encoding="utf-8"))
            except FileNotFoundError:
                continue
            if not adm.get("jq_candidate_allowed"):
                continue
            cand = json.loads((b / "candidate.json").read_text(encoding="utf-8"))
            ir = json.loads((b / "strategy_ir.json").read_text(encoding="utf-8"))
            strategy = ir["strategy"]
            cid = cand["candidate_id"]
            ast = cand["canonical_ast"]
            top_n = int(strategy.get("top_n") or 6)
            horizon = int(strategy.get("rebalance_sessions") or 5)
            label_full = labels.get(cid) or label_from_ast(ast)
            label = safe_label(label_full)
            out_path = out_dir / ("jq_live_%s_%s.py" % (label, cid[:10]))
            if len(out_path.name) > 240:
                raise SystemExit("文件名过长（%d 字符）：%s" % (len(out_path.name), out_path.name))
            generate(ast, cid, label, str(out_path), top_n=top_n,
                     window=(window[0], window[1]), tier=None, horizon=horizon)
            text = out_path.read_text(encoding="utf-8")
            checks = validate_live(text, cid, window, top_n, horizon, out_path)
            failed = [n for n, ok in checks.items() if not ok]
            items.append({
                "run_id": run_id,
                "campaign_id": camp_id,
                "bundle": b.name,
                "candidate_id": cid,
                "label": label,
                "label_full": label_full,
                "label_truncated": label != label_full,
                "canonical_ast": ast,
                "top_n": top_n,
                "preferred_horizon": horizon,
                "file": out_path.name,
                "abs_path": str(out_path),
                "bytes": out_path.stat().st_size,
                "script_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
                "checks": checks,
                "failures": failed,
            })
    return items


def validate_live(text, cid, window, top_n, horizon, out_path):
    """静态验收：现场计算型必须全窗口可交易，且不得残留快照窗口门控。"""
    checks = {}
    checks["utf8_ok"] = True  # read_text 已成功
    checks["py_compile"] = True
    try:
        with tempfile.TemporaryDirectory() as td:
            py_compile.compile(str(out_path), cfile=str(Path(td) / "x.pyc"), doraise=True)
    except Exception:
        checks["py_compile"] = False
    checks["window_start"] = ('WINDOW_START = "%s"' % window[0]) in text
    checks["window_end"] = ('WINDOW_END = "%s"' % window[1]) in text
    checks["run_daily_rebalance"] = "run_daily(maybe_rebalance" in text
    checks["day_count_schedule"] = "g.day_cnt" in text
    checks["top_n"] = ("TOP_N = %d" % top_n) in text
    checks["hold_days"] = ("HOLD_DAYS = %d" % horizon) in text
    checks["no_frozen_plan"] = "FROZEN" not in text
    checks["no_snapshot_gate"] = "2024-01-30" not in text
    checks["ic_inline_block"] = ("FUXI_FACTOR_IC" in text and "rank_ic_mean" in text)
    # 只拦「成员列表 + 三位数以上切片」这种代码序截断；`universe[:3]` 之类日志截断放行。
    bad_slice = None
    for m in re.finditer(r"(?:code_list|stocks|instruments|universe)\s*\[\s*:\s*(\d+)\s*\]", text):
        if int(m.group(1)) > 256:
            bad_slice = m.group(0)
            break
    checks["no_code_truncation"] = bad_slice is None
    checks["factor_id"] = cid in text
    return checks


def write_manifest(out_dir, items, window):
    manifest = {
        "generated_at": _dt.date.today().isoformat(),
        "kind": "jq_live_full_window",
        "compiler": "research/factor_alchemy/jq_ast_live.py",
        "window": [window[0], window[1]],
        "pool": "fullmarket universe_filter 四层口径，无代码序截断",
        "rule": "冻结回放 standalone 仅用于 parity；任何多年回测/上传使用本目录 live 版本",
        "items": items,
    }
    mp = out_dir / "_manifest.json"
    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return mp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--window-start", default="2021-01-01")
    ap.add_argument("--window-end", default="2026-09-30")
    ap.add_argument("--labels", default="")
    args = ap.parse_args(argv)

    window = (args.window_start, args.window_end)
    out_dir = Path(args.out) if args.out else ROOT / "deliverables" / ("jq_live_" + _dt.date.today().strftime("%Y%m%d"))
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = {}
    if args.labels:
        labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))

    items = collect_items(args.run, labels, window, out_dir)
    if not items:
        raise SystemExit("没有 jq_candidate_allowed 候选可编译")
    mp = write_manifest(out_dir, items, window)

    bad = [it for it in items if it["failures"]]
    for it in items:
        print("%-70s top_n=%d h=%-2d %6dB sha=%s%s" % (
            it["file"], it["top_n"], it["preferred_horizon"], it["bytes"],
            it["script_sha256"][:16], "" if not it["failures"] else "  FAIL:" + ",".join(it["failures"])))
    print("manifest:", mp)
    if bad:
        print("FAILED %d/%d" % (len(bad), len(items)))
        return 1
    print("OK %d 个 live JQ（全窗口 %s..%s）" % (len(items), window[0], window[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
