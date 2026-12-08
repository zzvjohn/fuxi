"""Canonical final JQ admission (2026-10-19, per-horizon 2026-10-26).

Why this exists: ``jq_candidate_allowed`` is produced while the campaign runs,
against a pool that grows in *settle order*. E2 is a greedy redundancy gate, so
the same factor can pass or fail depending on which peers were admitted before
it. The delivery pipeline re-evaluated in IC-descending order and produced a
different count (7 flagged vs 4 deliverable), which is confusing and makes the
daily report disagree with the bundles.

This module defines one deterministic rule used by both sides:

    sort every E0–E4-pass candidate by mean rank IC descending (ties by
    candidate_id), then greedily re-run the E2 pool gate against the accepted
    pool. Only the accepted members are deliverable JQ candidates.

The campaign records the result as a ``final_admission`` fact and reports it as
``jq_candidate_count``; the provisional settle-order flag is preserved separately
as ``jq_candidate_count_provisional``.

Per-horizon (A3, 2026-10-26): when ``labels_by_horizon`` is supplied, candidates
are bucketed by their ``preferred_horizon`` and the E2 residual_rank_ic is
computed against the corresponding horizon's labels. A cross-horizon candidate
never reuses another horizon's labels. When ``labels_by_horizon`` is ``None`` the
original single-horizon (h=5) path runs unchanged — this is the off-path
bit-identical behaviour.

Delivered-JQ bypass (2026-11-14, user approved): E2 only ever compares against
the current campaign's accepted pool, so an identical AST (same content-addressed
``candidate_id``) can be re-admitted and re-delivered every day. The optional
bypass reads the read-only "already delivered / already returned" list
(``deliverables/jq_standalone_*``, ``deliverables/jq_live_*``,
``data/jq_logs/<date>/``) and, in ``enforce`` mode, marks a repeat
``accepted=False`` with ``reason_code="delivered_jq_repeat"`` and keeps it out of
the pool. ``shadow`` only annotates, ``off`` restores the old behaviour
(default ``enforce``; switch ``FUXI_E2_DELIVERED_BYPASS``).

Delivered-index key tightening (2026-11-17, user approved): the third key tier used
to be ``cid[:10]`` (``factor_`` + only 3 hex), which collided with *other* factors'
16-hex short ids (``factor_22d567db...`` was falsely blocked by the 2026-11-04
``factor_22d56e7375f248de`` delivery). Keys are now full id / ``[:26]`` (19 hex) /
``[:23]`` (16 hex), and the live-file-name fallback requires >=16 hex.
"""
import json
import os
import re
from pathlib import Path

from .contracts import digest
from .dsl import evaluate_ast
from .research_evaluation import pool_redundancy

RULE = "ic_desc_greedy_v1"
RULE_PER_HORIZON = "ic_desc_greedy_per_horizon_v1"

# ---------------------------------------------------------------------------
# 2026-11-14（用户批准）：E2 准入端「已交付/已回传 JQ 清单」旁路。
#
# 动机：E2 的 pool 只含**本次 campaign** 已 accepted 的成员，没有跨日/跨 run
# 参考，于是同一 AST（candidate_id 是内容哈希）每天重新通过 E2 并重复产出
# standalone/live。本旁路把「历史上已交付（deliverables/jq_standalone_*、
# deliverables/jq_live_*）」与「已回传（data/jq_logs/<date>/）」的候选作为
# 只读清单；命中者在 enforce 下不再作为新的可交付 JQ 候选（reason_code
# delivered_jq_repeat），shadow 下只记录不改变裁决，off 完全关闭（旧行为）。
#
# 开关：FUXI_E2_DELIVERED_BYPASS = enforce（默认）| shadow | off
# 只读：不改任何交付物、不改 data/jq_logs、不改冻结输入。
# ---------------------------------------------------------------------------
DELIVERED_ENV = "FUXI_E2_DELIVERED_BYPASS"
DELIVERED_MODES = ("off", "shadow", "enforce")
DELIVERED_DEFAULT = "enforce"
_ROOT = Path(__file__).resolve().parents[1]
_CID_RE = re.compile(r"factor_([0-9a-f]{10,64})")
_JQ_LOG_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_INDEX_CACHE = {}


def delivered_bypass_mode() -> str:
    """读开关；未设置或未知值 → enforce（保守：重复不再交付）。"""
    raw = str(os.environ.get(DELIVERED_ENV, "") or "").strip().lower()
    if raw in ("off", "0", "false", "no", "legacy"):
        return "off"
    if raw == "shadow":
        return "shadow"
    return DELIVERED_DEFAULT


def _cid_keys(cid) -> list:
    """已交付清单的匹配键（2026-11-17 用户批准收紧）。

    原实现第三档是 ``cid[:10]``（只有 ``factor_`` + 3 hex），与**其他**因子的
    16-hex 短 id 极易碰撞：2026-11-16 的 ``factor_22d567db...`` 就是被 2026-11-04
    交付的 ``factor_22d56e7375f248de`` 误拦的（``_cid_keys`` 的 ``factor_22d``
    与短 id 的前 10 字符相同）。现在只保留 全 id / [:26]（19 hex）/ [:23]
    （16 hex）三档，最短前缀 16 hex，哈希空间足够避免跨因子误命中。
    """
    cid = str(cid or "")
    if not cid:
        return []
    keys = [cid]
    if len(cid) > 26:
        keys.append(cid[:26])
    if len(cid) > 23:
        keys.append(cid[:23])
    return keys


def _register(index, cid, info) -> None:
    for key in _cid_keys(cid):
        index.setdefault(key, info)


def _jq_log_reading(item, batch, source):
    if not isinstance(item, dict):
        return None
    cid = item.get("factor_id") or item.get("candidate_id") or ""
    if not isinstance(cid, str) or not cid.startswith("factor_"):
        return None
    verdict = item.get("verdict")
    total = item.get("total")
    if verdict is None and total is None:
        return None  # 无裁决/无收益读数：不算已回传证据
    return {
        "kind": "jq_return",
        "batch": batch,
        "verdict": verdict,
        "total_pct": total,
        "source": str(source),
    }


def delivered_jq_index(root=None, refresh=False) -> dict:
    """已交付/已回传 JQ 清单（只读扫描，模块级缓存）。key = cid / cid[:26] / cid[:23]。"""
    root_path = Path(root) if root else _ROOT
    cache_key = str(root_path)
    if not refresh and cache_key in _INDEX_CACHE:
        return _INDEX_CACHE[cache_key]
    index = {}

    logs = root_path / "data" / "jq_logs"
    if logs.is_dir():
        for batch_dir in sorted(logs.iterdir()):
            if not batch_dir.is_dir() or not _JQ_LOG_DIR_RE.match(batch_dir.name):
                continue
            batch = batch_dir.name
            parsed = batch_dir / "_parsed.json"
            if parsed.is_file():
                try:
                    data = json.loads(parsed.read_text(encoding="utf-8"))
                except Exception:
                    data = {}
                if isinstance(data, dict):
                    for item in data.values():
                        info = _jq_log_reading(item, batch, parsed)
                        if info:
                            _register(index, (item or {}).get("factor_id") or (item or {}).get("candidate_id"), info)
            manifest = batch_dir / "_manifest.json"
            if manifest.is_file():
                try:
                    data = json.loads(manifest.read_text(encoding="utf-8"))
                except Exception:
                    data = {}
                if isinstance(data, dict):
                    for item in data.get("items") or []:
                        if not isinstance(item, dict):
                            continue
                        reading = item.get("parsed") if isinstance(item.get("parsed"), dict) else item
                        info = _jq_log_reading(reading, batch, manifest)
                        if info:
                            _register(index, reading.get("factor_id") or reading.get("candidate_id"), info)

    deliverables = root_path / "deliverables"
    if deliverables.is_dir():
        for d in sorted(deliverables.iterdir()):
            if not d.is_dir() or "_selftest" in d.name:
                continue
            if d.name.startswith("jq_standalone_"):
                batch = d.name[len("jq_standalone_"):]
                for f in sorted(d.glob("*.py")):
                    m = _CID_RE.search(f.name)
                    if m:
                        _register(index, "factor_" + m.group(1),
                                  {"kind": "delivered_standalone", "batch": batch,
                                   "verdict": None, "source": str(f)})
            elif d.name.startswith("jq_live_"):
                batch = d.name[len("jq_live_"):]
                for f in sorted(d.glob("*.py")):
                    head = ""
                    try:
                        head = f.read_text(encoding="utf-8", errors="replace")[:4000]
                    except Exception:
                        pass
                    # live 脚本头部是 `# factor_id: factor_<hex>`（名称里只有 3 位短前缀，
                    # 不能只靠文件名），因此按 factor_id → id= → 文件名三级回退。
                    cid = None
                    m = (re.search(r"factor_id[:=]\s*(factor_[0-9a-f]{10,64})", head)
                         or re.search(r"id=(factor_[0-9a-f]{10,64})", head))
                    if m:
                        cid = m.group(1)
                    else:
                        m = _CID_RE.search(f.name)
                        # 2026-11-17：文件名回退要求 >=16 hex，避免 10-hex 短前缀
                        # 与其他因子的 16-hex 短 id 前缀碰撞。
                        if m and len(m.group(1)) >= 16:
                            cid = "factor_" + m.group(1)
                    if cid:
                        _register(index, cid,
                                  {"kind": "delivered_live", "batch": batch,
                                   "verdict": None, "source": str(f)})

    _INDEX_CACHE[cache_key] = index
    return index


def _delivered_hit(index, cid):
    if not index or not cid:
        return None
    for key in (cid, cid[:26], cid[:23]):
        hit = index.get(key)
        if hit:
            return hit
    return None


def _apply_delivered(cid, accepted, reason_code, index, mode, counters):
    """返回 (accepted, reason_code, extra_fields)；off 时原样返回。"""
    if mode == "off":
        return accepted, reason_code, {}
    hit = _delivered_hit(index, cid)
    if not hit:
        return accepted, reason_code, {}
    extra = {"delivered_repeat": hit}
    if mode == "enforce":
        counters["blocked_count"] += 1
        return False, "delivered_jq_repeat", extra
    counters["shadow_would_block_count"] += 1
    extra["delivered_bypass"] = "shadow_would_block"
    return accepted, reason_code, extra



def canonical_final_admission(results, candidates_all, snapshot, labels, clock, request,
                              *, score_fn=None, top_n=None, labels_by_horizon=None,
                              delivered_index=None, delivered_mode=None):
    eligible = [r for r in results
                if r.get("jq_candidate_allowed") and r.get("candidate_id") in candidates_all]
    eligible.sort(key=lambda r: (-(r.get("mean_rank_ic") if r.get("mean_rank_ic") is not None else -9.0),
                                 r["candidate_id"]))
    start, end = request["research_start"], request["research_end"]
    # 2026-11-14: 已交付/已回传 JQ 清单旁路（见文件顶部说明）。
    mode = delivered_mode or delivered_bypass_mode()
    if mode == "off":
        index = {}
    elif delivered_index is not None:
        index = delivered_index
    else:
        index = delivered_jq_index()
    counters = {"blocked_count": 0, "shadow_would_block_count": 0}
    if labels_by_horizon is None:
        # Original single-horizon path: one h=5 labels, one shared pool.
        rule = RULE
        pool = []
        members = []
        for row in eligible:
            cid = row["candidate_id"]
            ast = candidates_all[cid]["canonical_ast"]
            scores = (score_fn or evaluate_ast)(ast, snapshot)
            verdict = pool_redundancy(scores, pool, snapshot, labels, clock, start, end, request)
            accepted = verdict.get("decision") == "pass"
            accepted, reason_code, extra = _apply_delivered(
                cid, accepted, verdict.get("reason_code"), index, mode, counters)
            member = {
                "candidate_id": cid,
                "mean_rank_ic": row.get("mean_rank_ic"),
                "accepted": accepted,
                "reason_code": reason_code,
                "max_corr": verdict.get("max_corr"),
                "redundant_with": verdict.get("redundant_with"),
                "pool_size_before": len(pool),
            }
            member.update(extra)
            members.append(member)
            if accepted:
                pool.append({"candidate_id": cid, "scores": scores})
    else:
        # Per-horizon path: bucket by preferred_horizon, per-bucket labels/pool.
        rule = RULE_PER_HORIZON
        pools = {}
        members = []
        for row in eligible:
            cid = row["candidate_id"]
            h = row.get("preferred_horizon") or 5
            h_labels = labels_by_horizon.get(h, labels)
            ast = candidates_all[cid]["canonical_ast"]
            scores = (score_fn or evaluate_ast)(ast, snapshot)
            pool = pools.get(h, [])
            verdict = pool_redundancy(scores, pool, snapshot, h_labels, clock, start, end, request)
            accepted = verdict.get("decision") == "pass"
            accepted, reason_code, extra = _apply_delivered(
                cid, accepted, verdict.get("reason_code"), index, mode, counters)
            member = {
                "candidate_id": cid,
                "mean_rank_ic": row.get("mean_rank_ic"),
                "preferred_horizon": h,
                "accepted": accepted,
                "reason_code": reason_code,
                "max_corr": verdict.get("max_corr"),
                "redundant_with": verdict.get("redundant_with"),
                "pool_size_before": len(pool),
            }
            member.update(extra)
            members.append(member)
            if accepted:
                pool.append({"candidate_id": cid, "scores": scores})
                pools[h] = pool
    return {
        "schema_version": "fuxi.final_admission.1",
        "rule": rule,
        "eligible_count": len(eligible),
        "accepted_count": sum(1 for m in members if m["accepted"]),
        "members": members,
        "accepted_ids": [m["candidate_id"] for m in members if m["accepted"]],
        "delivered_bypass": {
            "mode": mode,
            "index_size": len(index),
            "blocked_count": counters["blocked_count"],
            "shadow_would_block_count": counters["shadow_would_block_count"],
        },
        "rule_hash": digest({"rule": rule, "members": members}),
    }
