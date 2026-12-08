"""
Experience Memory — FactorMiner 经验记忆库 (v2: F/E/R 操作符 + 结构化 P_succ/P_fail)

记录每次因子发现尝试，支持相似历史检索，在生成新因子前提供经验上下文。

设计 (v2 增强, 对标 FactorMiner Section 3.3):
  1. 每次 FRI 评估后自动记录
  2. 按范式/结果/标签/FRI画像检索相似历史
  3. 生成 LLM 经验上下文（用于 AlphaAgent 生成因子时注入）
  4. 自动提取模式（toxic/success 模式检测）
  5. F/E/R 操作符: Formation(从轨迹提取) / Evolution(合并冗余) / Retrieval(上下文检索)
  6. 结构化 P_succ (成功因子模板) 和 P_fail (禁止区域) — FactorMiner 核心

文件: data/experience_memory.json

用法:
    from research.factor_alchemy.experience_memory import ExperienceMemory

    mem = ExperienceMemory()
    mem.record(factor_name="test", formula="...", fri=0.7, outcome="PASS")
    
    # F/E/R 操作符
    mem.form(trajectory)       # F: 从轨迹提取经验
    mem.evolve()               # E: 合并冗余/淘汰低效用
    priors = mem.retrieve(library_context, k=5)  # R: 检索相关 priors
    
    # LLM 上下文
    context = mem.get_llm_context(paradigm="动量")
    # → "过去动量因子尝试 12 次, 成功 8 次, 典型ICIR 0.45..."
    
    # P_succ / P_fail 结构化记忆
    template = mem.get_success_templates(paradigm="流动性")  # 成功因子模板
    forbidden = mem.get_forbidden_regions()                  # 禁止方向
"""

import json
import os
import re
import hashlib
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict

try:  # 同目录导入；独立运行本文件时退化为相对导入
    from feedback_evidence import (
        CONTRADICTORY as _FE_CONTRADICTORY,
        HARD as _FE_HARD,
        SOFT as _FE_SOFT,
        classify_motif_rules as _fe_classify,
        fri_score_for_consumption as _fe_fri_score,
        fri_evidence_status as _fe_fri_status,
        gate_enabled as _fe_gate_enabled,
        zero_failure_upper_bound as _fe_zero_failure_upper_bound,
    )
except ImportError:  # pragma: no cover - package-style import
    from .feedback_evidence import (  # type: ignore
        CONTRADICTORY as _FE_CONTRADICTORY,
        HARD as _FE_HARD,
        SOFT as _FE_SOFT,
        classify_motif_rules as _fe_classify,
        fri_score_for_consumption as _fe_fri_score,
        fri_evidence_status as _fe_fri_status,
        gate_enabled as _fe_gate_enabled,
        zero_failure_upper_bound as _fe_zero_failure_upper_bound,
    )


# ── 默认路径 ──────────────────────────────────────────────
MEMORY_PATH = Path(__file__).parent.parent.parent / "data" / "experience_memory.json"


# ── v0.8: 模板验证等级排序权重 (retrieve 主键) ──────────
VERIFICATION_RANK = {
    "jq_single": 3,     # 单因子 JQ 验证通过
    "jq_composite": 2,  # 仅组合级 JQ 验证
    "s5_passed": 1,     # 通过 S1-S5 本地校验, 未 JQ
    "stage2_only": 0,   # 仅 Stage2 快筛
}


# ── P0/P1/P2 (2026-11-05): 负面记忆证据治理 ──────────────
# 《Semantic Drift and Consumption Consistency of Negative Evidence》结论落地:
#   P0  失败分型 (execution/data/config/economic) + 独立实验去重 + 统计门槛
#   P1  provenance 块 (experiment: config_hash/data_snapshot/code_version)
#   P2  复审闭环: 冷却到期自动降级 + has_pending_review + resolve_review 翻案
# 开关纪律: 默认 enforce (2026-11-05 翻默认, A/B 见日志); 显式 =shadow 旧口径 / =off 完全关闭。
DIRECTION_GATE_ENV = "FUXI_DIRECTION_EVIDENCE_GATE"  # enforce | shadow | off
REVIEW_COOLDOWN_DAYS = 30        # hard 禁令复审冷却期(天) — 政策参数, 非估计量
HARD_BAR = 0.25                  # 25% 失败率门槛 (与 feedback_evidence.BOUND_FOR_DEFAULT_BAR 一致)
HARD_MIN_N = 11                  # min_samples_for_bound(0.25): 0 成功排除 >25% 需要 n≥11

FAILURE_TYPES = ("execution", "data", "config", "cost", "economic", "unknown")

# 2026-11-17（用户批准）：判定 execution 前先剥离「否定/零笔」执行句式。
# 反例：D+ 根因文本「…委托失败 **0 笔**」曾命中 _EXECUTION_PAT 的「委托」，
# 把纯组合/成本失败（如 2026-11-16 的 537cd333，-61.82%、0 笔委托失败）误分
# 成 execution 并进修复队列（成本/经济证据反而被掩盖）。零笔失败不构成执行
# 机械失败证据。
_NEGATED_EXEC_PAT = re.compile(
    r"(?:委托|下单|订单|成交|撮合)[^。；;\n]{0,8}?(?:失败|错误|异常|拒绝|报错)"
    r"\s*(?:为|是|=|:|：)?\s*(?<![\d])(?:0|零|zero)\s*(?:笔|次|个|条)?"
    r"|(?<![\d])(?:0|零|zero)\s*(?:笔|次|个|条)?\s*(?:委托|下单|订单|成交|撮合)[^。；;\n]{0,8}?"
    r"(?:失败|错误|异常|拒绝|报错)"
    r"|(?:无|没有|零|无任何)\s*(?:委托|下单|订单|成交)[^。；;\n]{0,6}?(?:失败|错误|异常|拒绝)"
    r"|(?:委托|下单|订单|成交)[^。；;\n]{0,6}?(?:失败|错误|异常|拒绝)"
    r"\s*(?:为|是|=|:|：)?\s*(?:无|没有|零)",
    re.IGNORECASE)

# 分型关键词 (root_cause 为空时回退 description/hypothesis 文本)
_EXECUTION_PAT = re.compile(
    r"下单|订单|委托|成交|限价|执行|order|execution|"
    r"停牌|复牌|买不进|卖不出|撮合", re.IGNORECASE)
# 成本/换手类分型 (2026-11-12 用户批准): 高换手 × 交易成本拖累 ≠ 因子经济失效,
# 单独分型进修复队列, 避免被 execution / economic 误吞。
_COST_PAT = re.compile(
    r"换手|turnover|成本|cost|滑点|slippage|佣金|commission|印花|\b税\b|冲击|摩擦|capacity|拖累",
    re.IGNORECASE)
_DATA_PAT = re.compile(
    r"数据|接口|api|缺失|missing|nan|回放|replay|快照|snapshot|字段|取数|"
    r"复权|未来函数|前视", re.IGNORECASE)
_CONFIG_PAT = re.compile(
    r"参数|配置|窗口|window|config|阈值|lookback|频率|frequency|调仓|rebalance",
    re.IGNORECASE)
_ECONOMIC_PAT = re.compile(
    r"\bic\b|icir|alpha|反转|动量|拥挤|crowding|风格|regime|收益|sharpe|回撤|"
    r"因子|失效|decay", re.IGNORECASE)


def direction_gate_mode() -> str:
    """P0/P1/P2 负面记忆证据门模式: enforce (默认, 2026-11-05 翻) | shadow | off。"""
    return os.environ.get(DIRECTION_GATE_ENV, "enforce").strip().lower()


def classify_failure_type(root_cause: str = "", description: str = "",
                          hypothesis: str = "") -> str:
    """失败分型 (P0): execution 机械失败绝不铸禁 (Voyager 范式: 失败不入库)。

    判定顺序: 成本 > 执行 > 数据 > 配置 > 经济; 全无信号 → unknown。
    root_cause 是 D+ 输入里的根因字段; 为空时回退 description/hypothesis 文本。
    2026-11-12 (用户批准): 新增 cost 分型 — 高换手 × 交易成本拖累属于口径/成本问题,
    既不是 execution 机械失败, 也不是 economic 因子失效, 单独进修复队列。
    2026-11-17 (用户批准): 先剥离「委托失败 0 笔 / 无委托失败 / 0 笔下单失败」等
    否定/零笔句式, 再做关键词匹配 —— 零笔失败不构成 execution 证据。
    """
    text = " ".join(str(x) for x in (root_cause, description, hypothesis))
    text = _NEGATED_EXEC_PAT.sub(" ", text)
    if _COST_PAT.search(text):
        return "cost"
    if _EXECUTION_PAT.search(text):
        return "execution"
    if _DATA_PAT.search(text):
        return "data"
    if _CONFIG_PAT.search(text):
        return "config"
    if _ECONOMIC_PAT.search(text):
        return "economic"
    return "unknown"


def _jq_num(f: Dict, *keys: str) -> Optional[float]:
    """从 JQ 反馈 dict 取数值 (兼容 '+61.89' / '61.89%' / 79.7 / 0.797 等写法)。"""
    for k in keys:
        v = f.get(k)
        if v is None:
            continue
        try:
            s = str(v).strip().replace("+", "").replace("%", "")
            x = float(s)
        except (TypeError, ValueError):
            continue
        if x == x:  # 排除 nan
            return x
    return None


JQ_DUAL_TRACK_GATE_ENV = "FUXI_JQ_DUAL_TRACK_GATE"


def jq_dual_track_mode() -> str:
    """JQ 双轨门控模式 (2026-11-12 用户批准固化为策略默认)。

    env `FUXI_JQ_DUAL_TRACK_GATE` = enforce(默认) | shadow | off
      - enforce: IC 轨 FAIL ⇒ 禁止自动入库(seed_injector)、禁止生成 success_template，
                 自动入库/成功模板/轨迹 outcome 必须 IC 轨与组合轨双 PASS；
      - shadow : 不改写入行为(仍按 legacy PnL-only)，只在拦截点打印反事实告警；
      - off    : 完全回退 2026-11-12 之前的 PnL-only 行为(仅回滚用)。
    翻默认可回滚: 设 off 即恢复旧行为, 无需改源码。

    A/B 证据 (2026-11-12): factor_974d5f80 IC 0.0195/ICIR 0.2298(IC 轨 FAIL) 但
    PnL +61.89%/Sharpe 0.45，被 PnL-only 判据写入 data/jq_validated_champions.json
    与 success_templates；隔离记录见 data/jq_quarantine_20261112.json，
    日报 reports/daily/2026-11-12_strategy_research.md §14.4/§14.6.7。
    """
    import os
    raw = os.environ.get(JQ_DUAL_TRACK_GATE_ENV, "enforce").strip().lower()
    if raw in ("off", "0", "false", "no", "legacy"):
        return "off"
    if raw == "shadow":
        return "shadow"
    # enforce(默认) / on / 1 / true / 未识别值 一律按 enforce (保守: 宁可拦住)
    return "enforce"


def _legacy_jq_pnl_passed(f: Dict) -> bool:
    """2026-11-12 之前的 legacy 判据: 只看组合轨 PnL (total > 50% 且 Sharpe > 0.4)。"""
    if not isinstance(f, dict):
        return False
    ret = _jq_num(f, "jq_return")
    sharpe = _jq_num(f, "jq_sharpe")
    return ret is not None and sharpe is not None and ret > 50.0 and sharpe > 0.4


def jq_dual_track_passed(f: Dict) -> bool:
    """JQ 双轨 PASS 判定 (2026-11-12 用户批准；门控由 FUXI_JQ_DUAL_TRACK_GATE 控制)。

    铁律: IC 轨 FAIL ⇒ 禁止自动入库 seed_injector、禁止生成 success_template;
    自动入库/成功模板必须 IC 轨与组合轨双 PASS。

    判定:
    1) 显式 verdict 优先 — factor 自带 jq_verdict (PASS/FAIL/MARGINAL/INVALID) 时以其为准;
    2) 无 verdict 时回退双轨阈值: IC 轨 ICIR ≥ 0.3 且 +IC 比例 ≥ 55%,
       组合轨 total > 50% 且 Sharpe > 0.4; 任一轨缺失视为不通过 (保守)。
    3) mode=off 回退 legacy PnL-only; mode=shadow 返回 legacy 但打印反事实拦截告警。
    """
    if not isinstance(f, dict):
        return False
    mode = jq_dual_track_mode()
    if mode == "off":
        return _legacy_jq_pnl_passed(f)

    verdict = str(f.get("jq_verdict") or f.get("verdict") or "").strip().upper()
    if verdict:
        dual = verdict == "PASS"
    else:
        icir = _jq_num(f, "jq_icir")
        plus = _jq_num(f, "jq_plus_ic_pct", "jq_pos_ic_ratio", "jq_ic_pos_ratio")
        ret = _jq_num(f, "jq_return")
        sharpe = _jq_num(f, "jq_sharpe")
        if icir is None or plus is None or ret is None or sharpe is None:
            dual = False
        else:
            if plus <= 1.0:  # 0.797 → 79.7
                plus *= 100.0
            ic_ok = icir >= 0.3 and plus >= 55.0
            pnl_ok = ret > 50.0 and sharpe > 0.4
            dual = bool(ic_ok and pnl_ok)

    if mode == "shadow":
        if not dual and _legacy_jq_pnl_passed(f):
            print("[FUXI_JQ_DUAL_TRACK_GATE=shadow] would block: %s (IC 轨未过但 PnL 达标)"
                  % (f.get("factor_name") or f.get("name") or "?"))
        return _legacy_jq_pnl_passed(f)
    return dual


def derive_experiment_hash(formula: str, jq_return: float, jq_sharpe: float,
                           experiment_block: Optional[Dict] = None) -> str:
    """独立实验指纹 (P0): 回放重复同 hash 不计数。

    - 有 experiment 块 (P1): sha256(config_hash|data_snapshot|code_version|归一化公式)
    - 无块 (老调用方): sha256(归一化公式|jq_return|jq_sharpe) — 内容派生退化:
      同公式同结果=同一实验(回放合并), 结果变化(修复/换窗后)=新实验。这正是
      论文 T2 层 "8 条 traj 回放重复" 的去重口径。
    """
    norm_formula = re.sub(r"\s+", "", str(formula or ""))
    if experiment_block:
        key = "|".join(str(experiment_block.get(k, ""))
                       for k in ("config_hash", "data_snapshot", "code_version"))
        payload = f"{key}|{norm_formula}"
    else:
        payload = f"{norm_formula}|{float(jq_return):.4f}|{float(jq_sharpe):.4f}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# ── P2 (2026-09-05): Memory 条目 engine 溯源 + 跨引擎消费降权 ──
# AQuA 审计 D3: 三引擎共享单 Memory, gp_breed 失败教训写进 motif forbid
# 会约束 llm/forge 生成 = 跨引擎知识污染。补丁: 规则带 engine 溯源,
# 消费侧同引擎权重 1.0 / 跨引擎权重 CROSS_ENGINE_WEIGHT (forbid 降为
# 软警告, prefer 降为低权重参考)。env FUXI_CROSS_ENGINE=shadow 回退全权重。
CROSS_ENGINE_WEIGHT = 0.50

ENGINE_ALIASES = {
    # 引擎归一: candidates 的 source 字段 → 规范引擎名
    "gp_breed": "gp_breed",
    "cross_breed": "gp_breed",      # GP 模板交叉育种 = gp_breed 引擎
    "gp_jq_validated": "gp_breed",  # GP 产物 JQ 自动入库
    "llm": "llm",
    "stage2_daily": "llm",          # Stage2 公式来自 LLM 翻译 (含外部来源转译)
    "factorforge": "forge",
    "forge": "forge",
    # 其余 (generated/memory_bridge/seed/external/...) → "" 未知, 全权重 legacy
}


def _norm_engine(source: str) -> str:
    """把候选 source 字段归一为规范引擎名; 未知 → '' (legacy 全权重)。"""
    if not source:
        return ""
    s = str(source).strip().lower()
    if s in ENGINE_ALIASES:
        return ENGINE_ALIASES[s]
    # 前缀匹配: 带日期/轮次后缀的变体 (stage2_daily_20260905/forge_round1 等)
    for prefix, eng in (("stage2_daily", "llm"), ("daily_factor_hypothesis", "llm"),
                        ("forge", "forge"), ("gp_breed", "gp_breed"),
                        ("cross_breed", "gp_breed"), ("llm", "llm")):
        if s.startswith(prefix):
            return eng
    return ""


def _cross_engine_enabled() -> bool:
    """env FUXI_CROSS_ENGINE: enforce(默认, 降权生效) | shadow(全权重, 回退)。"""
    import os
    return os.environ.get("FUXI_CROSS_ENGINE", "enforce").strip().lower() not in ("shadow", "off")


# ── 结构化数据类型 (v2 新增) ─────────────────────────────

@dataclass
class SuccessPattern:
    """成功因子模板 — 可复用为 LLM 生成约束的结构化知识
    
    对标 FactorMiner Table 4: Recommended mining directions from experience memory.
    """
    pattern_id: str
    description: str           # 如 "Higher Moment Regimes"
    typical_operators: List[str]  # 如 ["Skew", "Kurt", "IfElse"]
    typical_windows: List[int] = field(default_factory=lambda: [20, 60])
    applicable_regimes: List[str] = field(default_factory=list)
    success_rate: float = 0.0   # 该模板生成因子的通过率
    ic_range: Tuple[float, float] = (0.02, 0.08)  # 典型IC范围
    icir_range: Tuple[float, float] = (0.3, 0.8)
    sample_factor_ids: List[str] = field(default_factory=list)
    lessons: List[str] = field(default_factory=list)
    formula: str = ""            # v0.5: 模板对应的示例公式 (供 GP 育种)
    created_at: str = ""
    updated_at: str = ""
    occurrence_count: int = 0  # 因子库中出现次数
    jq_return: Optional[float] = None   # JQ回测收益%
    jq_sharpe: Optional[float] = None   # JQ回测Sharpe
    bridge_consumed: bool = False  # v0.6 P-020: 是否已通过 Memory Bridge 传递给 GP 育种
    # v0.8: 模板验证等级 — 决定该模板作为 GP 亲本/LLM 约束时的可信度权重
    #   jq_single     单因子 JQ 回测验证通过 (P-001 有单因子 IC/ICIR)
    #   jq_composite  仅组合级 JQ 验证 (如 AlphaAgent v3 六因子复合 +182.57%)
    #   s5_passed     通过 S1-S5 本地校验但未 JQ
    #   stage2_only   仅 Stage2 快筛 (ICIR>=0.3), 无 S5 无 JQ
    verification_level: str = "stage2_only"

    def to_dict(self) -> dict:
        return {
            "pattern_id": self.pattern_id,
            "description": self.description,
            "typical_operators": self.typical_operators,
            "typical_windows": self.typical_windows,
            "applicable_regimes": self.applicable_regimes,
            "success_rate": self.success_rate,
            "ic_range": list(self.ic_range),
            "icir_range": list(self.icir_range),
            "sample_factor_ids": self.sample_factor_ids,
            "lessons": self.lessons,
            "formula": self.formula,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "occurrence_count": self.occurrence_count,
            "jq_return": self.jq_return,
            "jq_sharpe": self.jq_sharpe,
            "bridge_consumed": self.bridge_consumed,  # v0.6 P-020
            "verification_level": self.verification_level,  # v0.8
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SuccessPattern":
        return cls(
            pattern_id=d.get("pattern_id", ""),
            description=d.get("description", ""),
            typical_operators=d.get("typical_operators", []),
            typical_windows=d.get("typical_windows", [20, 60]),
            applicable_regimes=d.get("applicable_regimes", []),
            success_rate=d.get("success_rate", 0.0),
            ic_range=tuple(d.get("ic_range", [0.02, 0.08])),
            icir_range=tuple(d.get("icir_range", [0.3, 0.8])),
            sample_factor_ids=d.get("sample_factor_ids", []),
            lessons=d.get("lessons", []),
            formula=d.get("formula", ""),
            created_at=d.get("created_at", ""),
            updated_at=d.get("updated_at", ""),
            occurrence_count=d.get("occurrence_count", 0),
            jq_return=d.get("jq_return"),
            jq_sharpe=d.get("jq_sharpe"),
            bridge_consumed=d.get("bridge_consumed", False),  # v0.6 P-020
            verification_level=d.get("verification_level", "stage2_only"),  # v0.8
        )


@dataclass
class ForbiddenDirection:
    """禁止方向 — 已验证无效的因子探索路径
    
    对标 FactorMiner Table 5: Forbidden mining directions (high correlation risk).
    """
    direction_id: str
    description: str           # 如 "VWAP Deviation variants"
    correlated_factors: List[str]  # 与哪些现有因子高相关
    correlation_threshold: float = 0.5
    prototype_expression: str = ""  # 典型失败表达式
    reason: str = ""            # "high_correlation" / "jq_failure" / "local_toxic"
    severity: str = "soft"      # hard=绝对禁止 / soft=低优先级
    failed_attempts: int = 0
    added_at: str = ""
    updated_at: str = ""
    cooldown_until: str = ""    # P2: hard 禁令复审冷却截止 (iso), 到期自动降级复审
    jq_return: Optional[float] = None   # JQ回测收益%
    jq_sharpe: Optional[float] = None   # JQ回测Sharpe
    # ── P0/P1 (2026-11-05) 负面记忆证据治理字段 ──
    failure_type: str = "unknown"       # execution|data|config|economic|unknown (老记录=legacy)
    experiment_hashes: List[str] = field(default_factory=list)  # 独立实验指纹, 回放重复不计数
    root_cause: str = ""                # 铸禁根因 (P0: enforce 下根因为空的经济失败不可 hard)
    has_pending_review: bool = False    # P2: 待复审标记

    def to_dict(self) -> dict:
        return {
            "direction_id": self.direction_id,
            "description": self.description,
            "correlated_factors": self.correlated_factors,
            "correlation_threshold": self.correlation_threshold,
            "prototype_expression": self.prototype_expression,
            "reason": self.reason,
            "severity": self.severity,
            "failed_attempts": self.failed_attempts,
            "added_at": self.added_at,
            "updated_at": self.updated_at,
            "cooldown_until": self.cooldown_until,
            "jq_return": self.jq_return,
            "jq_sharpe": self.jq_sharpe,
            "failure_type": self.failure_type,
            "experiment_hashes": self.experiment_hashes,
            "root_cause": self.root_cause,
            "has_pending_review": self.has_pending_review,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ForbiddenDirection":
        return cls(
            direction_id=d.get("direction_id", ""),
            description=d.get("description", ""),
            correlated_factors=d.get("correlated_factors", []),
            correlation_threshold=d.get("correlation_threshold", 0.5),
            prototype_expression=d.get("prototype_expression", ""),
            reason=d.get("reason", ""),
            severity=d.get("severity", "soft"),
            failed_attempts=d.get("failed_attempts", 0),
            added_at=d.get("added_at", ""),
            updated_at=d.get("updated_at", ""),
            cooldown_until=d.get("cooldown_until", ""),
            jq_return=d.get("jq_return"),
            jq_sharpe=d.get("jq_sharpe"),
            failure_type=d.get("failure_type", "legacy"),
            experiment_hashes=d.get("experiment_hashes", []),
            root_cause=d.get("root_cause", ""),
            has_pending_review=d.get("has_pending_review", False),
        )


@dataclass
class MemoryEvent:
    """记忆演化事件日志 — 记录 F/E/R 操作"""
    event_id: str
    event_type: str           # "formation" / "evolution" / "retrieval"
    timestamp: str
    details: Dict = field(default_factory=dict)


class ExperienceMemory:
    """因子发现经验记忆库 (v2: F/E/R 操作符增强)
    
    F (Formation): 从挖掘轨迹中提取成功模板和禁止方向
    E (Evolution): 合并冗余模式，淘汰低效用信息
    R (Retrieval): 基于当前库状态检索上下文相关的记忆信号
    """
    
    def __init__(self, memory_path: Path = MEMORY_PATH):
        self.path = Path(memory_path)
        self.data = self._load()
        # F/E/R 操作统计
        self._stats = {
            "formations": 0,
            "evolutions": 0,
            "retrievals": 0,
        }
    
    # ── 存储操作 ──────────────────────────────────────────
    
    def _load(self) -> Dict:
        if self.path.exists():
            with open(self.path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            # v2 兼容: 自动迁移旧格式
            return self._migrate_if_needed(data)
        return self._create_empty()
    
    def _create_empty(self) -> Dict:
        return {
            "version": "3.1.0",  # v3.1: warning_directions 软负收益记录层
            "attempts": [],
            "success_templates": [],    # v2: 结构化 P_succ
            "forbidden_directions": [], # v2: 结构化 P_fail (hard 禁止)
            "warning_directions": [],   # v3.1: 软负收益记录 (severity=soft, jq_ret<0 自动记录)
            "motif_stats": {},          # v3 P-001: {"motif_key": {"pass": N, "fail": N, "jq_pass": N, "jq_fail": N}}
            "patterns": {
                "toxic_patterns": [],
                "successful_patterns": [],
                "regime_insights": {},
            },
            "stats": {
                "total_attempts": 0,
                "total_pass": 0,
                "total_reject": 0,
                "by_paradigm": {},
            },
            "evolution_log": [],         # v2: F/E/R 操作日志
            "forbidden_regions": [],     # v1 兼容
        }
    
    def _migrate_if_needed(self, data: Dict) -> Dict:
        """自动迁移 v1 → v2 数据格式"""
        if data.get("version", "1.0.0") == "1.0.0":
            data["version"] = "2.0.0"
            data.setdefault("success_templates", [])
            data.setdefault("forbidden_directions", [])
            data.setdefault("evolution_log", [])
            # 迁移 v1 forbidden_regions → v2 forbidden_directions
            for fr in data.get("forbidden_regions", []):
                fd = {
                    "direction_id": f"migrated_{fr.get('paradigm', 'unknown')}",
                    "description": f"{fr.get('paradigm', '')}: {fr.get('reason', '')}",
                    "correlated_factors": [],
                    "correlation_threshold": 0.5,
                    "prototype_expression": fr.get("prototype_expression", ""),
                    "reason": "correlation_exhausted",
                    "severity": fr.get("severity", "soft"),
                    "failed_attempts": fr.get("count", 1),
                    "added_at": fr.get("added_at", ""),
                    "cooldown_until": "",
                }
                data["forbidden_directions"].append(fd)
        return data
    
    def _save(self):
        from fuxi_v1.legacy_writers import assert_state_writer
        assert_state_writer(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
    
    def record(
        self,
        factor_name: str,
        formula: str,
        paradigm: str,
        category: str = "",
        fri_score: float = 0.0,
        fri_grade: str = "",
        fri_precision: float = 0.0,
        fri_persistence: float = 0.0,
        fri_consistency: float = 0.0,
        fri_novelty: float = 0.0,
        icir: float = 0.0,
        outcome: str = "PASS",     # PASS / REJECT / WEAK
        psi_r_squared: float = 0.0,
        psi_independence: float = 1.0,
        max_corr_factor: str = "",
        tags: Optional[List[str]] = None,
        lessons: Optional[List[str]] = None,
        motifs: Optional[List[str]] = None,  # v3 P-001: motif 子结构列表
        engine: str = "",                     # P2 (2026-09-05): 引擎溯源
    ) -> str:
        """
        记录一次因子发现尝试。

        Returns: 记忆 ID
        """
        attempt_id = f"mem_{len(self.data['attempts']):04d}"
        
        # ═══ 去重: 按 factor_name 检查是否已存在 ═══
        existing_idx = None
        for idx, existing in enumerate(self.data["attempts"]):
            if existing.get("factor_name") == factor_name:
                existing_idx = idx
                break
        
        if existing_idx is not None:
            # 更新已有记录（保留原ID，覆盖数据）
            existing = self.data["attempts"][existing_idx]
            attempt_id = existing["id"]
            # 更新 fields
            # P-20260901-006: 修复 formula[:500] 截断 bug — 超500字符公式被截断
            # 产生括号不配平(如 volume_crowding_divergence 结尾 crowding_sp 缺 ike),
            # 导致 DivDisc 参照集 eval 失败。改为 5000 字符上限(公式合理长度上限,
            # 实际公式最长 ~2-3K 字符, 5000 不会真截断任何合理公式)。
            existing["formula"] = formula[:5000]
            existing["paradigm"] = paradigm
            existing["category"] = category
            existing["outcome"] = outcome
            existing["fri"] = {
                "score": round(fri_score, 4),
                "grade": fri_grade,
                "precision": round(fri_precision, 4),
                "persistence": round(fri_persistence, 4),
                "consistency": round(fri_consistency, 4),
                "novelty": round(fri_novelty, 4),
            }
            existing["icir"] = round(icir, 4)
            existing["psi"] = {
                "r_squared": round(psi_r_squared, 4),
                "independence": round(psi_independence, 4),
                "max_corr_factor": max_corr_factor,
            }
            existing["tags"] = tags or existing.get("tags", [])
            existing["lessons"] = lessons or existing.get("lessons", [])
            if engine:  # P2: 引擎溯源 (空则不覆盖旧值)
                existing["engine"] = engine
            existing["timestamp"] = datetime.now().isoformat()
            existing["updated_count"] = existing.get("updated_count", 0) + 1
            
            self._save()
            return attempt_id  # 更新模式: 返回已有ID, 不重复计数
        
        # 新增记录
        record = {
            "id": attempt_id,
            "factor_name": factor_name,
            "formula": formula[:5000],          # P-20260901-006: 原 [:500] 截断损坏长公式, 改 5000
            "paradigm": paradigm,
            "category": category,
            "outcome": outcome,
            "fri": {
                "score": round(fri_score, 4),
                "grade": fri_grade,
                "precision": round(fri_precision, 4),
                "persistence": round(fri_persistence, 4),
                "consistency": round(fri_consistency, 4),
                "novelty": round(fri_novelty, 4),
            },
            "icir": round(icir, 4),
            "psi": {
                "r_squared": round(psi_r_squared, 4),
                "independence": round(psi_independence, 4),
                "max_corr_factor": max_corr_factor,
            },
            "tags": tags or [],
            "lessons": lessons or [],
            "timestamp": datetime.now().isoformat(),
        }
        if engine:  # P2: 引擎溯源 (未知→不落字段=legacy)
            record["engine"] = engine
        
        self.data["attempts"].append(record)
        
        # 更新统计
        stats = self.data["stats"]
        stats["total_attempts"] += 1
        if outcome == "PASS":
            stats["total_pass"] += 1
        elif outcome == "REJECT":
            stats["total_reject"] += 1
        
        by_p = stats["by_paradigm"]
        if paradigm not in by_p:
            by_p[paradigm] = {"total": 0, "pass": 0, "avg_fri": 0.0}
        by_p[paradigm]["total"] += 1
        if outcome == "PASS":
            by_p[paradigm]["pass"] += 1
        # 更新平均 FRI (简单累加再平均)
        n = by_p[paradigm]["total"]
        old_avg = by_p[paradigm]["avg_fri"]
        by_p[paradigm]["avg_fri"] = round((old_avg * (n - 1) + fri_score) / n, 4)
        
        # 自动提取模式
        self._auto_extract_patterns()
        
        # v3 P-001: motif 聚合 — 关联统计
        if motifs:
            self._update_motif_stats(motifs, outcome == "PASS", engine=engine)
        
        self._save()
        return attempt_id
    
    # ── 检索操作 ──────────────────────────────────────────
    
    def find_similar(
        self,
        paradigm: str = "",
        outcome: str = "",
        min_fri: float = 0.0,
        min_icir: float = 0.0,
        tags: Optional[List[str]] = None,
        limit: int = 10,
    ) -> List[Dict]:
        """检索相似的历史记录"""
        results = []
        
        for attempt in self.data["attempts"]:
            # 范式过滤
            if paradigm and attempt["paradigm"] != paradigm:
                continue
            # 结果过滤
            if outcome and attempt["outcome"] != outcome:
                continue
            # FRI 过滤: 只有真正评估过的记录才有可比较的分数。未评估记录 (compute_fri
            # 在 IC 点不足时提前返回, 存成 score=0.0/grade='') 并不代表因子差, 因此
            # 不在这里被静默剔除, 而是在排序时降到末尾。
            if min_fri > 0:
                score = _fe_fri_score(attempt.get("fri"))
                if score is not None and score < min_fri:
                    continue
            # ICIR 过滤
            if min_icir > 0 and attempt["icir"] < min_icir:
                continue
            # 标签过滤 (至少一个匹配)
            if tags:
                attempt_tags = set(attempt["tags"])
                if not attempt_tags.intersection(tags):
                    continue
            
            results.append(attempt)
        
        # 按 FRI 降序排列; 未评估的记录没有分数, 排在所有已评估记录之后
        def _rank_key(attempt):
            score = _fe_fri_score(attempt.get("fri"))
            return (0, -score) if score is not None else (1, 0.0)

        results.sort(key=_rank_key)
        return results[:limit]
    
    def get_best_in_paradigm(self, paradigm: str, limit: int = 5) -> List[Dict]:
        """获取某范式下最好的因子"""
        return self.find_similar(paradigm=paradigm, outcome="PASS", limit=limit)
    
    def get_all_failures(self, paradigm: str = "", limit: int = 10) -> List[Dict]:
        """获取失败记录 (用于避免重复错误)"""
        return self.find_similar(paradigm=paradigm, outcome="REJECT", limit=limit)
    
    def get_recent(self, n: int = 10) -> List[Dict]:
        """获取最近 n 条记录"""
        attempts = sorted(
            self.data["attempts"],
            key=lambda x: x["timestamp"],
            reverse=True,
        )
        return attempts[:n]
    
    # ── LLM 上下文生成 ────────────────────────────────────
    
    def get_llm_context(
        self,
        paradigm: str = "",
        max_examples: int = 5,
        include_failures: bool = True,
    ) -> str:
        """
        生成 LLM 经验上下文。
        
        用于在 AlphaAgent v3 生成因子前注入到 prompt 中，
        帮助 LLM 了解"过去什么有效、什么无效"。
        """
        parts = []
        
        # 总体统计
        stats = self.data["stats"]
        parts.append(f"## 因子发现经验库 (共 {stats['total_attempts']} 次尝试)")
        
        if paradigm and paradigm in stats.get("by_paradigm", {}):
            ps = stats["by_paradigm"][paradigm]
            parts.append(f"- {paradigm}范式: {ps['total']} 次尝试, {ps['pass']} 次通过, 平均FRI={ps['avg_fri']:.3f}")
        
        # 成功案例
        successes = self.find_similar(
            paradigm=paradigm, outcome="PASS", min_fri=0.4, limit=max_examples
        )
        if successes:
            parts.append(f"\n### 历史成功因子 ({len(successes)} 个)")
            for s in successes:
                parts.append(
                    f"- **{s['factor_name']}** (FRI={s['fri']['score']:.3f}/{s['fri']['grade']}, "
                    f"ICIR={s['icir']:.3f}) | paradigm={s['paradigm']} | {s['formula'][:80]}"
                )
                if s.get("lessons"):
                    parts.append(f"  经验: {'; '.join(s['lessons'])}")
        
        # 失败案例
        if include_failures:
            failures = self.get_all_failures(paradigm=paradigm, limit=3)
            if failures:
                parts.append(f"\n### ⚠️ 历史失败记录 (避免重复)")
                for f_item in failures:
                    parts.append(
                        f"- ~~{f_item['factor_name']}~~ ({f_item['formula'][:60]}...)"
                    )
        
        # 自动提取的模式
        patterns = self.data.get("patterns", {})
        if patterns.get("toxic_patterns"):
            parts.append(f"\n### 🚫 已知毒性模式")
            for p in patterns["toxic_patterns"][:5]:
                parts.append(f"- {p}")

        # v3.1: 软负收益警告
        warnings = self.data.get("warning_directions", [])
        if warnings:
            parts.append(f"\n### ⚠️ JQ 软负收益警告 ({len(warnings)} 个)")
            for w in warnings[-5:]:
                name = w.get("direction_id", "").replace("jq_warning::", "")
                jq_ret = w.get("jq_return", 0)
                parts.append(f"- {name}: JQ {jq_ret:.1f}% (持续亏损, 降低探索优先级)")
        
        if patterns.get("successful_patterns"):
            parts.append(f"\n### ✅ 已知成功模式")
            for p in patterns["successful_patterns"][:5]:
                parts.append(f"- {p}")
        
        return "\n".join(parts)
    
    def get_paradigm_stats(self) -> Dict:
        """获取各范式的统计摘要"""
        return self.data["stats"].get("by_paradigm", {})
    
    # ── 模式提取 ──────────────────────────────────────────
    
    def _auto_extract_patterns(self):
        """
        自动从累积的尝试中提取模式。
        
        规则:
          - 同一范式连续 3 次 REJECT → toxic_pattern
          - 同一范式连续 3 次 PASS 且 FRI > 0.5 → successful_pattern
          - 同一标签连续 2 次 REJECT → 标签级 poisonous
        """
        attempts = self.data["attempts"]
        if len(attempts) < 3:
            return
        
        patterns = self.data["patterns"]
        
        # 按范式统计最近结果
        paradigm_recent = {}
        for a in attempts[-9:]:  # 最近 9 条
            p = a["paradigm"]
            if p not in paradigm_recent:
                paradigm_recent[p] = []
            paradigm_recent[p].append(a["outcome"])
        
        # 检测 toxic: 连续 3 次 REJECT
        for paradigm, outcomes in paradigm_recent.items():
            if len(outcomes) >= 3 and all(o == "REJECT" for o in outcomes[-3:]):
                pattern = f"{paradigm}范式: 连续 3 次失败"
                if pattern not in patterns["toxic_patterns"]:
                    patterns["toxic_patterns"].append(pattern)
        
        # 检测 successful: 连续 3 次 PASS 且 FRI > 0.5
        for paradigm, outcomes in paradigm_recent.items():
            if len(outcomes) >= 3 and all(o == "PASS" for o in outcomes[-3:]):
                # 两次修正: (1) 取该范式自己的尾部记录, 而不是把全局尾部再按范式筛一遍
                # —— 范式间交错时后者会不足 3 条, 模式永不触发; (2) 未评估的 FRI 不冒充
                # 0 分参与均值, 只统计真正算出来的分数。
                own = [a for a in attempts if a.get("paradigm") == paradigm]
                recent_scores = [_fe_fri_score(a.get("fri")) for a in own[-3:]]
                if len(own) >= 3 and all(s is not None for s in recent_scores):
                    mean_fri = float(np.mean(recent_scores))
                    if mean_fri > 0.5:
                        pattern = f"{paradigm}范式: 连续 3 次成功 (avg FRI={mean_fri:.3f})"
                        if pattern not in patterns["successful_patterns"]:
                            patterns["successful_patterns"].append(pattern)
        
        self.data["patterns"] = patterns
    
    # ── Motif 统计 (v3 P-001) ────────────────────────────
    
    def _update_motif_stats(self, motifs: List[str], passed: bool, engine: str = ""):
        """更新 motif 级 pass/fail 统计
        
        关联统计 (frequentist): 因子通过 → 它的每个组成 motif 的 pass+1
                              因子失败 → 它的每个组成 motif 的 fail+1
        
        这不是因果归因，但在大样本下，真正的好 motif 会因出现在多个通过
        因子中而拉回成功率。我们只需要排名，不需要精确因果。
        
        P2 (2026-09-05): engine 非空时同步写 by_engine 子计数,
        供 get_motif_forbidden(consumer_engine=...) 做跨引擎降权。
        """
        motif_stats = self.data.setdefault("motif_stats", {})
        for m in motifs:
            if m not in motif_stats:
                motif_stats[m] = {"pass": 0, "fail": 0, "jq_pass": 0, "jq_fail": 0}
            if passed:
                motif_stats[m]["pass"] += 1
            else:
                motif_stats[m]["fail"] += 1
            # P2: 引擎子计数
            if engine:
                be = motif_stats[m].setdefault("by_engine", {})
                e = be.setdefault(engine, {"pass": 0, "fail": 0, "jq_pass": 0, "jq_fail": 0})
                if passed:
                    e["pass"] += 1
                else:
                    e["fail"] += 1
    
    def get_motif_success(self, min_samples: int = 3) -> List[Tuple[str, Dict]]:
        """获取高成功率 motif 列表
        
        Returns
        -------
        [(motif_key, {pass, fail, rate}), ...] — 按成功率降序
        """
        motif_stats = self.data.get("motif_stats", {})
        scored = []
        for m, stats in motif_stats.items():
            total = stats["pass"] + stats["fail"]
            if total >= min_samples:
                rate = stats["pass"] / total
                scored.append((m, {**stats, "rate": rate, "total": total}))
        scored.sort(key=lambda x: x[1]["rate"], reverse=True)
        return scored
    
    def get_motif_forbidden(self, min_samples: int = 3, max_rate: float = 0.1,
                            consumer_engine: Optional[str] = None) -> List[str]:
        """获取低成功率 motif 列表（应避开）
        
        P2 (2026-09-05): consumer_engine 非空且跨引擎降权开启时,
        用 by_engine 子计数加权: 同引擎样本权重 1.0, 跨引擎样本权重
        CROSS_ENGINE_WEIGHT(0.5)。一个只在别的引擎搜索空间里失败的
        motif 不再硬禁当前引擎 (需自身样本 >= min_samples 且失败率达标)。
        无 by_engine 的历史条目 → legacy 全权重, 行为不变。
        """
        motif_stats = self.data.get("motif_stats", {})
        forbidden = []
        cross_w = CROSS_ENGINE_WEIGHT if (consumer_engine and _cross_engine_enabled()) else 1.0
        for m, stats in motif_stats.items():
            be = stats.get("by_engine") or {}
            if not be:
                # legacy 路径: 无引擎子计数, 与历史行为一致
                total = stats["pass"] + stats["fail"]
                if total >= min_samples and stats["pass"] / total <= max_rate:
                    forbidden.append(m)
                continue
            total_w = 0.0
            fail_w = 0.0
            for e, c in be.items():
                w = 1.0 if e == consumer_engine else cross_w
                total_w += (c.get("pass", 0) + c.get("fail", 0)) * w
                fail_w += c.get("fail", 0) * w
            # P2 前遗留的无溯源样本: 未知来源 → 全权重计入 (保守, 不因降权失效)
            legacy_t = max(0, (stats["pass"] + stats["fail"])
                           - sum(c.get("pass", 0) + c.get("fail", 0) for c in be.values()))
            legacy_f = max(0, stats["fail"]
                           - sum(c.get("fail", 0) for c in be.values()))
            total_w += legacy_t
            fail_w += legacy_f
            if total_w >= min_samples and fail_w / total_w >= (1 - max_rate):
                forbidden.append(m)
        return forbidden
    
    # ── D 阶段 Motif 蒸馏 (v3 P-001) ───────────────────
    
    def distill_motif_knowledge(self, formula: str, jq_passed: bool, fsa=None,
                                interpretation: Optional[Dict] = None,
                                jq_marginal: bool = False,
                                engine: str = ""):
        """D 阶段: 将 JQ 回测结果蒸馏到 motif 级记忆
        
        在 ralph_loop.jq_feedback() 中每个因子调用一次。
        
        L1 两级蒸馏 (2026-08-14): interpretation 存在时:
          - verdict=execution_failure → motif 不记 jq_fail (执行崩不归咎 motif 结构)
          - verdict=data_issue → motif 不记 jq_fail (数据问题不归咎 motif 结构)
          - verdict=direction_falsified → 正常记 jq_fail (结构被证伪)
        
        MARGINAL 中性通道 (2026-08-15, lhb_freq_20d 案例 +67%/Sharpe 0.27):
          jq_marginal=True (收益正但未达 PASS) → 不记 jq_pass 也不记 jq_fail, 仅记注释
        
        Parameters
        ----------
        formula: 因子表达式
        jq_passed: JQ 回测是否通过 (return>50% + sharpe>0.4)
        fsa: SubtreeFingerprinter 实例 (可选，用于提取 motif)
        interpretation: L1 归因报告 (可选, verdict 分流器)
        jq_marginal: 收益正但未达 PASS 阈值 (中性, 不罚 motif)
        """
        motifs = []
        
        # 尝试从 FSA 提取 motif
        if fsa:
            try:
                fingerprints = fsa.extract_fingerprints(formula)
                motifs = [f.fingerprint_key if hasattr(f, 'fingerprint_key') else str(f) 
                         for f in fingerprints]
            except Exception:
                pass
        
        # 如果没有 FSA，从 formula 文本中提取粗略 motif
        if not motifs:
            motifs = self._extract_rough_motifs(formula)
        
        if not motifs:
            return
        
        # ── L1 两级蒸馏: verdict 分流 ──
        verdict = ""
        if interpretation:
            verdict = str(interpretation.get("verdict", ""))
        # execution_failure: 执行崩不归咎 motif (breed008 型: IC 有效但 JQ 崩)
        # data_issue: 数据问题不归咎 motif (2026-08-15)
        # jq_marginal: 收益正但未达 PASS → 中性, 不记 jq_fail (2026-08-15)
        skip_motif_penalty = (verdict in ("execution_failure", "data_issue")) or jq_marginal
        
        # 更新 motif_stats 中的 JQ 通道
        motif_stats = self.data.setdefault("motif_stats", {})
        for m in motifs:
            if m not in motif_stats:
                motif_stats[m] = {"pass": 0, "fail": 0, "jq_pass": 0, "jq_fail": 0}
            if skip_motif_penalty:
                # 执行失败/数据问题/MARGINAL → 不动 jq_pass/jq_fail, 只记注释
                notes = motif_stats[m].setdefault("interp_notes", [])
                if verdict:
                    note = f"L1:{verdict}@{interpretation.get('confidence', 0) if interpretation else 0}"
                else:
                    note = "JQ_MARGINAL(中性)"
                if note not in notes:
                    notes.append(note)
                    if len(notes) > 5:
                        motif_stats[m]["interp_notes"] = notes[-5:]
            elif jq_passed:
                motif_stats[m]["jq_pass"] += 1
            else:
                motif_stats[m]["jq_fail"] += 1
            # P2: 引擎子计数 (JQ 通道) — 规则溯源用
            if engine:
                be = motif_stats[m].setdefault("by_engine", {})
                e = be.setdefault(engine, {"pass": 0, "fail": 0, "jq_pass": 0, "jq_fail": 0})
                if not skip_motif_penalty:
                    if jq_passed:
                        e["jq_pass"] += 1
                    else:
                        e["jq_fail"] += 1
        
        # 达到统计显著后生成 R 规则
        for m, stats in list(motif_stats.items()):
            total_jq = stats["jq_pass"] + stats["jq_fail"]
            if total_jq >= 3:  # v3.1: 降低门槛 5→3, 让负收益更快触发 forbid
                rate = stats["jq_pass"] / total_jq
                rule_engine = self._motif_jq_engine(stats)  # P2: 规则溯源
                if rate >= 0.6:
                    # 优先组合此 motif
                    self._add_motif_rule("prefer", m, f"JQ成功率{rate:.0%} (n={total_jq})", engine=rule_engine)
                elif rate <= 0.1:
                    # 禁止此 motif
                    self._add_motif_rule("forbid", m, f"JQ成功率{rate:.0%} (n={total_jq})", engine=rule_engine)
        
        self._save()

    def _motif_jq_engine(self, stats: Dict) -> str:
        """P2: 判定 motif 的 JQ 证据归属引擎。
        
        - 全部证据来自单一引擎 → 该引擎名 (跨引擎消费时降权)
        - 多引擎混合 / 存在未溯源历史样本 → 'mixed' (引擎中立, 全权重)
        - 无 by_engine → '' (legacy, 全权重)
        """
        be = stats.get("by_engine") or {}
        if not be:
            return ""  # 全部 legacy 样本 → 无溯源, 旧行为
        eng_jq = {e: (c.get("jq_pass", 0) + c.get("jq_fail", 0))
                  for e, c in be.items()
                  if (c.get("jq_pass", 0) + c.get("jq_fail", 0)) > 0}
        legacy_jq = (stats.get("jq_pass", 0) + stats.get("jq_fail", 0)) - sum(eng_jq.values())
        if legacy_jq > 0 or len(eng_jq) >= 2:
            return "mixed"
        if len(eng_jq) == 1:
            return next(iter(eng_jq))
        return ""
    
    @staticmethod
    def _extract_rough_motifs(formula: str) -> List[str]:
        """从公式文本中粗略提取 motif（无 FSA 时的 fallback）"""
        import re
        # 提取算子组合模式
        ops = re.findall(r'([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', formula)
        if len(ops) >= 2:
            return ["|".join(ops[:4])]  # 取前4个算子作为粗略 motif
        return [f"rough::{formula[:40]}"]
    
    def _add_motif_rule(self, rule_type: str, motif_key: str, reason: str, engine: str = ""):
        """添加 motif 级规则（prefer/forbid）。P2: engine 溯源 (''=legacy, 'mixed'=引擎中立)。"""
        rules = self.data.setdefault("motif_rules", [])
        # 去重
        for r in rules:
            if r["motif_key"] == motif_key and r["rule_type"] == rule_type:
                r["reason"] = reason
                r["updated_at"] = datetime.now().isoformat()
                # P2: 溯源升级 (legacy→具体引擎→mixed 单向不可逆)
                old_eng = r.get("engine", "")
                if engine and old_eng != "mixed":
                    r["engine"] = "mixed" if (old_eng and old_eng != engine) else engine
                return
        
        r = {
            "motif_key": motif_key,
            "rule_type": rule_type,
            "reason": reason,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
        }
        if engine:  # P2: 规则溯源
            r["engine"] = engine
        rules.append(r)
        # 限制规则数量
        if len(rules) > 100:
            self.data["motif_rules"] = rules[-50:]
    
    def get_motif_rules(self, consumer_engine: Optional[str] = None) -> Dict[str, List[Dict]]:
        """获取所有 motif 规则。
        
        P2 (2026-09-05): consumer_engine 非空且降权开启时, 按规则引擎拆分:
          - forbid/prefer: 同引擎 (或 legacy/'mixed') 规则 → 硬约束/正常权重
          - forbid_cross: 跨引擎 forbid → 降为软警告 (llm_generator 渲染为可忽略参考)
          - prefer_cross: 跨引擎 prefer → 低权重参考
        规则无 engine 字段 (历史遗留) → 进 forbid/prefer, 行为与旧版一致。

        证据门槛 (FUXI_MOTIF_EVIDENCE_GATE, 默认 enforce): 规则由 distill_motif_knowledge
        在 total_jq >= 3 时生成, 而 3 次观测无法支撑"成功率 0%"这类断言 —— 0/3 与真实
        成功率 63% 完全相容。因此只有样本量足以支撑其断言的规则才回到 forbid/prefer
        (硬约束) 通道, 证据不足的进 soft_forbid/soft_prefer, 同时被两个方向断言的进
        excluded_contradictory 并被两侧移除。历史记录不改, 只改消费资格。
        设 FUXI_MOTIF_EVIDENCE_GATE=shadow 回到旧行为。
        """
        rules = self.data.get("motif_rules", [])
        if consumer_engine and _cross_engine_enabled():
            own, cross = [], []
            for r in rules:
                reng = r.get("engine", "")
                is_cross = bool(reng) and reng != "mixed" and reng != consumer_engine
                (cross if is_cross else own).append(r)
        else:
            own, cross = list(rules), []

        if not _fe_gate_enabled():
            def legacy(bucket):
                return {k: [r for r in bucket if r["rule_type"] == k]
                        for k in ("forbid", "prefer")}
            fb, pf = legacy(own), legacy(cross)
            return {
                "forbid": fb["forbid"], "prefer": fb["prefer"],
                "forbid_cross": pf["forbid"], "prefer_cross": pf["prefer"],
                "soft_forbid": [], "soft_prefer": [],
                "soft_forbid_cross": [], "soft_prefer_cross": [],
                "excluded_contradictory": [],
                "gate": {"enabled": False, "reason": "FUXI_MOTIF_EVIDENCE_GATE=shadow"},
            }

        gated, gated_cross = _fe_classify(own), _fe_classify(cross)

        def by_type(bucket, kind):
            return [r for r in bucket[_FE_HARD] if r.get("rule_type") == kind]

        def soft_by_type(bucket, kind):
            return [r for r in bucket[_FE_SOFT] if r.get("rule_type") == kind]

        return {
            "forbid": by_type(gated, "forbid"),
            "prefer": by_type(gated, "prefer"),
            "forbid_cross": by_type(gated_cross, "forbid"),
            "prefer_cross": by_type(gated_cross, "prefer"),
            "soft_forbid": soft_by_type(gated, "forbid") + soft_by_type(gated_cross, "forbid"),
            "soft_prefer": soft_by_type(gated, "prefer") + soft_by_type(gated_cross, "prefer"),
            "soft_forbid_cross": soft_by_type(gated_cross, "forbid"),
            "soft_prefer_cross": soft_by_type(gated_cross, "prefer"),
            "excluded_contradictory": (gated[_FE_CONTRADICTORY]
                                       + gated_cross[_FE_CONTRADICTORY]),
            "gate": {"enabled": True, "own": gated["stats"], "cross": gated_cross["stats"]},
        }

    def audit_feedback_consumption(self, consumer_engine: Optional[str] = None) -> Dict[str, Any]:
        """What the generator is currently allowed to consume, and what was withheld.

        Reports both halves of the isolation: how many motif rules survive the evidence
        bar, and how many stored attempts carry no usable FRI because the evaluator
        returned early. Neither figure edits history; both describe consumption.
        """
        rules = self.get_motif_rules(consumer_engine=consumer_engine)
        attempts = self.data.get("attempts", [])
        evaluated = sum(1 for a in attempts
                        if _fe_fri_status(a.get("fri")) == "evaluated")
        return {
            "gate": rules.get("gate", {}),
            "hard_forbid": len(rules.get("forbid", [])),
            "hard_prefer": len(rules.get("prefer", [])),
            "soft_forbid": len(rules.get("soft_forbid", [])),
            "soft_prefer": len(rules.get("soft_prefer", [])),
            "excluded_contradictory": len(rules.get("excluded_contradictory", [])),
            "attempts_total": len(attempts),
            "fri_evaluated": evaluated,
            "fri_unevaluated": len(attempts) - evaluated,
            "stored_rules": len(self.data.get("motif_rules", [])),
        }

    def get_engine_of(self, factor_name: str) -> str:
        """P2: 按因子名回溯生成引擎 (jq_feedback 溯源用)。无记录 → ''。"""
        for a in self.data.get("attempts", []):
            if a.get("factor_name") == factor_name or a.get("name") == factor_name:
                return a.get("engine", "")
        return ""

    # ── L1 解读层: interpretation 存储与检索 (2026-08-14) ──

    def upsert_interpretation(self, factor_name: str, interpretation: Dict) -> bool:
        """把 L1 归因报告写回 attempts 条目 (按 factor_name 匹配)。只增不改数值结论。"""
        if not factor_name or not interpretation:
            return False
        for a in self.data.get("attempts", []):
            if a.get("factor_name") == factor_name or a.get("name") == factor_name:
                a["interpretation"] = interpretation
                self._save()
                return True
        return False

    def get_interpretations(self, paradigm: str = "", limit: int = 5) -> List[Dict]:
        """检索 L1 归因记录 (软消费: 供 llm_generator prompt 注入, 不参与排序主键)。

        Parameters
        ----------
        paradigm: 按范式过滤 (为空取全部)
        limit: 最多返回条数 (按 jq_verified_at 倒序)
        """
        out = []
        for a in self.data.get("attempts", []):
            interp = a.get("interpretation")
            if not interp:
                continue
            if paradigm and paradigm not in str(a.get("paradigm", "")):
                continue
            out.append({
                "factor_name": a.get("factor_name", a.get("name", "")),
                "paradigm": a.get("paradigm", ""),
                "jq_return": a.get("jq_return"),
                "jq_sharpe": a.get("jq_sharpe"),
                "jq_verified_at": a.get("jq_verified_at", ""),
                "interpretation": interp,
            })
        out.sort(key=lambda x: str(x.get("jq_verified_at", "")), reverse=True)
        return out[:limit]

    def build_interpretation_prompt_fragment(self, paradigm: str = "", limit: int = 5) -> str:
        """把归因记录拼成可直接注入 LLM 生成 prompt 的避坑片段 (L1 消费①)。

        返回空串表示无可用归因。格式:
          ## 上轮 JQ 归因提示 (避坑指南)
          - [执行失败] factor_x: 避免高换手构造 ...
        """
        records = self.get_interpretations(paradigm=paradigm, limit=limit)
        if not records:
            return ""
        verdict_label = {
            "execution_failure": "执行失败(方向保留)",
            "direction_falsified": "方向证伪",
            "direction_confirmed": "方向确认",
            "data_issue": "数据问题",
        }
        parts = ["## 🧭 上轮 JQ 归因提示 (避坑指南)", ""]
        for r in records:
            interp = r.get("interpretation", {})
            v = interp.get("verdict", "?")
            label = verdict_label.get(v, v)
            hints = " | ".join(str(h) for h in interp.get("next_round_hints", [])[:3])
            jq_ret = r.get("jq_return")
            ret_s = f"{jq_ret:+.1f}%" if isinstance(jq_ret, (int, float)) else "?"
            parts.append(f"- [{label}] {r.get('factor_name', '?')} (JQ {ret_s}): {hints}")
        parts.append("")
        parts.append("生成新因子时必须规避上述坑, 若命中 execution_failure 应聚焦执行层而非换方向。")
        parts.append("")
        return "\n".join(parts)
    
    # ── 禁止区域管理 (FactorMiner v4 新增) ──────────────

    def add_forbidden_region(
        self,
        paradigm: str,
        reason: str,
        prototype_expression: str = "",
        severity: str = "soft",
    ):
        """
        添加禁止区域 — 标记某个范式/方向已被充分覆盖或验证失败。

        禁止区域用于:
        - 引导LLM避开已证伪的方向
        - 避免重复探索已被覆盖的因子空间
        - 实现 FactorMiner 的 "Correlation Red Sea" 管理
        """
        if "forbidden_regions" not in self.data:
            self.data["forbidden_regions"] = []

        # 去重
        for fr in self.data["forbidden_regions"]:
            if fr["paradigm"] == paradigm and fr.get("reason") == reason:
                fr["count"] = fr.get("count", 0) + 1
                self._save()
                return

        self.data["forbidden_regions"].append({
            "paradigm": paradigm,
            "reason": reason,
            "prototype_expression": prototype_expression[:200],
            "severity": severity,
            "added_at": datetime.now().isoformat(),
            "count": 1,
        })
        self._save()

    def get_forbidden_regions(self, paradigm: str = "") -> List[Dict]:
        """获取当前禁止区域"""
        regions = self.data.get("forbidden_regions", [])
        if paradigm:
            regions = [r for r in regions if r["paradigm"] == paradigm]
        return regions

    # ── v3.1: WarningDirection 软负收益记录层 ────────────

    # ── v0.6 P-020: Memory Bridge — 高 occ 模板 → GP 育种种子 ──

    def get_unconsumed_bridge_templates(
        self, min_occurrence: int = 100
    ) -> List[Dict]:
        """
        获取未消费的高频率成功模板，供 Memory Bridge 转化为 GP 育种种子。

        筛选条件:
        - occurrence_count >= min_occurrence (默认100, Memory中反复出现的成功模式)
        - bridge_consumed = False (未被消费过)
        - 有 formula 字段 (可转化为实际因子表达式)

        Returns
        -------
        [{pattern_id, description, formula, paradigm, occurrence_count, ...}, ...]
        """
        templates = self.data.get("success_templates", [])
        candidates = []
        for t in templates:
            occ = t.get("occurrence_count", 0)
            consumed = t.get("bridge_consumed", False)
            formula = t.get("formula", "")
            if occ >= min_occurrence and not consumed and formula:
                candidates.append(t)
        return candidates

    def mark_bridge_consumed(self, pattern_id: str) -> bool:
        """标记模板已通过 Memory Bridge 消费"""
        templates = self.data.get("success_templates", [])
        for t in templates:
            if t.get("pattern_id") == pattern_id:
                t["bridge_consumed"] = True
                t["bridge_consumed_at"] = datetime.now().isoformat()
                self._save()
                return True
        return False

    # ── v3.1: WarningDirection 软负收益记录层 ────────────

    def get_warning_directions(self, paradigm: str = "") -> List[Dict]:
        """获取软负收益警告记录（severity=soft 层）

        用于 MAB 方向选择时降权：若某范式有活跃 warning，给予负向先验。
        """
        warnings = self.data.get("warning_directions", [])
        if paradigm:
            warnings = [w for w in warnings if paradigm in w.get("description", "")]
        return warnings

    def get_warning_paradigms(self) -> Dict[str, int]:
        """按范式统计 warning 数量 → {paradigm: warning_count}

        供 ralph_loop._mab_select_direction() 使用。
        范式名从 description 字段的 [范式名] 前缀中提取。
        """
        import re
        from collections import Counter
        warnings = self.data.get("warning_directions", [])
        paradigm_counts = Counter()
        for w in warnings:
            desc = w.get("description", "")
            # 提取 [范式名] 前缀 (v3.1 格式: "[动量] JQ软负收益: ...")
            m = re.match(r'\[([^\]]+)\]', desc)
            if m:
                paradigm_counts[m.group(1)] += 1
            else:
                # fallback: 用因子名
                w_name = w.get("direction_id", "").replace("jq_warning::", "")
                paradigm_counts[w_name] += 1
        return dict(paradigm_counts)

    def get_warning_context_for_llm(self) -> str:
        """生成软负收益的 LLM 上下文 — 告知 LLM 哪些方向有持续亏损风险"""
        warnings = self.data.get("warning_directions", [])
        if not warnings:
            return ""

        lines = ["## ⚠️ 软负收益警告 (JQ回测负收益但未触发硬禁止)"]
        lines.append("")
        lines.append("以下因子在JQ回测中产生负收益，建议降低其范式/结构的探索优先级：")

        for w in warnings[-10:]:  # 最近 10 条
            name = w.get("direction_id", "").replace("jq_warning::", "")
            jq_ret = w.get("jq_return", 0)
            jq_sharpe = w.get("jq_sharpe", 0)
            reason = w.get("reason", "")
            lines.append(f"- ⚠️ [{name}] JQ {jq_ret:.1f}% / Sharpe {jq_sharpe:.2f} ({reason})")
            if w.get("prototype_expression"):
                lines.append(f"  公式: `{w['prototype_expression'][:100]}`")

        return "\n".join(lines)

    def get_forbidden_context_for_llm(self) -> str:
        """
        生成禁止区域的LLM上下文 — 告知LLM哪些方向不要碰。

        这是FactorMiner的核心功能: 经验记忆不只是"什么成功过"，
        更要记录"什么方向已经撞墙"。
        """
        regions = self.data.get("forbidden_regions", [])
        toxic = self.data.get("patterns", {}).get("toxic_patterns", [])

        if not regions and not toxic:
            return ""

        lines = ["## ⚠️ 禁止区域 (避免重复已验证无效的方向)"]
        lines.append("")
        lines.append("以下方向已被充分验证为无效或低效，请避免生成类似因子:")

        for fr in regions[-10:]:  # 最近10条
            icon = "🚫" if fr.get("severity") == "hard" else "⚠️"
            lines.append(f"- {icon} [{fr['paradigm']}] {fr['reason']}")
            if fr.get("prototype_expression"):
                lines.append(f"  典型表达式: `{fr['prototype_expression'][:100]}`")

        if toxic:
            lines.append("")
            lines.append("### 已知毒性模式 (连续失败)")
            for t in toxic[-5:]:
                lines.append(f"- {t}")

        return "\n".join(lines)

    # ── 范式覆盖率分析 ──────────────────────────────────

    def get_paradigm_coverage_context(self) -> str:
        """
        生成范式覆盖率的LLM上下文 — 告知LLM哪些范式已饱和、哪些待探索。

        实现全局因子库视角: 每轮生成时考虑整个库的结构。
        """
        stats = self.data["stats"]
        by_p = stats.get("by_paradigm", {})

        lines = ["## 范式覆盖状态"]
        lines.append("")

        from paradigm_v4 import PARADIGMS_V4

        for paradigm, info in PARADIGMS_V4.items():
            ps = by_p.get(paradigm, {"total": 0, "pass": 0, "avg_fri": 0})
            total = ps["total"]
            if total == 0:
                lines.append(f"- 🔵 [{paradigm}] 未探索 — **高优先级**")
            elif total <= 3:
                lines.append(f"- 🟢 [{paradigm}] 探索中 ({total}次, {ps['pass']}通过, avg FRI={ps['avg_fri']:.3f})")
            elif total <= 8:
                lines.append(f"- 🟡 [{paradigm}] 较充分 ({total}次, {ps['pass']}通过)")
            else:
                # 检查是否已有禁止区域
                forbidden = [fr for fr in self.data.get("forbidden_regions", [])
                            if fr["paradigm"] == paradigm and fr.get("severity") == "hard"]
                if forbidden:
                    lines.append(f"- 🔴 [{paradigm}] 已饱和+硬禁止 ({total}次)")
                else:
                    lines.append(f"- 🟠 [{paradigm}] 已饱和 ({total}次) — 低优先级")

        # 添加禁止区域提示
        forbidden = self.get_forbidden_regions()
        if forbidden:
            lines.append("")
            lines.append(f"当前活跃禁止区域: {len(forbidden)}个")
            hard_forbidden = [fr for fr in forbidden if fr.get("severity") == "hard"]
            if hard_forbidden:
                lines.append(f"  🚫 硬禁止: {', '.join(fr['paradigm'] for fr in hard_forbidden)}")

        return "\n".join(lines)


    # ═══════════════════════════════════════════════════════════
    # F/E/R 操作符 (v2 核心 — 对标 FactorMiner Section 3.3)
    # ═══════════════════════════════════════════════════════════

    # ── F: Formation — 从轨迹提取经验 ──────────────────

    def form(
        self,
        trajectory: Dict,
        auto_save: bool = True,
    ) -> Dict:
        """
        F (Formation) 操作符: 从一批挖掘轨迹中提取结构化经验。

        对标 FactorMiner Eq.7: M_form = F(M_t, τ_t)

        从轨迹(batch)中:
        - 通过 IC 筛选 + 无高相关 → 提取 P_succ (SuccessPattern)
        - 高相关被拒 → 提取 P_fail (ForbiddenDirection)
        - IC 不达标 → 记录到 attempts

        Parameters
        ----------
        trajectory: {
            "batch_id": str,
            "candidates": [
                {
                    "factor_name": str,
                    "formula": str,
                    "hypothesis": str,
                    "paradigm": str,
                    "ic": float,
                    "icir": float,
                    "max_corr": float,
                    "max_corr_factor": str,
                    "fri_score": float,
                    "outcome": str,  # PASS/REJECT/WEAK
                    "operators_used": List[str],  # AST 中使用的算子
                },
                ...
            ]
        }
        auto_save: 是否自动保存

        Returns
        -------
        {
            "new_success_patterns": int,
            "new_forbidden_directions": int,
            "new_attempts": int,
        }
        """
        batch_id = trajectory.get("batch_id", f"batch_{self._stats['formations']}")
        candidates = trajectory.get("candidates", [])

        result = {
            "new_success_patterns": 0,
            "new_forbidden_directions": 0,
            "new_attempts": 0,
        }

        for cand in candidates:
            # 记录为 attempt (P2: source/engine 溯源)
            self.record(
                factor_name=cand.get("factor_name", "unknown"),
                formula=cand.get("formula", ""),
                paradigm=cand.get("paradigm", "通用"),
                category=cand.get("category", ""),
                fri_score=cand.get("fri_score", 0),
                icir=cand.get("icir", 0),
                outcome=cand.get("outcome", "WEAK"),
                max_corr_factor=cand.get("max_corr_factor", ""),
                tags=cand.get("tags", []),
                lessons=cand.get("lessons", []),
                engine=_norm_engine(cand.get("source", "") or cand.get("engine", "")),
            )
            result["new_attempts"] += 1

            # 提取 SuccessPattern (IC达标 + 无高相关)
            if cand.get("outcome") == "PASS" and cand.get("icir", 0) > 0.3:
                self._upsert_success_pattern(cand)
                result["new_success_patterns"] += 1

            # 提取 ForbiddenDirection (高相关被拒)
            if cand.get("outcome") in ("REJECT", "WEAK") and cand.get("max_corr", 0) > 0.5:
                self._upsert_forbidden_direction(cand)
                result["new_forbidden_directions"] += 1

        # 日志
        self._log_event("formation", {
            "batch_id": batch_id,
            "candidate_count": len(candidates),
            **result,
        })

        if auto_save:
            self._save()

        self._stats["formations"] += 1
        return result

    # ── F-JQ: JQ 回测驱动的模式提取 ────────────────────

    def form_from_jq(
        self,
        jq_results: Dict,
        auto_save: bool = True,
    ) -> Dict:
        """
        JQ 回测结果驱动的模式提取。对标 FactorMiner 的"真实反馈"机制。

        这是 D 阶段最关键的增强: local IC 是代理指标，JQ 回测才是真相源。
        - JQ 正收益 + 合理 Sharpe → 升级为 JQ-confirmed SuccessPattern
        - JQ 负收益 → 创建 hard ForbiddenDirection（权重远高于 local 禁止）

        Parameters
        ----------
        jq_results: {
            "batch_id": str,
            "timestamp": str,
            "composite_return": float,   # 复合策略总收益 %
            "composite_sharpe": float,
            "composite_maxdd": float,
            "factors": [
                {
                    "factor_name": str,
                    "formula": str,
                    "hypothesis": str,
                    "paradigm": str,
                    "category": str,
                    "operators_used": List[str],
                    "local_ic": float,
                    "local_icir": float,
                    "jq_return": float,
                    "jq_sharpe": float,
                    "jq_maxdd": float,
                    "jq_composite_contribution": str,  # "positive"/"negative"/"neutral"
                    "root_cause": str,  # JQ失败根因分析
                },
                ...
            ]
        }
        auto_save: 是否自动保存

        Returns
        -------
        {
            "jq_success_patterns": int,
            "jq_forbidden_directions": int,
            "trajectories_updated": int,
        }
        """
        batch_id = jq_results.get("batch_id", f"jq_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        factors = jq_results.get("factors", [])
        composite = {
            "return": jq_results.get("composite_return", 0),
            "sharpe": jq_results.get("composite_sharpe", 0),
            "maxdd": jq_results.get("composite_maxdd", 0),
        }

        # ── P1: provenance 块落库 (无出处不铸 hard 的依据链) ──
        # experiment: {batch_id, snapshot_hash, code_version, config_hash, start, end}
        # 逐因子 f["experiment"] 优先, 批级 jq_results["experiment"] 兜底。
        _exp_block = jq_results.get("experiment") or {}
        if _exp_block:
            self.data.setdefault("jq_experiment_log", []).append({
                "batch_id": batch_id,
                "logged_at": datetime.now().isoformat(),
                **_exp_block,
            })

        result = {
            "jq_success_patterns": 0,
            "jq_forbidden_directions": 0,
            "trajectories_updated": 0,
            "composite_assessment": "",
            "gate_mode": direction_gate_mode(),
            "replay_duplicates": 0,
            "repair_queue_count": 0,
        }

        # 复合策略整体评估
        if composite["return"] > 50 and composite["sharpe"] > 0.4:
            result["composite_assessment"] = "STRONG_POSITIVE"
        elif composite["return"] < -20 or composite["sharpe"] < -0.5:
            result["composite_assessment"] = "STRONG_NEGATIVE"
        else:
            result["composite_assessment"] = "MIXED"

        for f in factors:
            name = f.get("factor_name", "unknown")
            jq_ret = f.get("jq_return", 0)
            jq_sharpe = f.get("jq_sharpe", 0)
            jq_mdd = f.get("jq_maxdd", 0)

            # ── 更新 attempt 记录，写入 JQ 结果 ──────────
            existing = None
            for a in self.data.get("attempts", []):
                if a.get("factor_name") == name or a.get("name") == name:
                    existing = a
                    break

            if existing:
                existing["jq_return"] = jq_ret
                existing["jq_sharpe"] = jq_sharpe
                existing["jq_maxdd"] = jq_mdd
                existing["jq_verified"] = True
                existing["jq_verified_at"] = datetime.now().isoformat()
                if f.get("root_cause"):
                    existing.setdefault("lessons", [])
                    existing["lessons"].append(f"JQ反馈: {f['root_cause']}")
                result["trajectories_updated"] += 1

                # 更新 outcome 为 JQ 验证后的最终状态
                if jq_ret < -20 or jq_sharpe < -0.5:
                    existing["outcome"] = "JQ_FAILED"
                    existing["tags"] = existing.get("tags", []) + ["jq_failed"]
                elif jq_ret < 0:
                    # v3.1: 软负收益 — 未达硬禁止阈值但持续亏损
                    existing["outcome"] = "JQ_WEAK_NEGATIVE"
                    existing["tags"] = existing.get("tags", []) + ["jq_soft_negative"]
                elif jq_dual_track_passed(f):
                    existing["outcome"] = "JQ_PASSED"
                elif jq_ret > 50 and jq_sharpe > 0.4:
                    # 2026-11-12: 组合轨达标但 IC 轨未过 (含显式 verdict != PASS) → 不记 PASSED
                    existing["outcome"] = "JQ_MARGINAL"

            # ── JQ 失败 → ForbiddenDirection (P0: 分型 + 去重 + 统计门槛) ──
            if jq_ret < -20 or jq_sharpe < -0.5:
                _mode = direction_gate_mode()
                _exp_block = f.get("experiment") or jq_results.get("experiment") or {}
                _rc = str(f.get("root_cause", "") or "")
                _ftype = classify_failure_type(_rc, f"{name} {jq_ret:.1f}%", f.get("hypothesis", ""))
                _eh = derive_experiment_hash(f.get("formula", ""), jq_ret, jq_sharpe, _exp_block)

                # P0: execution 机械失败绝不铸禁 (Voyager 范式: 失败不入库, 进 repair 队列)
                if _mode == "enforce" and _ftype in ("execution", "cost"):
                    result.setdefault("repair_queue", []).append({
                        "factor_name": name,
                        "formula": f.get("formula", "")[:200],
                        "jq_return": jq_ret,
                        "jq_sharpe": jq_sharpe,
                        "root_cause": _rc,
                        "failure_type": _ftype,
                    })
                    result["repair_queue_count"] = len(result["repair_queue"])
                    continue

                direction_id = f"jq_failure::{name}"
                directions = self.data.setdefault("forbidden_directions", [])
                dup_d = None
                for d in directions:
                    if d.get("direction_id") == direction_id:
                        dup_d = d
                        break

                if dup_d is not None:
                    # 回放去重: 同 experiment_hash 不计数 (论文 T2 层 traj 重复事故)
                    _hashes = dup_d.setdefault("experiment_hashes", [])
                    if _eh and _eh in _hashes:
                        dup_d["jq_return"] = jq_ret
                        dup_d["jq_sharpe"] = jq_sharpe
                        dup_d["updated_at"] = datetime.now().isoformat()
                        result["replay_duplicates"] = result.get("replay_duplicates", 0) + 1
                        continue
                    if _eh:
                        _hashes.append(_eh)
                    n = dup_d.get("failed_attempts", 0) + 1
                    dup_d["failed_attempts"] = n
                    dup_d["jq_return"] = jq_ret
                    dup_d["jq_sharpe"] = jq_sharpe
                    dup_d["failure_type"] = _ftype
                    if _rc:
                        dup_d["root_cause"] = _rc
                    dup_d["updated_at"] = datetime.now().isoformat()
                    if _mode == "enforce":
                        # 统计门槛: n≥11 且 CP 上界 ≤25% 才 hard; 否则 soft + 待复审
                        _cp0 = _fe_zero_failure_upper_bound
                        if n >= HARD_MIN_N and _cp0(n) <= HARD_BAR:
                            dup_d["severity"] = "hard"
                            dup_d["has_pending_review"] = False
                        else:
                            dup_d["severity"] = "soft"
                            dup_d["has_pending_review"] = True
                    else:
                        dup_d["severity"] = "hard"  # shadow/off: 旧口径 (立即 hard)
                else:
                    _hyp = f.get("hypothesis", "")
                    _hyp_s = _hyp.get("content", "") if isinstance(_hyp, dict) else str(_hyp)
                    _now = datetime.now()
                    _enforce = (_mode == "enforce")
                    _new_sev = "soft" if _enforce else "hard"
                    direction = ForbiddenDirection(
                        direction_id=direction_id,
                        description=(
                            f"JQ实盘失败: {name} → {jq_ret:.1f}%/{jq_sharpe:.2f}/MDD{jq_mdd:.1f}%. "
                            f"根因: {_rc or '未知'}. "
                            f"{_hyp_s[:80]}"
                        ),
                        correlated_factors=[],
                        correlation_threshold=0.0,
                        prototype_expression=f.get("formula", "")[:200],
                        reason="jq_backtest_failure",
                        severity=_new_sev,
                        failed_attempts=1,
                        jq_return=jq_ret,
                        jq_sharpe=jq_sharpe,
                        added_at=_now.isoformat(),
                        updated_at=_now.isoformat(),
                        cooldown_until=(
                            (_now + timedelta(days=REVIEW_COOLDOWN_DAYS)).isoformat()
                            if _enforce else ""
                        ),
                        failure_type=_ftype,
                        experiment_hashes=[_eh] if _eh else [],
                        root_cause=_rc,
                        has_pending_review=_enforce,
                    )
                    directions.append(direction.to_dict())
                    result["jq_forbidden_directions"] += 1
                    if _mode == "shadow":
                        # 反事实对照: 若 enforce 会怎样 (翻默认前 A/B 用)
                        _cf = result.setdefault("gate_counterfactual", {
                            "execution_would_repair": 0, "hard_would_downgrade": 0})
                        if _ftype == "execution":
                            _cf["execution_would_repair"] += 1
                        else:
                            _cf["hard_would_downgrade"] += 1

            # ── v3.1: 软负收益 → WarningDirection (jq_ret < 0, 未达 hard 禁止阈值) ──
            elif jq_ret < 0 and (jq_ret >= -20 and jq_sharpe >= -0.5):
                warning_id = f"jq_warning::{name}"
                warnings = self.data.setdefault("warning_directions", [])
                dup = False
                for w in warnings:
                    if w.get("direction_id") == warning_id:
                        w["failed_attempts"] = w.get("failed_attempts", 0) + 1
                        w["jq_return"] = min(w.get("jq_return", 0), jq_ret)
                        w["updated_at"] = datetime.now().isoformat()
                        dup = True
                        break

                if not dup:
                    paradigm = f.get("paradigm", "未知")
                    _hyp = f.get("hypothesis", "")
                    _hyp_s = _hyp.get("content", "") if isinstance(_hyp, dict) else str(_hyp)
                    warning = ForbiddenDirection(
                        direction_id=warning_id,
                        description=(
                            f"[{paradigm}] JQ软负收益: {name} → {jq_ret:.1f}%/{jq_sharpe:.2f}/MDD{jq_mdd:.1f}%. "
                            f"未达硬禁止阈值但持续亏损. "
                            f"{_hyp_s[:80]}"
                        ),
                        correlated_factors=[],
                        correlation_threshold=0.0,
                        prototype_expression=f.get("formula", "")[:200],
                        reason="jq_soft_negative",
                        severity="soft",
                        failed_attempts=1,
                        jq_return=jq_ret,
                        jq_sharpe=jq_sharpe,
                        added_at=datetime.now().isoformat(),
                        updated_at=datetime.now().isoformat(),
                    )
                    warnings.append(warning.to_dict())
                    result.setdefault("jq_warning_directions", 0)
                    result["jq_warning_directions"] += 1

            # ── JQ 成功 → JQ-confirmed SuccessPattern (2026-11-12: 须双轨 PASS) ──────
            elif jq_dual_track_passed(f):
                paradigm = f.get("paradigm", "通用")
                operators = f.get("operators_used", [])
                pattern_key = f"jq_confirmed::{paradigm}"

                # 检查去重
                templates = self.data.setdefault("success_templates", [])
                dup = False
                for t in templates:
                    if t.get("pattern_id") == pattern_key:
                        t["occurrence_count"] = t.get("occurrence_count", 0) + 1
                        # 保留最强 JQ 证据: 新证据更弱时不覆盖 (2026-08-29 修复 ts_std 91.91 覆盖 gp_breed_000 173.32 事故)
                        if jq_ret > t.get("jq_return", 0):
                            t["jq_return"] = jq_ret
                            t["jq_sharpe"] = jq_sharpe
                        t["updated_at"] = datetime.now().isoformat()
                        dup = True
                        break

                if not dup:
                    _hyp = f.get("hypothesis", paradigm)
                    _hyp_s = _hyp.get("content", "") if isinstance(_hyp, dict) else str(_hyp)
                    template = SuccessPattern(
                        pattern_id=pattern_key,
                        description=f"[JQ已验证] {_hyp_s} — JQ {jq_ret:.1f}%/Sharpe {jq_sharpe:.2f}",
                        typical_operators=operators[:8],
                        typical_windows=[20, 60],
                        success_rate=1.0,
                        ic_range=(0.03, 0.10),
                        icir_range=(0.4, 0.9),
                        sample_factor_ids=[name],
                        jq_return=jq_ret,
                        jq_sharpe=jq_sharpe,
                        lessons=[f"JQ回测验证通过: {f.get('root_cause', '')}"],
                        created_at=datetime.now().isoformat(),
                        updated_at=datetime.now().isoformat(),
                        occurrence_count=1,
                        verification_level="jq_single",  # v0.8: 单因子 JQ 验证通过
                    )
                    templates.append(template.to_dict())
                    result["jq_success_patterns"] += 1

        # 保存
        self._log_event("jq_formation", {
            "batch_id": batch_id,
            "composite": composite,
            "n_factors": len(factors),
            **result,
        })

        if auto_save:
            self._save()

        self._stats["formations"] += 1
        return result

    def _upsert_success_pattern(self, cand: Dict):
        """插入或更新 SuccessPattern"""
        paradigm = cand.get("paradigm", "通用")
        operators = cand.get("operators_used", [])
        key = f"{paradigm}::{'+'.join(sorted(operators[:3]))}"

        # 检查是否已存在相似模板
        templates = self.data.setdefault("success_templates", [])
        for t in templates:
            if t.get("pattern_id") == key:
                t["occurrence_count"] = t.get("occurrence_count", 0) + 1
                t["success_rate"] = min(1.0, (t["success_rate"] * (t["occurrence_count"] - 1) + 1.0) / t["occurrence_count"])
                t["updated_at"] = datetime.now().isoformat()
                # v0.8: 验证等级只升不降 (jq_single 不被 s5_passed 覆盖)
                cur_rank = VERIFICATION_RANK.get(t.get("verification_level", "stage2_only"), 0)
                new_lvl = cand.get("verification_level", "s5_passed")
                new_rank = VERIFICATION_RANK.get(new_lvl, 1)
                if new_rank > cur_rank:
                    t["verification_level"] = new_lvl
                return

        # 新建模板
        template = SuccessPattern(
            pattern_id=key,
            description=f"{paradigm}: {'+'.join(operators[:3])} 组合模板",
            typical_operators=operators[:5],
            typical_windows=[int(w) for w in cand.get("windows", [20])],
            success_rate=1.0,
            ic_range=(cand.get("ic", 0.02), cand.get("ic", 0.08)),
            icir_range=(cand.get("icir", 0.3), cand.get("icir", 0.8)),
            sample_factor_ids=[cand.get("factor_name", "")],
            lessons=cand.get("lessons", []),
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat(),
            occurrence_count=1,
            verification_level=cand.get("verification_level", "s5_passed"),  # v0.8
        )
        templates.append(template.to_dict())

    def _upsert_forbidden_direction(self, cand: Dict):
        """插入或更新 ForbiddenDirection"""
        max_corr = cand.get("max_corr", 0)
        corr_factor = cand.get("max_corr_factor", "")

        # 检查是否已存在
        directions = self.data.setdefault("forbidden_directions", [])
        for d in directions:
            if corr_factor and corr_factor in d.get("correlated_factors", []):
                d["failed_attempts"] = d.get("failed_attempts", 0) + 1
                # P0: enforce 下升级口径对齐统计门槛 (n≥11 + CP 上界 ≤25%)
                if direction_gate_mode() == "enforce":
                    _cp0 = _fe_zero_failure_upper_bound
                    n = d["failed_attempts"]
                    if n >= HARD_MIN_N and _cp0(n) <= HARD_BAR:
                        d["severity"] = "hard"
                elif d["failed_attempts"] >= 3:
                    d["severity"] = "hard"  # 连续失败升级为硬禁止 (旧口径)
                return

        direction = ForbiddenDirection(
            direction_id=f"fd_{len(directions):04d}",
            description=f"{cand.get('paradigm', '')}: {cand.get('factor_name', '')} 与 {corr_factor} 高相关",
            correlated_factors=[corr_factor] if corr_factor else [],
            correlation_threshold=max_corr,
            prototype_expression=cand.get("formula", "")[:200],
            reason="high_correlation",
            severity="soft",
            failed_attempts=1,
            added_at=datetime.now().isoformat(),
        )
        directions.append(direction.to_dict())

    def _migrate_v1_patterns(self) -> int:
        """将 v1 格式 patterns 迁移到 v2 结构化格式。
        
        v1 格式: patterns.successful_patterns = ["范式: 描述..."]
        v2 格式: success_templates = [SuccessPattern(...)]
        
        基于 attempts 数据补充统计信息。
        """
        migrated = 0
        attempts = self.data.get("attempts", [])
        v1_patterns = self.data.get("patterns", {}).get("successful_patterns", [])
        
        # 按范式分组统计 success attempts
        by_paradigm = defaultdict(lambda: {"pass": [], "total": 0, "icirs": [], "operators": set()})
        for a in attempts:
            p = a.get("paradigm", "通用")
            by_paradigm[p]["total"] += 1
            if a.get("outcome") == "PASS":
                by_paradigm[p]["pass"].append(a)
                if a.get("icir"):
                    by_paradigm[p]["icirs"].append(a["icir"])
                # 尝试从 formula 中提取算子
                formula = a.get("formula", "")
                ops = self._extract_operators(formula)
                by_paradigm[p]["operators"].update(ops)
        
        # 为每个有成功记录的范式创建 SuccessPattern
        for paradigm, stats in by_paradigm.items():
            if not stats["pass"]:
                continue
            n_pass = len(stats["pass"])
            success_rate = n_pass / stats["total"] if stats["total"] > 0 else 0
            avg_icir = np.mean(stats["icirs"]) if stats["icirs"] else 0.3
            avg_ic = avg_icir * 0.08  # IC ≈ ICIR × σ(IC), 典型σ≈0.08
            
            template = SuccessPattern(
                pattern_id=f"{paradigm}::success_template_v1",
                description=f"{paradigm}范式: {n_pass}次成功, avg_ICIR={avg_icir:.3f}",
                typical_operators=list(stats["operators"])[:8] if stats["operators"] else [],
                typical_windows=[20, 60],
                success_rate=success_rate,
                ic_range=(max(0.01, avg_ic - 0.02), min(0.08, avg_ic + 0.02)),
                icir_range=(max(0.15, avg_icir - 0.2), min(0.8, avg_icir + 0.2)),
                occurrence_count=n_pass,
                lessons=[f"v1迁移: {v1_patterns[i]}" for i in range(min(len(v1_patterns), 2))],
                created_at=datetime.now().isoformat(),
                updated_at=datetime.now().isoformat(),
            )
            self.data.setdefault("success_templates", []).append(template.to_dict())
            migrated += 1
        
        # 从 toxic_patterns 迁移为 forbidden_directions
        toxic = self.data.get("patterns", {}).get("toxic_patterns", [])
        for t in toxic:
            direction = ForbiddenDirection(
                direction_id=f"v1_migration::{t[:30]}",
                description=f"[v1迁移] {t}",
                severity="soft",
                reason="v1 toxic pattern",
                failed_attempts=1,
                added_at=datetime.now().isoformat(),
            )
            self.data.setdefault("forbidden_directions", []).append(direction.to_dict())
        
        if migrated > 0:
            self._log_event("migration", {"v1_to_v2": migrated, "patterns_count": len(v1_patterns)})
        
        return migrated
    
    @staticmethod
    def _extract_operators(formula: str) -> List[str]:
        """从公式中提取算子名称"""
        import re
        known_ops = [
            "ts_delta", "ts_std", "ts_mean", "ts_sum", "ts_max", "ts_min",
            "ts_rank", "ts_corr", "ts_cov", "ts_argmax", "ts_argmin",
            "rank", "delay", "delta", "correlation", "covariance",
            "scale", "signed_power", "log", "abs", "sign",
            "rolling", "pct_change", "shift", "diff", "expanding",
            "clip", "where", "np.where", "groupby",
        ]
        found = []
        for op in known_ops:
            if op in formula or op.replace("np.", "") in formula:
                found.append(op)
        return found

    # ── E: Evolution — 合并冗余 / 淘汰低效用 ────────────

    def evolve(self, auto_save: bool = True) -> Dict:
        """
        E (Evolution) 操作符: 维护记忆库健康，合并冗余，淘汰低效用信息。

        对标 FactorMiner Eq.8: M_{t+1} = E(M_t, M_form)

        自动操作:
        - SuccessPattern 去重: 合并描述相似的模板 (operator overlap > 67%)
        - ForbiddenDirection 升级: failed_attempts ≥ 3 → "hard"
          (P0: enforce 口径改为 n≥11 且 CP 上界 ≤25%; 待复审记录不自动升级)
        - P2 复审: hard 禁令 cooldown_until 到期 → 降 soft + has_pending_review
          (enforce 生效; shadow 只报告; 存量无冷却期记录不动)
        - 低效用淘汰: occurrence_count ≤ 1 且 30天未更新 → 归档
        - 范式洞察更新

        Returns
        -------
        {
            "merged_patterns": int,
            "upgraded_forbidden": int,
            "archived_stale": int,
            "reviewed_forbidden": int,   # P2: 冷却到期降级复审数
        }
        """
        result = {"merged_patterns": 0, "upgraded_forbidden": 0, "archived_stale": 0, "v1_migrated": 0, "dedup_attempts": 0, "reviewed_forbidden": 0}

        # 0. v1→v2 迁移: 如果新格式为空但旧 patterns 有数据，自动迁移
        if not self.data.get("success_templates") and self.data.get("patterns", {}).get("successful_patterns"):
            result["v1_migrated"] = self._migrate_v1_patterns()

        # 0.5. 去重: 清理 attempts 中按 factor_name 的重复记录
        seen_names = {}
        dedup_attempts = []
        for attempt in self.data.get("attempts", []):
            name = attempt.get("factor_name", "")
            if name and name in seen_names:
                # 保留最新的（timestamp 更大）
                existing_ts = seen_names[name].get("timestamp", "")
                new_ts = attempt.get("timestamp", "")
                if new_ts > existing_ts:
                    # 替换旧记录
                    dedup_attempts[dedup_attempts.index(seen_names[name])] = attempt
                    seen_names[name] = attempt
            else:
                seen_names[name] = attempt
                dedup_attempts.append(attempt)
        removed = len(self.data.get("attempts", [])) - len(dedup_attempts)
        if removed > 0:
            self.data["attempts"] = dedup_attempts
            # 重新统计
            self.data["stats"]["total_attempts"] = len(dedup_attempts)
            self.data["stats"]["total_pass"] = sum(1 for a in dedup_attempts if a.get("outcome") == "PASS")
            self.data["stats"]["total_reject"] = len(dedup_attempts) - self.data["stats"]["total_pass"]
            result["dedup_attempts"] = removed

        # 1. SuccessPattern 去重合并
        templates = self.data.get("success_templates", [])
        merged_indices = set()
        for i in range(len(templates)):
            if i in merged_indices:
                continue
            for j in range(i + 1, len(templates)):
                if j in merged_indices:
                    continue
                # 计算算子重叠度
                ops_i = set(templates[i].get("typical_operators", []))
                ops_j = set(templates[j].get("typical_operators", []))
                if not ops_i or not ops_j:
                    continue
                overlap = len(ops_i & ops_j) / max(len(ops_i | ops_j), 1)
                if overlap > 0.67:  # 67% 重叠 → 合并
                    # 保留 occurrence 更多的
                    if templates[i].get("occurrence_count", 0) >= templates[j].get("occurrence_count", 0):
                        templates[i]["occurrence_count"] += templates[j].get("occurrence_count", 0)
                        templates[i]["updated_at"] = datetime.now().isoformat()
                        merged_indices.add(j)
                    else:
                        templates[j]["occurrence_count"] += templates[i].get("occurrence_count", 0)
                        templates[j]["updated_at"] = datetime.now().isoformat()
                        merged_indices.add(i)

        if merged_indices:
            new_templates = [t for idx, t in enumerate(templates) if idx not in merged_indices]
            self.data["success_templates"] = new_templates
            result["merged_patterns"] = len(merged_indices)

        # 2. ForbiddenDirection 升级 (P0: enforce 下口径对齐 n≥11 + CP 上界 ≤25%)
        _mode = direction_gate_mode()
        for d in self.data.get("forbidden_directions", []):
            if d.get("severity") == "hard":
                continue
            if d.get("has_pending_review"):
                continue  # 待复审记录不自动升级
            if _mode == "enforce":
                _cp0 = _fe_zero_failure_upper_bound
                _n = d.get("failed_attempts", 0)
                if _n >= HARD_MIN_N and _cp0(_n) <= HARD_BAR:
                    d["severity"] = "hard"
                    result["upgraded_forbidden"] += 1
            elif d.get("failed_attempts", 0) >= 3:
                d["severity"] = "hard"
                result["upgraded_forbidden"] += 1

        # 2.5. P2: hard 禁令冷却到期 → 自动降级复审 (cooldown_until 只写不读 → 激活)
        reviewed_forbidden = 0
        now = datetime.now()
        for d in self.data.get("forbidden_directions", []):
            if d.get("severity") != "hard":
                continue
            cu = d.get("cooldown_until", "")
            if not cu:
                continue  # 老记录无冷却期: 不动存量 (论文口径: legacy 按现状消费)
            try:
                if datetime.fromisoformat(cu) >= now:
                    continue
            except Exception:
                continue
            if _mode == "enforce":
                d["severity"] = "soft"
                d["has_pending_review"] = True
                d["updated_at"] = now.isoformat()
                reviewed_forbidden += 1
            # shadow/off: 只报告不降级
        result["reviewed_forbidden"] = reviewed_forbidden
        if _mode == "shadow" and reviewed_forbidden:
            result["gate_counterfactual"] = {
                "review_downgrades_would_happen": reviewed_forbidden}

        # 3. 淘汰 30 天未更新的低效用模板
        now = datetime.now()
        stale_threshold = now.isoformat()
        # 用字符串比较做近似（iso日期时间格式自然有序）
        new_templates = []
        for t in self.data.get("success_templates", []):
            updated = t.get("updated_at", "")
            if updated:
                try:
                    days_ago = (now - datetime.fromisoformat(updated)).days
                    if t.get("occurrence_count", 0) <= 1 and days_ago > 30:
                        result["archived_stale"] += 1
                        continue
                except Exception:
                    pass
            new_templates.append(t)
        self.data["success_templates"] = new_templates

        # 日志
        self._log_event("evolution", result)

        if auto_save:
            self._save()

        self._stats["evolutions"] += 1
        return result

    # ── P2 (2026-11-05): 负面记忆复审闭环 ──────────────────

    def list_pending_review(self) -> List[Dict]:
        """列出待复审的禁令 (has_pending_review=True 或 soft 但曾有 hard 证据)。"""
        return [d for d in self.data.get("forbidden_directions", [])
                if d.get("has_pending_review")]

    def resolve_review(self, direction_id: str, uphold: bool, note: str = "") -> bool:
        """复审裁决 (对标 ExpeL 的 insight upvote/removed 范式)。

        uphold=True:  维持禁令 → severity=hard, has_pending_review=False,
                      冷却刷新 (now + REVIEW_COOLDOWN_DAYS)。
        uphold=False: 翻案撤销 → severity=soft, has_pending_review=False,
                      description 加 [REVOKED] 前缀, 记录 revoked_at 与理由。
        返回: 是否找到并处理了该 direction_id。
        """
        for d in self.data.get("forbidden_directions", []):
            if d.get("direction_id") != direction_id:
                continue
            _now = datetime.now()
            d["updated_at"] = _now.isoformat()
            if uphold:
                d["severity"] = "hard"
                d["has_pending_review"] = False
                d["cooldown_until"] = (
                    _now + timedelta(days=REVIEW_COOLDOWN_DAYS)).isoformat()
            else:
                d["severity"] = "soft"
                d["has_pending_review"] = False
                if not d.get("description", "").startswith("[REVOKED]"):
                    d["description"] = f"[REVOKED] {d.get('description', '')}"
                d["revoked_at"] = _now.isoformat()
                d["revoked_note"] = note
            self._log_event("review_resolution", {
                "direction_id": direction_id, "uphold": uphold, "note": note})
            self._save()
            return True
        return False

    # ── R: Retrieval — 上下文检索 ────────────────────────

    def retrieve(
        self,
        library_context: Optional[Dict] = None,
        paradigm: str = "",
        k: int = 5,
    ) -> Dict:
        """
        R (Retrieval) 操作符: 基于当前库状态检索上下文相关记忆信号。

        对标 FactorMiner Eq.9: m_t = R(M_t, L_t)

        Parameters
        ----------
        library_context: 当前因子库状态 (来自 LibraryOrthogonalityManager 或手动构建)
            {
                "total_factors": int,
                "paradigm_coverage": Dict[str, int],
                "red_sea_level": str,       # green/elevated/warning/critical
                "n_forbidden_regions": int,
                "uncovered_paradigms": List[str],
            }
        paradigm: 指定检索范式 (为空则检索所有)
        k: 返回 top-k 条结果

        Returns
        -------
        {
            "success_templates": List[SuccessPattern],    # 可复用的成功模板
            "forbidden_directions": List[ForbiddenDirection],  # 需避开的禁止方向
            "exploration_priorities": List[Dict],          # 优先级排序的探索建议
            "llm_prompt_fragment": str,                    # 可直接注入 LLM prompt 的片段
        }
        """
        # 1. 检索成功模板
        templates = self.data.get("success_templates", [])
        if paradigm:
            templates = [t for t in templates if paradigm in t.get("pattern_id", "")]
        # v0.8: 验证等级主键排序 (jq_single > jq_composite > s5_passed > stage2_only),
        #       occurrence 次键 — 防止零验证模板靠 occ 累积顶替高验证模板
        templates.sort(
            key=lambda t: (
                VERIFICATION_RANK.get(t.get("verification_level", "stage2_only"), 0),
                t.get("occurrence_count", 0),
                t.get("success_rate", 0),
            ),
            reverse=True,
        )
        top_templates = [SuccessPattern.from_dict(t) for t in templates[:k]]

        # 2. 检索禁止方向
        directions_raw = self.data.get("forbidden_directions", [])
        # v1 兼容: 也包含旧的 forbidden_regions
        for fr in self.data.get("forbidden_regions", []):
            if paradigm and fr.get("paradigm", "") != paradigm:
                continue
            directions_raw.append({
                "direction_id": fr.get("paradigm", ""),
                "description": f"{fr.get('paradigm', '')}: {fr.get('reason', '')}",
                "severity": fr.get("severity", "soft"),
                "failed_attempts": fr.get("count", 1),
                "reason": fr.get("reason", ""),
            })

        if paradigm:
            directions_raw = [d for d in directions_raw if paradigm in d.get("description", "") or paradigm in d.get("direction_id", "")]
        directions_raw.sort(key=lambda d: (0 if d.get("severity") == "hard" else 1, -d.get("failed_attempts", 0)))
        top_directions = [ForbiddenDirection.from_dict(d) for d in directions_raw[:k]]

        # 3. 生成探索优先级 (结合 library context)
        priorities = self._compute_exploration_priorities(
            library_context or {},
            top_templates,
            top_directions,
        )

        # 4. 生成 LLM prompt 片段
        prompt_fragment = self._build_retrieval_prompt(
            top_templates, top_directions, priorities
        )

        # 5. v3 P-001: motif 级统计
        motif_success = self.get_motif_success(min_samples=3)
        motif_forbidden = self.get_motif_forbidden(min_samples=3)
        motif_rules = self.get_motif_rules()

        # 日志
        self._log_event("retrieval", {
            "paradigm": paradigm,
            "k": k,
            "templates_found": len(top_templates),
            "directions_found": len(top_directions),
            "motif_success_count": len(motif_success),
            "motif_forbidden_count": len(motif_forbidden),
        })
        self._stats["retrievals"] += 1

        return {
            "success_templates": top_templates,
            "forbidden_directions": top_directions,
            "exploration_priorities": priorities,
            "llm_prompt_fragment": prompt_fragment,
            "motif_success": motif_success,          # v3: [(motif, stats), ...]
            "motif_forbidden": motif_forbidden,       # v3: [motif_key, ...]
            "motif_rules": motif_rules,              # v3: {prefer: [...], forbid: [...]}
        }

    def _compute_exploration_priorities(
        self,
        library: Dict,
        templates: List[SuccessPattern],
        directions: List[ForbiddenDirection],
    ) -> List[Dict]:
        """计算因子探索的优先级排序"""
        # 1. 找未覆盖范式 (library)
        uncovered = library.get("uncovered_paradigms", [])
        paradigm_cov = library.get("paradigm_coverage", {})

        priorities = []
        if uncovered:
            for p in uncovered:
                priorities.append({
                    "paradigm": p,
                    "priority": "highest",
                    "reason": "完全未覆盖，新范式开拓",
                    "suggested_templates": [t.pattern_id for t in templates[:2]],
                })

        # 2. 找有成功模板但覆盖不足的范式
        for t in templates:
            paradigm = t.pattern_id.split("::")[0]
            count = paradigm_cov.get(paradigm, 0)
            if count < 5 and paradigm not in uncovered:
                priorities.append({
                    "paradigm": paradigm,
                    "priority": "high",
                    "reason": f"有成功模板(occ={t.occurrence_count})但覆盖不足({count}因子)",
                    "suggested_template": t.pattern_id,
                    "typical_operators": t.typical_operators,
                })

        # 3. Mark hard forbidden 为 blocked
        hard_forbidden_paradigms = set()
        for d in directions:
            if d.severity == "hard":
                # 从 description 中提取 paradigm
                for word in d.description.split(":"):
                    word = word.strip()
                    if word:
                        hard_forbidden_paradigms.add(word)
                        break

        # 去重 + 排序
        seen = set()
        unique_priorities = []
        for p in priorities:
            key = p.get("paradigm", "")
            if key not in seen and key not in hard_forbidden_paradigms:
                seen.add(key)
                unique_priorities.append(p)

        return unique_priorities[:10]

    def _build_retrieval_prompt(
        self,
        templates: List[SuccessPattern],
        directions: List[ForbiddenDirection],
        priorities: List[Dict],
    ) -> str:
        """构建可注入 LLM prompt 的 retrieval 片段"""
        lines = ["## 📚 Experience Memory — 历史经验检索"]

        # 成功模板
        if templates:
            lines.append(f"\n### ✅ 可复用成功模板 ({len(templates)} 个)")
            for t in templates[:3]:
                lines.append(f"- **{t.pattern_id}** (occ={t.occurrence_count}, success_rate={t.success_rate:.0%})")
                if t.typical_operators:
                    lines.append(f"  算子: {', '.join(t.typical_operators[:5])}")
                if t.lessons:
                    lines.append(f"  经验: {'; '.join(t.lessons[:2])}")

        # 禁止方向
        if directions:
            lines.append(f"\n### 🚫 禁止方向 — 避免重复 ({len(directions)} 个)")
            for d in directions[:3]:
                icon = "🔴" if d.severity == "hard" else "🟡"
                lines.append(f"- {icon} [{d.severity.upper()}] {d.description[:100]}")
                if d.prototype_expression:
                    lines.append(f"  典型表达式: `{d.prototype_expression[:80]}`")

        # 探索优先级
        if priorities:
            lines.append(f"\n### 🎯 推荐探索方向 ({len(priorities)} 个)")
            for p in priorities[:5]:
                icon = {"highest": "🔵", "high": "🟢"}.get(p.get("priority", ""), "⚪")
                lines.append(f"- {icon} **{p.get('paradigm', '')}**: {p.get('reason', '')}")

        return "\n".join(lines)

    # ═══════════════════════════════════════════════════════════

    # ── 结构化 Memory API (v2 新增) ──────────────────────

    def get_success_templates(
        self, paradigm: str = "", min_occurrence: int = 1
    ) -> List[SuccessPattern]:
        """获取成功因子模板"""
        templates = self.data.get("success_templates", [])
        if paradigm:
            templates = [t for t in templates if paradigm in t.get("pattern_id", "")]
        templates = [t for t in templates if t.get("occurrence_count", 0) >= min_occurrence]
        result = [SuccessPattern.from_dict(t) for t in templates]
        result.sort(key=lambda t: t.occurrence_count, reverse=True)
        return result

    def get_forbidden_directions_list(
        self, severity: str = ""
    ) -> List[ForbiddenDirection]:
        """获取禁止方向列表"""
        directions = self.data.get("forbidden_directions", [])
        if severity:
            directions = [d for d in directions if d.get("severity") == severity]
        result = [ForbiddenDirection.from_dict(d) for d in directions]
        result.sort(key=lambda d: d.failed_attempts, reverse=True)
        return result

    def get_evolution_log(self, n: int = 20) -> List[Dict]:
        """获取 F/E/R 操作日志"""
        log = self.data.get("evolution_log", [])
        return log[-n:]  # 最近 n 条

    def _log_event(self, event_type: str, details: Dict):
        """记录 F/E/R 事件"""
        self.data.setdefault("evolution_log", []).append({
            "event_id": f"evt_{len(self.data['evolution_log']):05d}",
            "event_type": event_type,
            "timestamp": datetime.now().isoformat(),
            "details": details,
        })
        # 限制日志长度
        if len(self.data["evolution_log"]) > 1000:
            self.data["evolution_log"] = self.data["evolution_log"][-500:]

    # ── 已存在方法 ──────────────────────────────────────
    # ── 维护操作 ──────────────────────────────────────────
    
    def get_summary(self) -> Dict:
        """获取记忆库摘要"""
        stats = self.data["stats"]
        motif_stats = self.data.get("motif_stats", {})
        motif_rules = self.data.get("motif_rules", [])
        return {
            "total_attempts": stats["total_attempts"],
            "pass_rate": (
                round(stats["total_pass"] / stats["total_attempts"], 3)
                if stats["total_attempts"] > 0 else 0
            ),
            "paradigms_tracked": list(stats.get("by_paradigm", {}).keys()),
            "toxic_patterns": len(self.data["patterns"].get("toxic_patterns", [])),
            "successful_patterns": len(self.data["patterns"].get("successful_patterns", [])),
            # v3 P-001
            "motif_tracked": len(motif_stats),
            "motif_rules": {"prefer": sum(1 for r in motif_rules if r.get("rule_type")=="prefer"),
                           "forbid": sum(1 for r in motif_rules if r.get("rule_type")=="forbid")},
            "file": str(self.path),
        }
    
    def import_from_csv(
        self,
        pool_csv_path: Path,
        mapping: Optional[Dict[str, str]] = None,
    ):
        """
        批量从 passed_factor_pool.csv 导入历史记录。

        Parameters
        ----------
        pool_csv_path: CSV 路径
        mapping: category → paradigm 映射表
        """
        import pandas as pd
        
        if not pool_csv_path.exists():
            return 0
        
        df = pd.read_csv(pool_csv_path, encoding='utf-8-sig')
        has_formula = df['formula'].notna() & (df['formula'] != '')
        df = df[has_formula]
        
        default_mapping = {
            'volume_structure': '流动性', 'liquidity_micro': '微观结构',
            'return_decomposition': '隔夜', 'momentum_dynamics': '趋势/动量',
            'price_pattern': '反转', 'volatility_structure': '波动率',
            'return_distribution': '尾部风险', 'behavioral': '行为金融',
            'information_flow': '微观结构', 'extreme_events': '尾部风险',
            'event_driven': '基本面/成长', 'multi_period': '趋势/动量',
            'relative_value': '基本面/成长', 'trend_quality': '趋势/动量',
            'growth_quality': '基本面/成长', 'mid_report_divergence': '趋势/动量',
        }
        
        actual_mapping = mapping or default_mapping
        
        imported = 0
        existing_names = {a['factor_name'] for a in self.data['attempts']}
        
        for _, row in df.iterrows():
            name = row.get('name', row.get('factor_name', ''))
            if not name or name in existing_names:
                continue
            
            formula = row.get('formula', '')
            category = row.get('category', '')
            paradigm = actual_mapping.get(category, '通用')
            status = row.get('status', 'reserve')
            icir = float(row.get('icir', row.get('daily_icir', 0))) if pd.notna(row.get('icir', row.get('daily_icir', np.nan))) else 0.0
            
            outcome = "PASS" if status == "candidate" else ("REJECT" if status == "failed" else "WEAK")
            
            self.record(
                factor_name=name,
                formula=formula,
                paradigm=paradigm,
                category=category,
                icir=icir,
                outcome=outcome,
            )
            imported += 1
        
        return imported


# ── 便捷函数 ──────────────────────────────────────────────

_default_memory: Optional[ExperienceMemory] = None


def get_memory() -> ExperienceMemory:
    """获取全局单例 ExperienceMemory"""
    global _default_memory
    if _default_memory is None:
        _default_memory = ExperienceMemory()
    return _default_memory


# ── 测试 ──────────────────────────────────────────────────
if __name__ == "__main__":
    mem = ExperienceMemory()
    
    # 记录一些模拟数据
    mem.record(
        factor_name="test_momentum_v1",
        formula="ts_delta(close, 20) / ts_std(close, 20)",
        paradigm="趋势/动量",
        category="momentum_dynamics",
        fri_score=0.65,
        fri_grade="A",
        icir=0.45,
        outcome="PASS",
        tags=["momentum", "cross_section"],
        lessons=["20日动量在 large_dominant 下表现好"],
    )
    
    mem.record(
        factor_name="test_liquidity_fail",
        formula="ts_rank(volume, 20) * ts_corr(close, volume, 10)",
        paradigm="流动性",
        category="volume_structure",
        fri_score=0.28,
        fri_grade="C",
        icir=0.12,
        outcome="REJECT",
        tags=["volume", "high_turnover"],
    )
    
    # 检索
    print("=" * 60)
    print("Experience Memory 测试")
    print("=" * 60)
    
    print(f"\n摘要: {mem.get_summary()}")
    
    print(f"\n动量范式最佳因子:")
    for s in mem.get_best_in_paradigm("趋势/动量", limit=3):
        print(f"  - {s['factor_name']}: FRI={s['fri']['score']:.3f}, ICIR={s['icir']:.3f}")
    
    print(f"\nLLM 上下文 (动量范式):")
    ctx = mem.get_llm_context(paradigm="趋势/动量")
    print(ctx)
    
    print(f"\n范式统计:")
    for p, s in mem.get_paradigm_stats().items():
        print(f"  {p}: {s['total']} 次, {s['pass']} 通过, avg FRI={s['avg_fri']:.3f}")
