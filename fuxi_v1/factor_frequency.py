"""因子频次属性读取器（C2，2026-10-26）。

只读 merge ``data/unified_factor_pool_frequency.csv``（P2d 产出）的频次属性，
供多因子合成阶段按因子名查询 ``preferred_horizon / segment / half_life_days /
ic_h1..ic_h20``。此步只读，不反向写回 ``unified_factor_pool.csv``。

注意：因子池的 ``name`` 是人工语义命名，与候选的 ``candidate_id``（内容寻址
哈希）属两套命名体系，无可靠自动映射 key。因此本读取器的定位是「按 name 查
因子池」，供合成阶段显式引用已知因子；settle_candidate 阶段不据此做候选匹配。
"""
import csv
from pathlib import Path

DEFAULT_PATH = Path("e:/quant/data/unified_factor_pool_frequency.csv")

# P2d 落库的频次属性字段（merge 目标）。
FREQUENCY_FIELDS = (
    "preferred_horizon", "segment", "half_life_days",
    "ic_decay_lambda", "ic_h1", "ic_h2", "ic_h5", "ic_h10", "ic_h20",
)

# 数值型字段（空串/None 保留 None）；half_life_days 的 "inf" 映射为 float("inf")。
_NUMERIC_FIELDS = {"ic_decay_lambda", "ic_h1", "ic_h2", "ic_h5", "ic_h10", "ic_h20"}


def _to_float(raw):
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _to_int(raw):
    val = _to_float(raw)
    if val is None:
        return None
    return int(val)


def _parse_attrs(row):
    attrs = {}
    for f in FREQUENCY_FIELDS:
        raw = row.get(f)
        if f == "preferred_horizon":
            attrs[f] = _to_int(raw)
        elif f == "half_life_days":
            text = (str(raw).strip() if raw is not None else "")
            if text.lower() in {"inf", "infinity", "∞"}:
                attrs[f] = float("inf")
            else:
                attrs[f] = _to_float(raw)
        elif f in _NUMERIC_FIELDS:
            attrs[f] = _to_float(raw)
        else:
            attrs[f] = raw if raw not in (None, "") else None
    return attrs


def load(path=DEFAULT_PATH):
    """加载因子频次表为 ``{name: {frequency fields}}``。

    CSV 带 UTF-8 BOM，用 ``utf-8-sig`` 读取；缺列/缺文件安全降级（返回空表），
    不抛异常——读取器定位是只读辅助，不得因缺文件阻断生产闭环。
    """
    path = Path(path)
    table = {}
    if not path.exists():
        return table
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            name = (row.get("name") or "").strip()
            if not name:
                continue
            table[name] = _parse_attrs(row)
    return table


def lookup(name, table=None):
    """查询单个因子的频次属性；未命中返回 ``None``。"""
    if table is None:
        table = load()
    return table.get(name)


def all_factors(table=None):
    """返回全部 ``(name, attrs)`` 列表（按 name 排序，确定性）。"""
    if table is None:
        table = load()
    return sorted(table.items())


def ic_curve(attrs):
    """从属性 dict 取 ``{horizon: ic}`` 曲线（ic_h1..ic_h20，None 跳过）。"""
    if not attrs:
        return {}
    out = {}
    for h in (1, 2, 5, 10, 20):
        v = attrs.get("ic_h%d" % h)
        if v is not None:
            out[h] = v
    return out
