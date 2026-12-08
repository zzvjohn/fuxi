"""Independent Fuxi research kernel. No legacy runtime or market IO at import."""

# v2.0 产品定版（2026-10-18）：kernel 语义版本随之定为 2.0.0。
# v2.1 功能增量（2026-10-20）：慢循环落地 + E1 单调性/适用性/regime/市值分段 + 预算提速。
# v2.2 功能增量（2026-10-21）：量纲语法系统 types_core + GFlowNet 生产臂（第 6 臂）+ factor_mining 旁挂库。
# v2.3 功能增量（2026-10-30）：E3 三层基线（同 archetype 匹配控制 + 随机零分布 + 绝对超额）+
# 裸字段 raw_level_exposure 拦截 + JQ 导出修复（collections.Mapping 兼容 / factor_ranks 回退）。
# v2.4 功能增量（2026-10-30）：研究池 native64 行式(64 只/1212 sessions) → fullmarket_columnar_2025d
# 列式闭环(执行侧 5169 只/485 sessions)；unified_runner 接入 fuxi.columnar_snapshot.1；
# 治理容量 max_memory_mb 2048→12288 且候选串行（并行池峰值 7609 MiB → 串行 913.7 MiB）；
# JQ 编译器缺陷修复：D1 factor_ranks 六位取整压平并列、D3 报单未整手归一化、
# D2 turnover 改换手轮次口径（one_way=distance/2，不再恒砍半）。
# v2.5 语义修正（2026-10-31）：成交价模型去掉 tick 单向量化。原实现在 slippage_bps 之后按
# ROUND_CEILING(买)/ROUND_FLOOR(卖) 对齐 0.01 最小变动价位，对 2–4 元小盘股把声明的
# 5bp 放大成 25–55bp 的强制逆向价（全市场窗口实测 40.1bp/边、负值 0 笔），使
# cost_multiplier 压力档失效、绝对收益被低估 20–36pp。改为按 1/100 tick 记录成交均价
# （市价单成交价是当日印花的量加权均价，不必落在最小变动价位上），账户新增结构化字段
# execution_price_model 供新旧读数在数据层区分。E1/E2 不受影响，E3/E4 的全部绝对读数重算。
# v2.6 成本口径修正（2026-10-31）：聚宽侧 5bp 主动冲击从「平台滑点」改为「金额台账」。
# 实测日线 09:30 撮合成交价恒等于开盘价（ff6fec7f 真实回传 950/950 笔，隐含滑点
# 0.0000bp）；一跳在本策略实际价位折合 15-53bp，10bp 小于一跳即被 0.01 格点抹平——
# 价格维度表达不了 5bp，set_slippage 只能给出 0 或 ≥一跳。改为：平台滑点置 0，
# 每笔成交按「成交额 × slippage_bps」计入 IMPACT_RESERVE，从可投资本金永久扣除；
# 导出行同时输出 nav（毛）与 nav_net（补成本后）。JQ 与本地研究引擎至此同成本口径。
# v2.6.1 研究侧修正（2026-10-31）：零分布身份补引擎版本 + 并列平台可测量。
# ① e3_baseline.null_key 原 key 只含 snapshot/execution/NULL_SEED/count/top_n/rebalance/窗口，
#    不含引擎；成交价模型一变，同一 key 下缓存的就是另一台引擎算出的零分布，E3 的 null floor
#    会静默拿两代引擎的账户比绝对收益。现把 __version__ 纳入 key。
# ② 新增 e3_baseline.tie_expansion + E3 diagnostics.selection_identifiability：并列平台能把
#    声明 top_n=6 扩成 128 只（实测 68cedf84 min/med/max=6/128/293），换 tie-break 种子
#    全窗口总收益 -16.2%~+96.3%。此项目前只记录、不改判定。
# v2.7.0 持仓数登记（2026-10-31）：top_n 从自由参数降级为登记参数。
# ① 新模块 fuxi_v1/holdings.py：池级登记值 = clamp(max(B1 容量, B3 检出), 1, n_cap)，两条
#    约束都不读候选回测收益。B1 = AUM/(参与率上限 × ADV 中位)；B3 = 使一期等权组合超额
#    均值的 z 置信半宽 ≤ 目标效应/2 的最小 n，模型 sd(n)=σ_active·√((1+(n-1)ρ_active)/n)，
#    并显式报告 ρ 地板——目标低于 z·σ·√ρ/√T 时任何 n 都达不到（本快照实测 0.230%/期）。
#    登记记录含全部输入与 registration_hash，落盘为唯一事实源。
# ② B2 并列分辨率留在候选级：R 分辨率 / A 相对平台 / B 绝对广度 三判据各有界，替换原先
#    只有 max>top_n 的宽松读法；E3 diagnostics.selection_identifiability 升为三判据读数。
#    只补 B 是因为相对倍数无上界：top_n 接近池规模时退化账户比值趋近 1，判据失效。
# ③ E3 diagnostics.holdings_registration + diagnostics.top_n_band。开关
#    FUXI_TOP_N_PROTOCOL / FUXI_TOP_N_BAND 均取 off|note|enforce，默认分别为 note / off；
#    默认只记录不改判定，enforce 下登记不符 / 平台不可识别 / 带不稳定 → reject(protocol)。
#    登记记录由 FUXI_TOP_N_REGISTRATION_FILE 指向；未设置时该诊断为缺省，不是"通过"。
# 注意与 data/version_registry.json 的 v0.7.x 工程批次账本是两个坐标系：
# 本文件 __version__ 是产品版本，v0.7.x 是内部逐批编号；详见 ARCHITECTURE.md 第 1.3 节。
__version__ = "2.7.0"
