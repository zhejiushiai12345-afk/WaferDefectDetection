# 实验运行日志（EXPERIMENTS.md）

> 对应 `docs/SPEC.md` (v2.2) 与 `docs/TASKS.md` 第 7 节。
> 规则：不要把短程试跑当正式实验，不删除失败记录。报告中只使用可追踪到正式 run 的结果。测试集结果在 D6 统一开封前严禁查看或用于调参。

## 1. D1–D2 数据核验、划分冻结与决策记录

| 日期 | 决策/发现 | 依据（仅训练/验证/资源） | 影响任务与配置 | 负责人 | 解决状态 |
|---|---|---|---|---|---|
| 2026-12-09 | 初始化本地仓库 + Google Drive (`WaferDefectDetection_Drive`) + Colab `agy` 协同架构 | SPEC v2.2 §8 契约 | 全仓骨架、`AGENTS.md`、`colab-runner` 技能 | 全模块 | 已完成 |
| 2026-12-09 | 原始 MixedWM38 导入审计：总样本 `38,015` 张 `(52,52)`，38 个精细类；官方修正版 `C2..C9` 已对齐 `[C,D,EL,ER,L,NF,S,R]`（`NF`=149 张均值失效率 83.15%，`R`=866 张均值失效率 46.38%）；捕获 105 张真实少数类样本（97 `R` + 8 `NF`）含 214 个值为 `3` 的失效晶粒量化溢出像素，导入时规范化映射 `3→2` 并固化至 `data/raw.npz`（指纹 `fedda62cc26cdb67`） | D1 原始数据字段与取值审计 (`UT-01`) | `src/dataset.py`、`data/raw.npz` | 模块 A | 已冻结 |
| 2026-12-09 | 重复图哈希分组与两套固定划分 (`seed=42`)：检出唯一矩阵 `36,991` 张（重复样本 `1,024` 张，跨类标签冲突 `0` 张），同哈希同组分配确保零跨集泄漏。`standard.json`: `30411 / 3802 / 3802`；`comp_gen.json`: `9011 / 2102 / 3802`（未见 3+4 阶测试样本 `1,700` 张） | SPEC v2.2 §2.1–2.2 (`UT-01`) | `splits/standard.json`、`splits/comp_gen.json` | 模块 A/B | 已冻结 |
| 2026-12-09 | 类权重向量核验（`min(15, sqrt(N_neg/N_pos))`，仅原始 train）：`standard` = `[C:1.3871, D:1.4723, EL:1.3871, ER:1.4723, L:1.0545, NF:15.0, S:1.0004, R:6.5534]`；`comp_gen` = `[C:2.1522, D:2.1522, EL:2.1522, ER:2.1522, L:2.0015, NF:8.6442, S:2.0015, R:3.4672]` | SPEC v2.2 §3.3 (`UT-04`) | `configs/A2.json`、`configs/B1..B3.json` | 模块 A | 待 D2 短程试跑最终确认 |
| 2026-12-09 | 离线二阶配对合成池预生成与质检（`ratio=0.25`, `max_area=1`, `seed=42`）：由 `comp_gen.train` 单缺陷生成 `2,253` 对（13 类均匀分布各 173–174 对），**100% 严格有效区一致 (`strict_match=2253`, `iou_fallback=0`)**，平均每对 B3 滤除孤立单点噪声 `77.98` 像素，Scratch 形貌保护开启 | SPEC v2.2 §4 (`UT-02/03`) | `synthetic/pairs.jsonl`、`B2.npz`、`B3.npz` | 模块 B | 已完成预生成 |

## 2. 实验运行流水表

格式：`run_id | experiment_id | priority | git_commit | data/split_fingerprint | config_path | arch | seed | max_steps/actual_steps | GPU/耗时/CU | val指标(Macro-AP/Raw-EMR) | checkpoint | test结果路径（冻结后） | status | 异常/失败原因`

| run_id | experiment_id | priority | git_commit | split_fingerprint | config_path | arch | seed | steps | GPU/耗时/CU | val指标 | checkpoint | test结果 | status | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
