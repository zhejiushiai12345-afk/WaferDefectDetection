# 实验运行日志（EXPERIMENTS.md）

> 对应 `docs/SPEC.md` (v2.2) 与 `docs/TASKS.md` 第 7 节。
> 规则：不要把短程试跑当正式实验，不删除失败记录。报告中只使用可追踪到正式 run 的结果。测试集结果在 D6 统一开封前严禁查看或用于调参。

## 1. D1–D6 数据核验、划分冻结与决策记录

| 日期 | 决策/发现 | 依据（仅训练/验证/资源） | 影响任务与配置 | 负责人 | 解决状态 |
|---|---|---|---|---|---|
| 2026-12-09 | 初始化本地仓库 + Google Drive (`WaferDefectDetection_Drive`) + Colab `agy` 协同架构 | SPEC v2.2 §8 契约 | 全仓骨架、`AGENTS.md`、`colab-runner` 技能 | 全模块 | 已完成 |
| 2026-12-09 | 原始 MixedWM38 导入审计：总样本 `38,015` 张 `(52,52)`，38 个精细类；官方修正版 `C2..C9` 已对齐 `[C,D,EL,ER,L,NF,S,R]`（`NF`=149 张均值失效率 83.15%，`R`=866 张均值失效率 46.38%）；捕获 105 张真实少数类样本（97 `R` + 8 `NF`）含 214 个值为 `3` 的失效晶粒量化溢出像素，导入时规范化映射 `3→2` 并固化至 `data/raw.npz`（指纹 `fedda62cc26cdb67`） | D1 原始数据字段与取值审计 (`UT-01`) | `src/dataset.py`、`data/raw.npz` | 模块 A | 已冻结 |
| 2026-12-09 | 重复图哈希分组与两套固定划分 (`seed=42`)：检出唯一矩阵 `36,991` 张（重复样本 `1,024` 张，跨类标签冲突 `0` 张），同哈希同组分配确保零跨集泄漏。`standard.json`: `30411 / 3802 / 3802`；`comp_gen.json`: `9011 / 2102 / 3802`（未见 3+4 阶测试样本 `1,700` 张） | SPEC v2.2 §2.1–2.2 (`UT-01`) | `splits/standard.json`、`splits/comp_gen.json` | 模块 A/B | 已冻结 |
| 2026-12-09 | 类权重向量核验（`min(15, sqrt(N_neg/N_pos))`，仅原始 train）：`standard` = `[C:1.3871, D:1.4723, EL:1.3871, ER:1.4723, L:1.0545, NF:15.0, S:1.0004, R:6.5534]`；`comp_gen` = `[C:2.1522, D:2.1522, EL:2.1522, ER:2.1522, L:2.0015, NF:8.6442, S:2.0015, R:3.4672]` | SPEC v2.2 §3.3 (`UT-04`) | `configs/A2.json`、`configs/A4.json`、`configs/B1..B5.json` | 模块 A | 已冻结 |
| 2026-12-09 | 离线二阶配对合成池预生成与质检（`ratio=0.25`, `max_area=1`, `seed=42`）：由 `comp_gen.train` 单缺陷生成 `2,253` 对（13 类均匀分布各 173–174 对），**100% 严格有效区一致 (`strict_match=2253`, `iou_fallback=0`)**，平均每对 B3 滤除孤立单点噪声 `77.98` 像素，Scratch 形貌保护开启 | SPEC v2.2 §4 (`UT-02/03`) | `synthetic/pairs.jsonl`、`B2.npz`、`B3.npz` | 模块 B | 已冻结 |
| 2026-12-09 | 扩展 P1/P2 实验（`A3/A4` DC-Net、`A5` Focal、`B4` Mixup、`B5` CutMix）在开封测试集前全部预登记并完成 B4/B5 2,253 条离线等量清单对齐（`shortfall=0`，实际每轮无放回抽样 9,011/11,264，B4/B5 累计抽中增强样本均严格为 `53,947`） | SPEC v2.2 §6 等量消融审查修正 | `configs/A3..A5.json`、`B4..B5.json`、`b4_mixup_pairs.jsonl`、`b5_cutmix_pairs.jsonl` | 模块 A/B | 已冻结 |
| 2026-12-09 | 完成全部 10 组正式模型（P0+P1+P2）训练后先锁定 `frozen_registry.json` (`locked_for_test`)，统一开封评估 `standard.test` (3,802 样本 × 3 种解码模式)，随后冻结为 `status="frozen"` 并生成 8 例测试演示集 `assets/demo_cases.json` | SPEC v2.2 §5.2、§6、§9 | `results/frozen_registry.json`、`assets/demo_cases.json` | 模块 C | 已冻结 |

## 2. 实验运行流水表

格式：`run_id | experiment_id | priority | git_commit | split_fingerprint | config_path | arch | seed | steps | GPU/耗时 | val指标 | checkpoint | test结果 | status | 备注`

| run_id | experiment_id | priority | git_commit | split_fingerprint | config_path | arch | seed | steps | GPU/耗时 | val指标 | checkpoint | test结果 | status | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `probe_d2_bench` | A1 | P0 | `a2d630e` | `6fc8675b753cf289` | `configs/A1.json` | resnet18 | 42 | 100/100 | Tesla T4 / 39.88s | AP=0.9327 / rawEMR=0.3919 | `results/A1/seed42/probe_d2_bench/best.pth` | N/A | completed | D2 短程吞吐试跑（非正式） |
| `run_20261209_094218` | A1 | P0 | `a2d630e` | `6fc8675b753cf289` | `configs/A1.json` | resnet18 | 42 | 3094/7140 | Tesla T4 / 1047.14s | AP=0.9992 / rawEMR=0.9742 | `results/A1/seed42/run_20261209_094218/best.pth` | N/A | running | Colab T4 中途断线（保留中断记录） |
| `run_20261209_100924` | A1 | P0 | `a2d630e` | `6fc8675b753cf289` | `configs/A1.json` | resnet18 | 42 | 2380/7140 | Tesla T4 / 761.25s | AP=0.9992 / rawEMR=0.9792 | `results/A1/seed42/run_20261209_100924/best.pth` | N/A | running | Colab T4 中途断线（保留中断记录） |
| `run_20261209_102042` | A1 | P0 | `a2d630e` | `6fc8675b753cf289` | `configs/A1.json` | resnet18 | 42 | 7140/7140 | NVIDIA L4 / 1016.1s | AP=0.9988 / rawEMR=0.9700 | `results/A1/seed42/run_20261209_102042/best.pth` | `results/A1/seed42/run_20261209_102042/metrics_test.csv` | completed | 正式 P0 冻结运行；Test EMR raw/con=0.9782/0.9821, 3+4阶=0.9582/0.9735 |
| `run_20261209_103741` | A2 | P0 | `a2d630e` | `6fc8675b753cf289` | `configs/A2.json` | resnet18 | 42 | 7140/7140 | NVIDIA L4 / 1018.72s | AP=0.9990 / rawEMR=0.9592 | `results/A2/seed42/run_20261209_103741/best.pth` | `results/A2/seed42/run_20261209_103741/metrics_test.csv` | completed | 正式 P0 冻结运行；Test EMR raw/con=0.9627/0.9805, 3+4阶=0.9547/0.9724 |
| `run_20261209_112608` | A3 | P1 | `681c43e` | `6fc8675b753cf289` | `configs/A3.json` | dcnet | 42 | 7140/7140 | NVIDIA L4 / 168.5s | AP=0.9978 / rawEMR=0.9605 | `results/A3/seed42/run_20261209_112608/best.pth` | `results/A3/seed42/run_20261209_112608/metrics_test.csv` | completed | 正式 P1 冻结运行（DC-Net）；Test EMR raw/con=0.9682/0.9763, 3+4阶=0.9553/0.9700 |
| `run_20261209_112859` | A4 | P1 | `681c43e` | `6fc8675b753cf289` | `configs/A4.json` | dcnet | 42 | 7140/7140 | NVIDIA L4 / 168.31s | AP=0.9983 / rawEMR=0.9474 | `results/A4/seed42/run_20261209_112859/best.pth` | `results/A4/seed42/run_20261209_112859/metrics_test.csv` | completed | 正式 P1 冻结运行（DC-Net）；Test EMR raw/con=0.9584/0.9669, 3+4阶=0.9418/0.9535 |
| `run_20261209_113416` | A5 | P2 | `681c43e` | `6fc8675b753cf289` | `configs/A5.json` | resnet18 | 42 | 7140/7140 | NVIDIA L4 / 1015.19s | AP=0.9992 / rawEMR=0.9666 | `results/A5/seed42/run_20261209_113416/best.pth` | `results/A5/seed42/run_20261209_113416/metrics_test.csv` | completed | 正式 P2 冻结运行（Focal gamma=2.0）；Test EMR raw/con=0.9724/0.9774, 3+4阶=0.9506/0.9724 |
| `run_20261209_090129` | B1 | P0 | `a2d630e` | `4bc5da55f847e321` | `configs/B1.json` | resnet18 | 42 | 2130/2130 | Tesla T4 / 746.18s | AP=0.9996 / rawEMR=0.9772 | `results/B1/seed42/run_20261209_090129/best.pth` | `results/B1/seed42/run_20261209_090129/metrics_test.csv` | completed | 正式 P0 冻结运行；Test EMR raw/con=0.8567/0.9153, 3+4阶=0.7006/0.8253 |
| `run_20261209_091358` | B2 | P0 | `a2d630e` | `4bc5da55f847e321` | `configs/B2.json` | resnet18 | 42 | 2130/2130 | Tesla T4 / 746.84s | AP=0.9984 / rawEMR=0.9715 | `results/B2/seed42/run_20261209_091358/best.pth` | `results/B2/seed42/run_20261209_091358/metrics_test.csv` | completed | 正式 P0 冻结运行（2,253 直接并集）；Test EMR raw/con=0.7664/0.8151, 3+4阶=0.5100/0.6112 |
| `run_20261209_092627` | B3 | P0 | `a2d630e` | `4bc5da55f847e321` | `configs/B3.json` | resnet18 | 42 | 2130/2130 | Tesla T4 / 745.86s | AP=0.9986 / rawEMR=0.9624 | `results/B3/seed42/run_20261209_092627/best.pth` | `results/B3/seed42/run_20261209_092627/metrics_test.csv` | completed | 正式 P0 冻结运行（2,253 去噪并集）；Test EMR raw/con=0.7735/0.8540, 3+4阶=0.5341/0.6959 |
| `run_20261209_111251` | B4 | P1 | `681c43e` | `4bc5da55f847e321` | `configs/B4.json` | resnet18 | 42 | 2130/2130 | NVIDIA L4 / 318.24s | AP=0.9993 / rawEMR=0.9686 | `results/B4/seed42/run_20261209_111251/best.pth` | `results/B4/seed42/run_20261209_111251/metrics_test.csv` | completed | 正式 P1 冻结运行（2,253 离线Mixup，抽中53,947）；Test EMR raw/con=0.8830/0.9074, 3+4阶=0.7665/0.8159 |
| `run_20261209_111811` | B5 | P2 | `681c43e` | `4bc5da55f847e321` | `configs/B5.json` | resnet18 | 42 | 2130/2130 | NVIDIA L4 / 320.02s | AP=0.9949 / rawEMR=0.9234 | `results/B5/seed42/run_20261209_111811/best.pth` | `results/B5/seed42/run_20261209_111811/metrics_test.csv` | completed | 正式 P2 冻结运行（2,253 离线CutMix，抽中53,947）；Test EMR raw/con=0.7496/0.8411, 3+4阶=0.5165/0.7047 |
| `run_20261209_124737` | B2_real_resample | diagnostic_post_d6 | `6e3feba` | `4bc5da55f847e321` | `configs/B2_real_resample.json` | resnet18 | 42 | 2130/2130 | Tesla T4 / 709.58s | AP=0.9995 / rawEMR=0.9705 | `results/B2_real_resample/seed42/run_20261209_124737/best.pth` | `results/B2_real_resample/seed42/run_20261209_124737/metrics_test.csv` | completed | D6后事后诊断对照（独立登记于 `diagnostic_registry.json`，2,253 真实二阶替换，抽中53,947）；Test EMR raw/con=0.8282/0.9161, 3+4阶=0.6435/0.8300 |

## 3. 统一测试集最终指标汇总（`standard.test`, n=3,802; 其中 3 阶 n=1,300, 4 阶 n=400, 3+4 阶 n=1,700）

| 实验 | Macro-AP | Overall EMR (raw / thr / thr+con) | 3阶 EMR (raw / thr+con) | 4阶 EMR (raw / thr+con) | 未见 3+4阶 EMR (raw / thr+con) | Macro-F1 (raw / thr+con) | NF F1 (raw / thr+con) | R F1 (raw / thr+con) | S F1 (thr+con) |
|---|---|---|---|---|---|---|---|---|---|
| A1 | 0.9975 | 97.82% / 98.21% / 98.21% | 96.62% / 97.85% | 93.25% / 95.75% | 95.82% / 97.35% | 98.63% / 98.74% | 93.33% / 93.75% | 98.85% / 98.84% | 99.47% |
| A2 | 0.9977 | 96.27% / 97.90% / 98.05% | 95.92% / 97.54% | 94.00% / 96.25% | 95.47% / 97.24% | 97.27% / 98.25% | 85.71% / 90.91% | 97.75% / 98.25% | 99.63% |
| A3 | 0.9971 | 96.82% / 97.61% / 97.63% | 95.62% / 97.15% | 95.25% / 96.50% | 95.53% / 97.00% | 97.64% / 98.44% | 88.24% / 93.75% | 97.65% / 97.65% | 99.40% |
| A4 | 0.9973 | 95.84% / 96.45% / 96.69% | 94.54% / 95.31% | 93.00% / 95.50% | 94.18% / 95.35% | 96.42% / 98.35% | 78.95% / 93.75% | 98.25% / 98.25% | 99.00% |
| A5 | 0.9981 | 97.24% / 97.69% / 97.74% | 96.00% / 97.46% | 92.00% / 96.50% | 95.06% / 97.24% | 98.15% / 98.09% | 90.91% / 90.91% | 98.25% / 97.04% | 99.47% |
| B1 | 0.9969 | 85.67% / 91.48% / 91.53% | 80.31% / 90.15% | 36.75% / 57.75% | 70.06% / 82.53% | 96.41% / 97.63% | 93.75% / 93.75% | 98.84% / 98.84% | 96.21% |
| B2 | 0.9938 | 76.64% / 81.46% / 81.51% | 66.23% / 76.92% | 1.50% / 9.75% | 51.00% / 61.12% | 94.27% / 95.98% | 93.75% / 96.77% | 98.86% / 99.42% | 85.59% |
| B3 | 0.9939 | 77.35% / 85.27% / 85.40% | 67.77% / 82.15% | 6.75% / 28.75% | 53.41% / 69.59% | 94.86% / 96.37% | 93.75% / 93.75% | 100.00% / 98.25% | 93.06% |
| B4 | 0.9961 | 88.30% / 90.72% / 90.74% | 84.23% / 88.31% | 52.00% / 59.75% | 76.65% / 81.59% | 96.81% / 97.47% | 93.75% / 93.75% | 98.84% / 98.84% | 96.10% |
| B5 | 0.9861 | 74.96% / 83.40% / 84.11% | 61.00% / 77.69% | 21.25% / 47.00% | 51.65% / 70.47% | 93.41% / 95.48% | 93.75% / 93.75% | 98.84% / 98.25% | 96.73% |
