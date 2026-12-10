# WaferDefectDetection & WaferScope (v2.2)

基于深度学习的混合型晶圆图缺陷模式识别与低阶合成泛化研究系统（MixedWM38 8维多标签识别 + WaferScope Streamlit 分析平台）。

## 队友快速查收导览

如果你只需要**查阅项目方案、实验结论和图表**，直接在 GitHub 网页端按以下顺序浏览即可（无需配置 Python 环境）：

| 查收目标 | 推荐阅读入口 | 说明 |
| :--- | :--- | :--- |
| 全周期演进时间线 | [`docs/PROJECT_EVOLUTION_TIMELINE.md`](docs/PROJECT_EVOLUTION_TIMELINE.md) | 从立项计划书、v2.0→v2.2 纠偏、D1–D6 冻结到局部移植与二因子归因的全程演进梳理 |
| 项目背景与立项方案 | [`docs/计划书.docx`](docs/计划书.docx) / [`docs/PRD.md`](docs/PRD.md) | 课程计划书原稿与产品需求规范 |
| 技术方案与任务拆解 | [`docs/SPEC.md`](docs/SPEC.md) / [`docs/TASKS.md`](docs/TASKS.md) | 数据划分、模型与评测协议、分工清单 |
| 全部实验流水与最终测试指标 | [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | 10 组预注册冻结模型（A1–A5、B1–B5）、4 组 D6 后诊断/延拓对照与 6 组代理实验汇总 |
| 深度误差分析与因果归因报告 | [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md) | 逐样本误差分解、域偏移定量审计、局部前景移植审计及 `B2 → B6_full_or_all13 → B6_local_all13` 二因子因果归因 |
| 结果图表与汇总 CSV | [`results/error_analysis/`](results/error_analysis/) / [`results/proxy_ls_eval/`](results/proxy_ls_eval/) | 含 13 组合局部移植拼图（`local_transplant_gallery_*.png`）、[`ls_prototype_gallery.png`](results/error_analysis/ls_prototype_gallery.png) 及全部配对统计 CSV |
| 冻结与诊断模型注册表 | [`results/frozen_registry.json`](results/frozen_registry.json) / [`results/diagnostic_registry.json`](results/diagnostic_registry.json) | 严格区分 D6 预注册冻结模型（10 组）与 D6 后诊断对照模型（4 组） |

> **如何本地查看代码 / 离线运行测试**：
> - 克隆仓库（或点击网页右上角 `Code → Download ZIP` 下载压缩包）：
>   ```bash
>   git clone https://github.com/zhejiushiai12345-afk/WaferDefectDetection.git
>   cd WaferDefectDetection
>   pip install -r requirements.txt
>   pytest -q
>   ```
> - **关于大文件说明**：为保持仓库轻量（< 8 MB），原始数据集 `data/raw.npz`、合成样本 `.npz` 及模型权重 `best.pth` **不包含在 Git 仓库中**，统一存放于共享网盘 / Google Drive（`WaferDefectDetection_Drive`）。如需本地运行完整推理或复现训练，请联系仓库维护者获取共享目录链接。

---

- 全周期演进时间线：[docs/PROJECT_EVOLUTION_TIMELINE.md](docs/PROJECT_EVOLUTION_TIMELINE.md)
- 产品与实验规范：[docs/PRD.md](docs/PRD.md) ｜ [docs/SPEC.md](docs/SPEC.md) ｜ [docs/TASKS.md](docs/TASKS.md)
- 实验流水记录：[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
- 误差与域偏移分析：[docs/ERROR_ANALYSIS.md](docs/ERROR_ANALYSIS.md)
- Agent 协同规范：[AGENTS.md](AGENTS.md) ｜ Colab 技能：[.agents/skills/colab-runner/SKILL.md](.agents/skills/colab-runner/SKILL.md)

---

## 1. 本地 + Google Drive + Colab (`agy`) 协同工作流

1. **存储分离契约**：
   - **Git 仓库**：仅保存源代码、`configs/`、`splits/`、`run_queue.json`、`results/frozen_registry.json` 与文档。
   - **Google Drive**（本地挂载为 `G:\我的云端硬盘\WaferDefectDetection_Drive`，Colab 挂载为 `/content/drive/MyDrive/WaferDefectDetection_Drive`）：保存 `data/raw.npz`、`synthetic/{B2,B3}.npz` 及 `results/<ID>/seed<SEED>/<RUN_ID>/best.pth` 等大文件产物。
2. **Colab 云端训练与 `agy` 交互**：
   - 在 Google Colab 打开 `WaferDefectDetection_Colab.ipynb`（对应 `notebooks/colab_bootstrap.ipynb`），运行前两个单元格完成 Drive 挂载与 `/content/WaferDefectDetection` 代码拉取。
   - 打开 Colab 终端运行 `cd /content/WaferDefectDetection && agy`，内置的 Antigravity CLI 会自动加载 `AGENTS.md` 与 `colab-runner` 技能。
   - 若远程仓库尚未建立，可在本地运行 `python scripts/export_bundle.py` 将当前 Git 提交一键打包至 `G:\我的云端硬盘\WaferDefectDetection_Drive\repo.bundle` 供 Colab 直接克隆。

---

## 2. 标准 CLI 契约

```bash
# 1. 下载/导入并校验 MixedWM38，冻结 standard 与 comp_gen 两套划分 (D1)
python -m src.dataset --download --seed 42

# 2. 生成离线配对合成二阶样本 B2 (直接并集) 与 B3 (去噪并集) (D2-D3)
python -m src.augment --split splits/comp_gen.json --ratio 0.25 --seed 42

# 3. 单实验训练或按队列串行批跑 (Colab GPU)
python -m src.train --config configs/A1.json
python -m src.run_queue --queue run_queue.json

# 4. 统一评估（D5 仅跑 --split val；D6 冻结后统一开封 --split test）
python -m src.evaluate --checkpoint results/A2/seed42/<run_id>/best.pth --split val

# 5. 启动本地 WaferScope 演示平台 (CPU 离线运行)
streamlit run app.py

# 6. 运行自动化验收测试 (UT-01 ~ UT-05 + 扩展与局部移植测试)
pytest -q
```

---

## 3. 项目结项摘要与归档索引（2026-12-10 已封存）

### 核心实验结论（`standard.test`, n=3,802；未见三、四阶 n=1,700）

- **全类别基准（Group A）**：`A1`（ResNet-18 + BCE）与 `A2`（ResNet-18 + Weighted BCE）在 `val_threshold+constraint` 下 Overall EMR 分别达 **`98.21%`** 与 **`98.05%`**（三、四阶 `97.35%` / `97.24%`）；轻量化 `DC-Net`（`A3/A4`）与 `Focal`（`A5`）均稳定在 `96.69%–97.74%`。
- **低阶向高阶组合泛化（Group B，仅低阶训练与验证）**：
  - 冻结阈值 + 约束解码下，真实二阶重采样对照 **`B2_real_resample`** 达 **`83.00%`**（`B1` 无增强 `82.53%`，`B4` Mixup `81.59%` / `raw@0.5` 最优 **`76.65%`**）；
  - 传统整图 OR（`B2`: `61.12%`、`B3`: `69.59%`）因双源背景噪点叠加导致严重过密域偏移（`fail_ratio` `44.0%` vs 真实 `30.5%`），造成四阶 `S` 大面积漏报；
  - **局部前景移植与二因子归因闭环**：在完全相同的 2,253 对多样化源图上，局部前景移植（`B6_local_all13`: `75.35%`）相对同源对整图 OR（`B6_full_or_all13`: `63.24%`）带来 **`+12.12 pp`（`+206` 张，`thr+con`）** / **`+14.06 pp`（`+239` 张，`raw`）** 的纯算子修复（占相对旧 `B2` 总提升的 `85.1%` / `100.0%`，证明旧 `B2` 并非被 12 源复用 Bug 低估）；仅 5 含 `S` 组合的 `B6_local_s5` 达 **`82.65%`** 并将高阶 `S` 漏报降至全部 B 组最低（`103` vs `B2_real_resample` `123` / `B1` `136`），但受限于 `L` 漏报上升（`B6_local_s5: 153`、`B6_local_all13: 248` vs `B2_real_resample: 115`），整体未超过 `B2_real_resample`（`83.00%`）。

### 归档资产清点

- **Git 仓库（`master` + Drive 镜像 `repo.bundle`）**：完整源代码、`configs/`（18 份）、`splits/`（`standard` / `comp_gen` / `proxy_ls`）、`synthetic/*.json*` 清单、双注册表（`frozen_registry.json` + `diagnostic_registry.json`）、全套 `results/error_analysis/` 与 `results/proxy_ls_eval/` 统计表及目检拼图、完整文档（`PRD/SPEC/TASKS/EXPERIMENTS/ERROR_ANALYSIS`）。
- **Google Drive（`WaferDefectDetection_Drive`）**：`data/raw.npz`、`synthetic/{B2,B3}.npz`、全部 20 组已完成模型运行目录（另含 1 次 D2 吞吐试跑与 3 次中断留痕，含 `best.pth`、`thresholds.json`、`metadata.json`、`predictions*.csv`）、同步镜像的注册表/审计表，以及最新完整 Git 离线归档包 `repo.bundle`。
