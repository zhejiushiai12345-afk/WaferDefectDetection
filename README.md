# WaferDefectDetection & WaferScope (v2.2)

基于深度学习的混合型晶圆图缺陷模式识别与低阶合成泛化研究系统（MixedWM38 8维多标签识别 + WaferScope Streamlit 分析平台）。

## 队友快速查收导览

如果你只需要**查阅项目方案、实验结论和图表**，直接在 GitHub 网页端按以下顺序浏览即可（无需配置 Python 环境）：

| 查收目标 | 推荐阅读入口 | 说明 |
| :--- | :--- | :--- |
| 项目背景与立项方案 | [`docs/计划书.docx`](docs/计划书.docx) / [`docs/PRD.md`](docs/PRD.md) | 课程计划书原稿与产品需求规范 |
| 技术方案与任务拆解 | [`docs/SPEC.md`](docs/SPEC.md) / [`docs/TASKS.md`](docs/TASKS.md) | 数据划分、模型与评测协议、分工清单 |
| 全部实验流水与最终测试指标 | [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | A1–A5、B1–B5、诊断对照与代理实验汇总表 |
| 深度误差分析与域偏移诊断 | [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md) | 逐样本误差分解、域偏移定量审计与可复现统计 |
| 结果图表与汇总 CSV | [`results/error_analysis/`](results/error_analysis/) / [`results/proxy_ls_eval/`](results/proxy_ls_eval/) | 包含可视化图（如 [`ls_prototype_gallery.png`](results/error_analysis/ls_prototype_gallery.png)）及各维度统计表 |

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

# 6. 运行自动化验收测试 (UT-01 ~ UT-05)
pytest -q
```
