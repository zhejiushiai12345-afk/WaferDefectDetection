# WaferDefectDetection & WaferScope (v2.2)

基于深度学习的混合型晶圆图缺陷模式识别与低阶合成泛化研究系统（MixedWM38 8维多标签识别 + WaferScope Streamlit 分析平台）。

- 产品与实验规范：[docs/PRD.md](docs/PRD.md) ｜ [docs/SPEC.md](docs/SPEC.md) ｜ [docs/TASKS.md](docs/TASKS.md)
- 实验流水记录：[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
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
