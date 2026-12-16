> **2026-12-16 · [低阶补全高阶研究](research/completion_v3/README.md)**
>
> 已完成 18 次训练和 36 项正式评价。按 AP6 选轮，联合补全 C3-20 相对低阶基线 L0，三阶和四阶整图全对率分别提高 **12.83、74.88 个百分点**，低阶均值提高 0.05 个百分点。见[四页统计报告](research/completion_v3/01_研究主线/正式测试分析_20261216/正式测试统计分析.pdf)和[代码与复核说明](research/completion_v3/复现说明.md)。本分支采用单独的研究目录，沿用下方早期平台的共用源码。学习和答辩请先看新版研究摘要。

---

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
| 深度误差分析与审计报告 | [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md) | 逐样本误差分解、域偏移定量审计、局部前景移植审计、顺序二因子拆解、去重/配对 CI 审计与边界敏感性反事实裁剪审计 |
| 结果图表与汇总 CSV | [`results/error_analysis/`](results/error_analysis/) / [`results/proxy_ls_eval/`](results/proxy_ls_eval/) | 含 13 组合局部移植拼图（`local_transplant_gallery_*.png`）、[`ls_prototype_gallery.png`](results/error_analysis/ls_prototype_gallery.png)、[`statistical_audit/`](results/error_analysis/statistical_audit/)、[`boundary_audit/`](results/error_analysis/boundary_audit/) 及全部配对统计 CSV |
| 冻结与诊断模型注册表 | [`results/frozen_registry.json`](results/frozen_registry.json) / [`results/diagnostic_registry.json`](results/diagnostic_registry.json) | 严格区分 D6 预注册确认性冻结模型（10 组）与 D6 后事后诊断模型（4 组） |
| 第四轮修复与复核 | [完整性修复日志](docs/R4_INTEGRITY_LOG.md) | 修复记录、验证范围、已知数值差异和恢复限制 |
| 独立解码与校准探索（主仓外） | `../explorations/decoding_audit/AUDIT_REPORT.md` | 独立于主仓库的解码消融、阈值 Bootstrap 与跨阶 NLL 校准诊断（最终打包提交时须与 `WaferDefectDetection/` 一同包含） |

> **如何本地查看代码 / 离线运行测试**：
> - 克隆仓库（或点击网页右上角 `Code → Download ZIP` 下载压缩包）：
>   ```bash
>   git clone https://github.com/zhejiushiai12345-afk/WaferDefectDetection.git
>   cd WaferDefectDetection
>   pip install -r requirements.txt
>   python -m pytest -q
>   ```
>   （已配置 `pytest.ini` 的 `pythonpath = .`，直接执行 `pytest -q` 同样可用。）
> - **实测验证环境组合**：本地 CPU 验证通过环境为 `Python 3.12.10` / `PyTorch 2.15.0+cpu` / `torchvision 0.29.2+cpu` / `NumPy 2.5.4` / `SciPy 1.18.1` / `scikit-learn 1.9.1` / `Pandas 3.1.2` / `Pillow 13.0.0` / `Streamlit 1.68.0`；Colab GPU 训练环境为 NVIDIA T4 / L4 + CUDA。
> - **配置字段与校验范围说明**：`configs/*.json` 同时承载两类字段——(1) 运行期超参（`lr > 0`、`batch_size > 0`、`max_steps > 0`、`eval_interval > 0`、`seed`、`focal_gamma` 等）；(2) 冻结实验契约（`threshold=0.5`、`decode_protocol=["raw","val_threshold","val_threshold+constraint"]`、按损失函数条件校验的 `weight_rule`、按增强方式条件校验的 `match_mode`，以及 `strict_manifest` 模式下禁止清空 `pairs_path` 回退到在线无配对混合）。上述契约由 `src/train.py::validate_training_config()` 在加载数据前强制校验；`synthetic_ratio` 仅用于离线合成生成阶段与元数据对照，在 `train()` 内修改不会动态重建既有离线合成池。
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

## 2. 标准 CLI 契约（区分只读复查与从头生成）

### A. 核对历史数据和结果

请在主仓根目录执行。以下两条命令只依赖仓内项目文件和 Python 环境。测试会在临时目录训练微型模型，缺少真实数据时会报告相应跳过项。

```bash
python -m src.archive --repo-only
python -m pytest -q
```

可访问原始数据和历史运行目录时，再执行以下检查。完整检查会核对 37 份仓内配置、划分与清单、20 个历史运行的 262 份文件和 160 份最佳快照文件。结果路径按 `WAFER_CACHE_DIR`、`WAFER_DRIVE_DIR`、主仓的优先顺序解析。核对物理 Drive 副本时请确认未启用缓存。

```bash
python -m src.archive
python -m src.evaluate --checkpoint results/A2/seed42/run_20261209_103741/best.pth --split val --read-only
python scripts/statistical_rigor_audit.py
python scripts/boundary_sensitivity_audit.py
streamlit run app.py
```

- **权重复评**　已冻结的运行和快照默认只读。需要独立结果时，去掉 `--read-only` 并指定 `--output-dir`，目标必须是登记目录之外的新目录或空目录。已锁定、尚未测试的合法权重仍然可以首次发布测试结果。
- **两套审计**　默认七表已存在且内容相同时保持原修改时间。若结果不同或只存在部分表，程序拒绝覆盖。空目录可以生成新表。需要独立复算时为两条命令分别提供不同的 `--out-dir`。边界审计的默认代表模型为 A1、B1、B2、B4、B6_local_s5。指定 B5 且出现临界样本翻转时，严格模式会报错并停止出表。仅排查差异时使用 `--diagnostic-mismatch-mode`，输出保留不一致标记。
- **校验索引**　[`assets/archive_sha256.json`](assets/archive_sha256.json) 对应本次独立复核过的历史运行。JSON 与 JSONL 按解析后的值和数组次序核对，模型与历史表按原始字节核对。遇到摘要冲突时请先核对来源、缓存和同步状态。用待查文件重新生成索引会失去独立对照。

### B. 重做历史对照或误差分析

```bash
python scripts/eval_local_transplant.py
python scripts/eval_proxy_ls.py --seed 43
python scripts/error_analysis.py
```

这三条命令以及 `domain_shift_audit.py`、`local_transplant_audit.py`、`local_union_ls_prototype.py` 默认输出到新的本地临时目录，终端会打印位置。想要留存时指定独立的 `--out-dir`。显式传入 `--mirror-drive` 才会额外输出到 Drive 的 `results/rechecks/` 新子目录。局部移植或代理只复算部分模型时不能镜像。旧参数 `--no-drive-mirror` 仍可用。

默认局部移植对照包含同源整图 OR，完整结果有 27 行汇总和 306 行配对。`--force-reval` 把候选模型的新预测放在输出目录的 `predictions/` 下。代理 seed 42 默认检查四组，seed 43 默认检查两组。单组评估产生带表头的空配对表。误差分析默认保留原有七组，使用 `--include-all-diagnostics` 可包含全部十组。

### C. 从头生成与新实验训练（默认保护已有冻结文件，需使用独立输出目录）

```bash
# 1. 下载/导入并校验 MixedWM38（默认复用已有 raw.npz 与一致划分，拒绝静默覆盖；新建请指定 --splits-dir）
python -m src.dataset --download --seed 42 --splits-dir /tmp/new_splits

# 2. 生成离线配对合成二阶样本 B2 / B3（默认拒绝覆盖已有冻结清单与 NPZ；新建请指定 --out-dir）
python -m src.augment --split splits/comp_gen.json --ratio 0.25 --seed 42 --out-dir /tmp/new_synthetic

# 3. 单实验训练或按队列串行批跑（默认拒绝覆盖已登记或非空运行目录；已完成/已登记运行的快照恢复须指定新目标目录）
python -m src.train --config configs/A1.json
python -m src.run_queue --queue run_queue.json
```

生成代理划分时，可以给 `python -m src.augment --mode proxy_ls --split splits/comp_gen.json --seed 42` 加上新的 `--out-dir`。程序会在其中放置 `splits/` 及所需的父划分。单独指定 `--split-out-dir` 时，配对清单和质检结果放在该目录的 `synthetic/` 下。

新训练的 `metadata.json` 与权重内都含 `runtime_provenance`，记录规范化源码摘要、实际配置摘要、关键库版本、线程数及确定性设置。`latest_best.json` 保存同一步八份文件的摘要。恢复登记、已完成或状态存疑的运行时使用 `src.train.recover_best_snapshot(run_dir, target_dir=新空目录)`。快照保留当时的验证结果和运行中状态，不代表整次训练已完成。

本项目的多文件回滚适用于单写入者和程序可捕获的异常。若恢复时目标盘也不可用，请保留异常信息所示的临时目录。`recovery.json` 将原路径映射到备份文件名，空值表示原先不存在。确认目标盘恢复、核对文件内容后再恢复。请避免多个进程同时写同一目标。

---

## 3. 项目结项摘要、证据层级与归档索引

### 四类资产与两层证据体系

| 证据层级 | 研究类别 | 包含内容 | 权威记录位置 |
|---|---|---|---|
| **Tier 1：正式预注册实验** | 全类别基准 + 低阶组合泛化 | `A1–A5`、`B1–B5`（10 组，开封测试前锁定） | `results/frozen_registry.json` |
| **Tier 2：事后探索与诊断** | 诊断/延拓对照模型 | `B2_real_resample`、`B6_local_s5`、`B6_local_all13`、`B6_full_or_all13`（4 组） | `results/diagnostic_registry.json` |
| **Tier 2：事后探索与诊断** | 低阶留出 `L+S` 代理实验 | `P_LS_{none,full_or,local_or,rand_or}`（`seed=42/43` 共 6 组，未触碰 `standard.test`） | `results/proxy_ls_eval/` |
| **Tier 2：事后探索与诊断** | 独立只读统计/解码/边界审计 | 去重与配对 CI 审计、边界反事实裁剪审计、独立解码与校准探索 | `results/error_analysis/{statistical_audit,boundary_audit}/` 及 `../explorations/decoding_audit/` |

### 核心实验结论（`standard.test`, `n=3,802`；未见三、四阶原始 `n=1,700` / 唯一矩阵 `n=1,600`）

> 遵循 SPEC v2.2 §6，以下按 **`raw@0.5`（预注册原始主口径）→ `val_threshold`（验证集逐类阈值）→ `val_threshold+constraint`（叠加数据集标签共现约束）** 汇报，并同步标注唯一矩阵级 EMR（因 MixedWM38 原始文件 `C+EL+S` 精确重复 2×，去重后高阶测试集为精确 16 类 × 100 张 = 1,600 张，唯一矩阵 EMR 与 16 类等权 EMR 数学恒等）及固定模型配对 Bootstrap 95% 区间（不代表多种子训练方差）。

- **全类别基准（Group A，Tier 1）**：`A1`（ResNet-18 + BCE）与 `A2`（Weighted BCE）在 `raw@0.5` 下 Overall EMR 为 **`97.82%` / `96.27%`**（3+4 阶 `95.82%` / `95.47%`，唯一矩阵 `95.75%` / `95.31%`）；叠加验证阈值与数据集标签共现约束后分别达 **`98.21%` / `98.05%`**（3+4 阶 `97.35%` / `97.24%`，唯一矩阵 `97.31%` / `97.19%`）；轻量化 `DC-Net`（`A3/A4`）与 `Focal`（`A5`）在 `thr+con` 下稳定在 `96.69%–97.74%`。
- **低阶向高阶组合泛化（Group B，仅低阶训练与验证；最佳方法随解码口径变化）**：
  - **`raw@0.5`（预注册原始主口径）**：离线 Mixup `B4` 达到最优 **`76.65%`**（较无增强 `B1` `70.06%` 记录级净增 `+112/1,700 = +6.59 pp`；唯一矩阵级 `76.06%` vs `69.00%`，净增 `+113/1,600 = +7.06 pp`，固定模型配对 95% CI `[+5.31, +8.88] pp` / 分层 CI `[+5.31, +8.81] pp`，20 项 Holm 校正 `p = 1.31e-13`）；`B6_local_s5`（`69.12%`）、`B6_local_all13`（`65.06%`）、`B2_real_resample`（`64.35%`）次之；整图并集 `B2`（`51.00%`）与 `B3`（`53.41%`）大幅退化。
  - **`val_threshold` 与 `val_threshold+constraint`（后处理口径）**：验证集逐类阈值校准贡献了绝大部分后处理增幅，数据集标签共现约束仅在少数非法样本上兜底。该口径下 `B2_real_resample`（`83.00%` / 唯一 `82.31%`）、`B6_local_s5`（`82.65%` / 唯一 `81.88%`）与 `B1`（`82.53%` / 唯一 `81.63%`）彼此非常接近，配对 Bootstrap 95% CI 均跨零（`B6_local_s5 − B2_real_resample`: `[-1.81, +0.94] pp`；`B2_real_resample − B1`: `[-0.75, +2.13] pp`；`B6_local_s5 − B1`: `[-1.19, +1.69] pp`），结合单随机种子（`seed=42`）设定，不能据此宣称三者存在稳定排名优劣；`B4` 经后处理为 `81.59%`（唯一 `80.75%`）。
  - **局部前景移植与顺序二因子拆解（Tier 2）**：在固定训练预算与完全相同的 2,253 对多样化源图上，局部前景移植（`B6_local_all13`: `raw 65.06%` / `thr+con 75.35%`）相对同源对整图 OR（`B6_full_or_all13`: `raw 51.00%` / `thr+con 63.24%`）带来 **`+14.06 pp`（`+239` 张，`raw`）** / **`+12.12 pp`（`+206` 张，`thr+con`；唯一矩阵 `+12.13 pp`, 16 组合 14 胜 0 平 2 负，分层 95% CI `[+10.19, +14.06] pp`，留一组合范围 `+9.67`–`+13.60 pp`，20 项 Holm 校正 `p = 1.31e-29`）** 净提升；按未去重记录上 `旧 B2 → B6_full_or_all13 → B6_local_all13` 的既定顺序消融路径，该阶段对应相对旧 `B2` 总增幅的 `100.0%`（`raw`）/ `85.1%`（`thr+con`）（仅描述该顺序路径，且 `B6_full_or_all13 vs 旧 B2` 的 Holm 校正 `p = 0.425` 仍属探索性观察）。在 `val_threshold` 与 `val_threshold+constraint` 口径下，`B6_local_s5` 将高阶 `S` 漏报压至全部 B 组最低（`thr+con`: `103` vs `B2_real_resample` `123` / `B1` `136`；注：`raw@0.5` 下 `B4` 为 `107`、低于 `B6_local_s5` 的 `122`），但局部移植同步伴随 `L` 漏报上升（`B6_local_s5: 153`、`B6_local_all13: 248` vs `B2_real_resample: 115`）。`thr+con` 口径下 `B6_local_s5` 与 `B1`、`B2_real_resample` 接近（未显示稳定领先），`B6_local_all13` 明显低于 `B1`（去重 `-7.44 pp`）与 `B2_real_resample`（去重 `-8.13 pp`）。
  - **数据偏差与边界敏感性审计（Tier 2，零 GPU）**：原始 MixedWM38 中 `NF/R` 样本具有明显异于其余类的有效区分布，而 `31.6%` 去重高阶含 `S` 样本（`379/1,200`）在标准圆掩膜 `v0` 外含 `1–3` 个划痕越界失效像素；5 个代表模型（`A1/B1/B2/B4/B6_local_s5`）的严格模式 CPU 反事实裁剪实验表明，在 `204` 张低阶验证图上 5 个模型的 `S` 判定均未翻转（`thr+con` 下 `B4` 有 `1` 张图的其他标签改变，完全匹配数从 `200/204` 降至 `199/204`，EMR 从 `98.04%` 降至 `97.55%`；`raw@0.5` 下另有 `B1` `1` 张验证图的其他标签发生变化）；在 `379` 张去重高阶图上，5 个模型的平均 `S` logit 均下降（`-0.11` 至 `-0.28`），`thr+con` 下的 `S` 召回变化范围为 **`-1.58` 至 `+0.26 pp`**（含 `B4` 反向 `+1` 张）。另注：全量 14 模型测试集 CPU 复算 `159,684/159,684` 向量与归档完全一致，仅 `B5` 在验证集有 `2` 张 `L` 标签临界样本跨设备偏差（其中 `wm_35988` 位于 204 张裁剪子集内），扩展审计需使用 `--diagnostic-mismatch-mode` 如实记录。由于裁剪同时移除了划痕末端与越界位置信息，结果显示模型对该边界特征存在有限敏感性，尚不足以认定越界捷径主导了划痕识别。

### 归档资产清点与最终打包结构

- **Git 主仓库（`WaferDefectDetection/`）**：完整源代码、`assets/archive_sha256.json`、`pytest.ini`、`configs/`（18 份冻结配置）、`splits/`（`standard` / `comp_gen` / `proxy_ls`）、`synthetic/*.json*` 清单、双注册表（`frozen_registry.json` + `diagnostic_registry.json`）、全套 `results/error_analysis/`（含新增 `statistical_audit/` 与 `boundary_audit/`）与 `results/proxy_ls_eval/` 产物及完整文档。
- **主仓外并列目录（最终打包提交时须一同包含）**：`explorations/decoding_audit/`（独立解码消融、阈值 Bootstrap 与 NLL 校准代码、报告与结果 CSV）。
- **Google Drive（`WaferDefectDetection_Drive`）**：`data/raw.npz`、原始 `Wafer_Map_Datasets.npz`、`synthetic/{B2,B3}.npz`、全部 20 组已完成模型运行目录（含 `best.pth`、`thresholds.json`、`metadata.json`、`predictions*.csv`）及导出时的 Git 离线归档包 `repo.bundle`。Bundle 只包含已提交的内容，请核对提交版本后使用。
