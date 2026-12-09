# WaferDefectDetection — Project Rules for Antigravity (`AGENTS.md`)

This repository implements the **MixedWM38 Multi-Label Wafer Map Defect Recognition System** and **WaferScope** research platform governed by `docs/PRD.md`, `docs/SPEC.md` (v2.2), and `docs/TASKS.md`.

Both Desktop Antigravity and Google Colab's built-in Antigravity CLI (`agy`) share these non-negotiable engineering rules:

## 1. Frozen Data & Modeling Contracts (`SPEC v2.2 §2–§6`)
- **Wafer matrix**: `int/uint8` shape `(52, 52)` with discrete states `0` (background), `1` (normal die), `2` (failed die); valid wafer region `(wafer != 0)` must be non-empty.
- **Model input (`x`)**: 3-channel One-Hot `float32 (3, 52, 52)` where `Ch0=(wafer==0)`, `Ch1=(wafer==1)`, `Ch2=(wafer==2)`. Never resize/interpolate or apply ImageNet mean/std normalization.
- **Multi-label target (`y`)**: `float32 (8,)` strictly ordered `[C, D, EL, ER, L, NF, S, R]` (`Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Scratch, Random`). Normal = all zeros.
- **Model output (`logits`)**: Raw `float32 (B, 8)` without final Sigmoid in `forward()`.
- **Test-set sealing (CRITICAL)**:
  - Never use `test` split metrics, samples, or masks for hyperparameter tuning, early stopping, class-weight calculation, threshold search, or synthetic pair deduplication/QA.
  - Group B (`B1–B5`) must NEVER access excluded 2-mixed training samples or any 3-mixed / 4-mixed samples in `train` or `val`, and must NEVER initialize from Group A weights.
  - Checkpoints are selected strictly by maximum validation `Macro-AP` (ties broken by earlier step within `1e-8`).

## 2. Clean Modular Ownership (`SPEC v2.2 §8`)
Keep module boundaries strictly separated—do not duplicate encoding, model construction, or metric calculation across scripts or UI pages:
- **Module A (Data, Models & Training)**: `src/dataset.py`, `src/model.py`, `src/losses.py`, `src/train.py`, `src/run_queue.py`.
- **Module B (Synthesis & Compositional Generalization)**: `src/augment.py`, `ui/synthesis_lab.py`.
- **Module C (Evaluation, Explainability & WaferScope UI)**: `src/evaluate.py`, `src/predict.py`, `src/explain.py`, `ui/charts.py`, `ui/diagnosis.py`, `ui/analytics.py`, `app.py`.

## 3. Local + Google Drive + Colab (`agy`) Collaboration Protocol
- **Git / GitHub** is the single source of truth for code, `configs/*.json`, `splits/*.json`, and `run_queue.json`. Never place `.git` inside a Google Drive folder.
- **Google Drive** (`G:\我的云端硬盘\WaferDefectDetection_Drive` locally, `/content/drive/MyDrive/WaferDefectDetection_Drive` on Colab) stores large binaries: `data/`, `synthetic/`, and `results/`.
- Always resolve data/artifact paths via `src.paths` (`WAFER_DRIVE_DIR` / `WAFER_CACHE_DIR`).
- On **Colab (`agy`)**:
  1. Clone/pull repo into `/content/WaferDefectDetection` (fast VM disk).
  2. Stage `data/raw.npz` and `synthetic/*.npz` from Drive to `/content/wafer_cache` before training.
  3. Persist `best.pth`, `train_log.csv`, `metadata.json`, and validation predictions back to Drive **atomically** (`src.paths.atomic_copy`) whenever validation `Macro-AP` improves.
  4. Consult `.agents/skills/colab-runner/SKILL.md` when executing GPU benchmarks, synthetic generation, or training queues on Colab.
