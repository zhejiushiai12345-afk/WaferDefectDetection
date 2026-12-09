---
name: colab-runner
description: Standard operating procedure for running MixedWM38 data staging, GPU throughput benchmarking, synthetic generation, and queued training on Google Colab with Google Drive persistence using Antigravity CLI (agy).
---

# Colab GPU Execution & Drive Sync Skill (`colab-runner`)

Use this skill whenever operating inside a **Google Colab runtime** (via Colab's built-in `agy` CLI) or preparing jobs for Colab execution.

## 1. Environment & Drive Verification
1. Verify GPU and CUDA availability:
   ```bash
   nvidia-smi
   python -c "import torch, torchvision; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
   ```
2. Verify Google Drive is mounted at `/content/drive/MyDrive/WaferDefectDetection_Drive`:
   - Notice: Drive mounting (`google.colab.drive.mount('/content/drive')`) must be run once in a Notebook cell before launching terminal jobs if `/content/drive/MyDrive` is not yet mounted.
   - Export environment variables if using a custom path:
     ```bash
     export WAFER_DRIVE_DIR="/content/drive/MyDrive/WaferDefectDetection_Drive"
     export WAFER_CACHE_DIR="/content/wafer_cache"
     ```

## 2. Fast Local SSD Staging (`/content/wafer_cache`)
Never train directly over FUSE-mounted Google Drive I/O if avoidable. Stage data to `/content/wafer_cache`:
```bash
python -c "from src.paths import stage_to_colab_cache; print(stage_to_colab_cache(['data/raw.npz', 'synthetic/B2.npz', 'synthetic/B3.npz']))"
```

## 3. D2 Short Throughput Benchmark (Before Formal Queue)
Before freezing `max_steps` or launching full P0 runs, execute a short benchmark probe (marked `probe`, never mixed with formal runs) to measure steps/sec, peak VRAM, and estimated minutes per run:
```bash
python -m src.train --config configs/A1.json --max-steps 100 --eval-interval 50 --run-id probe_d2_bench
```
Record GPU model, steps/s, peak VRAM, and remaining Colab Compute Units (CU) in `docs/EXPERIMENTS.md`.

## 4. Offline Synthesis & Formal Queue Execution
1. Generate frozen splits (if not yet committed in `splits/`):
   ```bash
   python -m src.dataset --data data/raw.npz --seed 42
   ```
2. Generate paired synthetic datasets (`B2.npz`, `B3.npz`, `pairs.jsonl` synced to Drive):
   ```bash
   python -m src.augment --split splits/comp_gen.json --ratio 0.25 --seed 42
   ```
3. Run approved queue sequentially (`A1 -> A2 -> B1 -> B2 -> B3`):
   ```bash
   python -m src.run_queue --queue run_queue.json
   ```
   Each run writes to `results/<EXP_ID>/seed<SEED>/<RUN_ID>/` and atomically syncs `best.pth`, `config.json`, `metadata.json`, `train_log.csv`, and validation predictions to Google Drive.

## 5. Git Synchronization Discipline
- If you fix a bug on Colab via `agy`, run `pytest -q` first, then commit and `git push` back to GitHub so local desktop stays in sync.
- Never commit `.npz` or `.pth` binaries to Git.
