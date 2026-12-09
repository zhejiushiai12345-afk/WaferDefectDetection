"""Module A — Unified fixed-step training loop with Macro-AP selection & atomic Drive sync (SPEC v2.2 §3, §5.2)."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src import INPUT_SHAPE, LABEL_ORDER
from src.dataset import WaferDataset, load_data
from src.evaluate import compute_macro_ap, compute_metrics, decode_predictions, evaluate_checkpoint, fit_val_thresholds, infer_split_logits
from src.losses import build_loss, compute_pos_weight
from src.model import build_model
from src.paths import REPO_ROOT, atomic_copy, get_drive_root, is_colab, resolve_data_path, stage_to_colab_cache


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "unknown"


def _mixup_batch(
    x: torch.Tensor, y: torch.Tensor, wafers_raw: np.ndarray, rng: np.random.Generator, alpha: float = 0.4
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optional P1 low-order Mixup constrained to compatible masks and <=2 active labels (SPEC v2.2 §6)."""
    bsz = x.size(0)
    if bsz < 2:
        return x, y
    x_out = x.clone()
    y_out = y.clone()
    perm = rng.permutation(bsz)
    for i in range(bsz):
        j = int(perm[i])
        if i == j:
            continue
        # Enforce identical valid mask & legal low-order support <= 2 without NF/R co-occurrence
        if not np.array_equal(wafers_raw[i] != 0, wafers_raw[j] != 0):
            continue
        union_y = ((y[i] >= 0.5) | (y[j] >= 0.5)).float()
        support = int(union_y.sum().item())
        if support > 2:
            continue
        if support > 1 and (union_y[5] > 0.5 or union_y[7] > 0.5):
            continue
        if (union_y[0] > 0.5 and union_y[1] > 0.5) or (union_y[2] > 0.5 and union_y[3] > 0.5):
            continue
        lam = float(rng.beta(alpha, alpha))
        x_out[i] = lam * x[i] + (1.0 - lam) * x[j]
        y_out[i] = lam * y[i] + (1.0 - lam) * y[j]
    return x_out, y_out


def train(
    config: dict[str, Any],
    max_steps_override: int | None = None,
    eval_interval_override: int | None = None,
    run_id_override: str | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Execute a single multi-label training run and persist artifacts atomically."""
    cfg = dict(config)
    if max_steps_override is not None:
        cfg["max_steps"] = int(max_steps_override)
    if eval_interval_override is not None:
        cfg["eval_interval"] = int(eval_interval_override)

    exp_id = str(cfg["experiment_id"])
    seed = int(cfg.get("seed", 42))
    arch = str(cfg.get("arch", "resnet18"))
    loss_name = str(cfg.get("loss", "weighted_bce"))
    batch_size = int(cfg.get("batch_size", 128))
    lr = float(cfg.get("lr", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    max_steps = int(cfg["max_steps"])
    eval_interval = max(1, int(cfg.get("eval_interval", max(1, max_steps // 10))))
    weight_cap = float(cfg.get("weight_cap", 15.0))
    augmentation = str(cfg.get("augmentation", "none"))

    seed_everything(seed)
    rng = np.random.default_rng(seed)

    if is_colab():
        stage_list = [cfg.get("data_path", "data/raw.npz")]
        if cfg.get("synthetic_path"):
            stage_list.append(cfg["synthetic_path"])
        stage_to_colab_cache(stage_list)

    corpus = load_data(cfg.get("data_path", "data/raw.npz"))
    split_rel = cfg["split_path"]
    split_file = REPO_ROOT / split_rel if not Path(split_rel).is_absolute() else Path(split_rel)
    split_data = json.loads(split_file.read_text(encoding="utf-8"))

    raw_train_ids = split_data["train_ids"]
    val_ids = split_data["val_ids"]
    raw_train_idxs = [corpus.id_to_index[sid] for sid in raw_train_ids]
    raw_wafers = corpus.wafers[raw_train_idxs]
    raw_y = corpus.y[raw_train_idxs]

    # SPEC §3.3: Class weights are computed STRICTLY from raw training split (never synthetic)
    pos_weight = compute_pos_weight(raw_y, cap=weight_cap)

    if augmentation in ("union_direct", "union_denoised"):
        syn_rel = cfg.get("synthetic_path")
        if not syn_rel:
            raise ValueError(f"Augmentation '{augmentation}' requires 'synthetic_path' in config")
        syn_file = resolve_data_path(syn_rel)
        if not syn_file.exists():
            raise FileNotFoundError(f"Synthetic pool not found at {syn_file}. Run `python -m src.augment` first.")
        with np.load(syn_file, allow_pickle=False) as sz:
            syn_wafers = sz["wafers"].astype(np.uint8)
            syn_y = sz["y"].astype(np.float32)
            syn_ids = [str(s) for s in sz["pair_ids"].tolist()]
        pool_wafers = np.concatenate([raw_wafers, syn_wafers], axis=0)
        pool_y = np.concatenate([raw_y, syn_y], axis=0)
        pool_ids = list(raw_train_ids) + syn_ids
    else:
        pool_wafers = raw_wafers
        pool_y = raw_y
        pool_ids = list(raw_train_ids)

    n_epoch_draw = len(raw_train_ids)  # SPEC §3.3: B1/B2/B3 draw identical sample count per epoch
    val_ds = WaferDataset.from_split(corpus, val_ids)

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = run_id_override or f"run_{ts}"
    drive_root = get_drive_root(create=True)
    out_rel = Path(cfg.get("output_dir", "results")) / exp_id / f"seed{seed}" / run_id
    run_dir = drive_root / out_rel
    run_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(device_override or ("cuda" if torch.cuda.is_available() else "cpu"))
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    model = build_model(arch).to(dev)
    criterion = build_loss(loss_name, pos_weight=pos_weight, config=cfg).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    best_macro_ap = -1.0
    best_step = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_val_logits: np.ndarray | None = None
    best_val_y: np.ndarray | None = None

    log_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    global_step = 0
    epoch_idx = 0

    def _save_best_checkpoint(cur_step: int, cur_ap: float, v_logits: np.ndarray, v_y: np.ndarray) -> None:
        thr_info = fit_val_thresholds(v_y, v_logits, pos_weight=pos_weight, loss_name=loss_name)
        thr_info["best_step"] = cur_step
        thr_info["best_macro_ap"] = cur_ap
        payload = {
            "experiment_id": exp_id,
            "arch": arch,
            "seed": seed,
            "run_id": run_id,
            "input_shape": list(INPUT_SHAPE),
            "label_order": list(LABEL_ORDER),
            "pos_weight": pos_weight.tolist(),
            "thresholds": thr_info["thresholds"],
            "best_step": cur_step,
            "best_macro_ap": cur_ap,
            "config": cfg,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }
        tmp_ckpt = run_dir / ".tmp_best.pth"
        torch.save(payload, tmp_ckpt)
        atomic_copy(tmp_ckpt, run_dir / "best.pth")
        tmp_ckpt.unlink(missing_ok=True)
        (run_dir / "thresholds.json").write_text(
            json.dumps(thr_info, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def _flush_train_log() -> None:
        if not log_rows:
            return
        tmp_csv = run_dir / ".tmp_train_log.csv"
        with tmp_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
            writer.writeheader()
            writer.writerows(log_rows)
        atomic_copy(tmp_csv, run_dir / "train_log.csv")
        tmp_csv.unlink(missing_ok=True)

    while global_step < max_steps:
        epoch_idx += 1
        # Unbiased draw of n_epoch_draw samples from pool (for A1/A2/B1 pool==n_epoch_draw -> full shuffle)
        chosen = rng.choice(len(pool_wafers), size=n_epoch_draw, replace=False)
        ep_ds = WaferDataset(
            pool_wafers[chosen],
            pool_y[chosen],
            [pool_ids[int(i)] for i in chosen],
        )
        g_torch = torch.Generator()
        g_torch.manual_seed(seed + epoch_idx)
        loader = DataLoader(ep_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=g_torch)

        for batch_idx, (x_b, y_b, _) in enumerate(loader):
            if global_step >= max_steps:
                break
            model.train()
            if augmentation == "mixup":
                start_i = batch_idx * batch_size
                end_i = min(start_i + x_b.size(0), len(chosen))
                x_b, y_b = _mixup_batch(x_b, y_b, pool_wafers[chosen[start_i:end_i]], rng)

            x_b = x_b.to(dev)
            y_b = y_b.to(dev)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x_b)
            loss = criterion(logits, y_b)
            loss_val = float(loss.detach().cpu().item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite training loss ({loss_val}) encountered at step {global_step + 1}")

            loss.backward()
            optimizer.step()
            global_step += 1

            if global_step % eval_interval == 0 or global_step == max_steps:
                model.eval()
                v_logits, v_y, _ = infer_split_logits(model, val_ds, batch_size=max(batch_size, 256), device=dev)
                with torch.no_grad():
                    v_loss = float(
                        criterion(
                            torch.from_numpy(v_logits).to(dev),
                            torch.from_numpy(v_y).to(dev),
                        )
                        .cpu()
                        .item()
                    )
                macro_ap, valid_cls = compute_macro_ap(v_y, v_logits, require_valid=False)
                raw_preds = decode_predictions(v_logits, mode="raw")
                val_m = compute_metrics(v_y, raw_preds)

                # SPEC §3.3: strictly greater by >1e-8 (tie keeps earlier validation step)
                is_best = macro_ap > (best_macro_ap + 1e-8)
                if is_best:
                    best_macro_ap = macro_ap
                    best_step = global_step
                    best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_val_logits = v_logits
                    best_val_y = v_y
                    _save_best_checkpoint(global_step, macro_ap, v_logits, v_y)

                elapsed = time.perf_counter() - t0
                log_rows.append(
                    {
                        "step": global_step,
                        "epoch": epoch_idx,
                        "train_loss": round(loss_val, 6),
                        "val_loss": round(v_loss, 6),
                        "val_macro_ap": round(macro_ap, 6),
                        "val_raw_emr": round(val_m["emr"], 6),
                        "val_raw_macro_f1": round(val_m["macro_f1"], 6),
                        "is_best": int(is_best),
                        "elapsed_sec": round(elapsed, 2),
                    }
                )
                _flush_train_log()
                print(
                    f"[{exp_id} step {global_step}/{max_steps}] "
                    f"train_loss={loss_val:.4f} val_loss={v_loss:.4f} "
                    f"Macro-AP={macro_ap:.4f} raw_EMR={val_m['emr']:.4f} "
                    f"{'(*BEST*)' if is_best else ''}"
                )

    total_sec = time.perf_counter() - t0
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 2) if dev.type == "cuda" else 0.0
    )

    if best_state_dict is None and best_val_logits is None:
        # Fallback if max_steps == 0
        v_logits, v_y, _ = infer_split_logits(model, val_ds, batch_size=max(batch_size, 256), device=dev)
        macro_ap, _ = compute_macro_ap(v_y, v_logits, require_valid=False)
        best_macro_ap = macro_ap
        best_step = global_step
        _save_best_checkpoint(global_step, macro_ap, v_logits, v_y)

    metadata = {
        "experiment_id": exp_id,
        "priority": cfg.get("priority", "P0"),
        "run_id": run_id,
        "git_commit": get_git_commit(),
        "dataset_fingerprint": corpus.dataset_fingerprint,
        "split_fingerprint": split_data["split_fingerprint"],
        "split_path": split_rel,
        "arch": arch,
        "loss": loss_name,
        "augmentation": augmentation,
        "seed": seed,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "max_steps": max_steps,
        "actual_steps": global_step,
        "eval_interval": eval_interval,
        "raw_train_samples": len(raw_train_ids),
        "total_pool_samples": len(pool_wafers),
        "val_samples": len(val_ids),
        "pos_weight": [round(float(w), 6) for w in pos_weight.tolist()],
        "best_step": best_step,
        "best_val_macro_ap": round(float(best_macro_ap), 6),
        "device": gpu_name,
        "peak_vram_mb": peak_vram_mb,
        "elapsed_sec": round(total_sec, 2),
        "steps_per_sec": round(global_step / max(total_sec, 1e-6), 2),
        "status": "completed",
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Save full validation evaluation tables & predictions for the best checkpoint (never touches test!)
    evaluate_checkpoint(
        run_dir / "best.pth",
        split_name="val",
        corpus=corpus,
        batch_size=max(batch_size, 256),
        device=str(dev),
        save_outputs=True,
    )

    return {
        "run_dir": run_dir,
        "checkpoint": run_dir / "best.pth",
        "metadata": metadata,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multi-label wafer defect model")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment JSON config")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional step override (e.g. D2 probe)")
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg_path = REPO_ROOT / args.config if not Path(args.config).is_absolute() else Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    result = train(
        cfg,
        max_steps_override=args.max_steps,
        eval_interval_override=args.eval_interval,
        run_id_override=args.run_id,
        device_override=args.device,
    )
    print(f"Completed run -> {result['checkpoint']} | Metadata: {result['metadata']}")


if __name__ == "__main__":
    main()
