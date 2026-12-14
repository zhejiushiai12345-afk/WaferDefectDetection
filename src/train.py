"""Module A — Unified fixed-step training loop with Macro-AP selection & atomic Drive sync (SPEC v2.2 §3, §5.2)."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import shutil
import subprocess
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src import INPUT_SHAPE, LABEL_ORDER, NUM_CLASSES
from src.archive import document_sha256, load_checked_checkpoint, verify_run_file
from src.augment import (
    reconstruct_proxy_ls_wafer,
    reconstruct_soft_mix_sample,
    verify_local_transplant_manifest,
    verify_proxy_ls_manifest,
    verify_real_resample_manifest,
    verify_soft_mix_manifest,
    load_verified_union_pool,
)
from src.dataset import WaferCorpus, WaferDataset, encode, load_data, verify_split_integrity
from src.evaluate import (
    DECODE_MODES,
    compute_macro_ap,
    compute_metrics,
    decode_predictions,
    evaluate_from_logits,
    fit_val_thresholds,
    infer_split_logits,
    resolve_checkpoint_thresholds,
)
from src.losses import build_loss, compute_pos_weight
from src.model import build_model
from src.paths import (
    REPO_ROOT,
    archive_index,
    atomic_copy,
    file_sha256,
    atomic_write_text,
    find_registered_run,
    get_drive_root,
    is_colab,
    resolve_data_path,
    rollback_files,
    stage_to_colab_cache,
)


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


def runtime_provenance(config: dict[str, Any]) -> dict[str, Any]:
    """Identify the source tree even for uncommitted work or an unpacked copy."""
    source_root = Path(__file__).resolve().parent
    sources = {
        path.relative_to(source_root).as_posix(): hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for path in sorted(source_root.rglob("*.py"))
    }
    versions = {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__}
    for name in ("torchvision", "scipy", "scikit-learn", "pandas"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unknown"
    return {
        "source_sha256": document_sha256(sources),
        "config_sha256": document_sha256(config),
        "versions": versions,
        "torch_cuda_build": torch.version.cuda,
        "torch_threads": torch.get_num_threads(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }


SNAPSHOT_FILES: tuple[str, ...] = (
    "best.pth",
    "thresholds.json",
    "metrics_val.csv",
    "per_class_val.csv",
    "metrics.csv",
    "per_class.csv",
    "predictions_val.csv",
    "metadata.json",
)


def _promote_snapshot_to_run_dir(
    run_dir: Path,
    snap_dir: Path,
    files: tuple[str, ...] | list[str] = SNAPSHOT_FILES,
) -> None:
    """Atomically mirror all files from a committed step snapshot into top-level `run_dir`."""
    for fname in files:
        src = snap_dir / fname
        if not src.exists():
            raise FileNotFoundError(f"Snapshot '{snap_dir}' is incomplete: missing '{fname}'")
    with rollback_files(run_dir / fname for fname in files):
        for fname in files:
            atomic_copy(snap_dir / fname, run_dir / fname)


def _verify_snapshot_contents(snap_dir: Path, index: dict[str, Any], meta: dict[str, Any]) -> None:
    """Bind a recovery to the reviewed archive or to the hashes committed by the writer."""
    for name in SNAPSHOT_FILES:
        if not (snap_dir / name).is_file():
            raise FileNotFoundError(f"Snapshot '{snap_dir}' is incomplete: missing '{name}'")
    directory = snap_dir.parent.parent
    match = find_registered_run(directory)
    rel = f"{meta['experiment_id']}/seed{meta.get('seed')}/{meta['run_id']}"
    if match and rel != match["rel_run"]:
        raise ValueError(f"Registered snapshot identity mismatch in '{directory}'")
    record = archive_index().get(rel)
    if record is not None:
        verify_run_file(rel, directory / "latest_best.json")
        expected = record["snapshot_files"]
    else:
        expected = index.get("file_sha256")
        if index.get("snapshot_version", 1) != 1 and not expected:
            raise ValueError(f"Missing snapshot checksums in '{directory}'")
    if expected is not None:
        if not isinstance(expected, dict) or set(expected) != set(SNAPSHOT_FILES):
            raise ValueError(f"Invalid snapshot checksum inventory in '{snap_dir}'")
        for name, digest in expected.items():
            if file_sha256(snap_dir / name) != digest:
                raise ValueError(f"Snapshot SHA-256 mismatch for '{snap_dir / name}'")
    else:
        warnings.warn(f"Legacy snapshot without independent file digests in '{directory}'", stacklevel=2)
    if meta.get("status") != "running" or meta.get("best_snapshot") != index["snapshot_rel"]:
        raise ValueError(f"Unexpected snapshot metadata in '{snap_dir}'")
    for stem in ("metrics", "per_class"):
        if file_sha256(snap_dir / f"{stem}.csv") != file_sha256(snap_dir / f"{stem}_val.csv"):
            raise ValueError(f"Inconsistent validation tables in '{snap_dir}'")
    path = snap_dir / "best.pth"
    payload = load_checked_checkpoint(path)
    for key in ("experiment_id", "run_id", "seed", "best_step", "dataset_fingerprint",
                "split_fingerprint", "pairs_fingerprint", "synthetic_fingerprint"):
        if payload.get(key) != meta.get(key) or (key != "seed" and meta.get(key) != index.get(key)):
            raise ValueError(f"Checkpoint {key} mismatch in '{snap_dir}'")
    if payload.get("runtime_provenance") != meta.get("runtime_provenance"):
        raise ValueError(f"Snapshot runtime provenance mismatch in '{snap_dir}'")
    resolve_checkpoint_thresholds(payload, ckpt_path=path)


def _protect_test_tables(directory: Path) -> None:
    """A stale running flag must never authorize dropping the test portion of a merged table."""
    for name in ("predictions.csv", "metrics_test.csv", "per_class_test.csv"):
        if (directory / name).exists() or (directory / name).is_symlink():
            raise FileExistsError(f"Refusing in-place snapshot recovery over test results in '{directory}'")
    for name in ("metrics.csv", "per_class.csv"):
        table = directory / name
        if table.exists():
            with table.open(encoding="utf-8-sig", newline="") as stream:
                rows = csv.DictReader(stream)
                if "split" not in (rows.fieldnames or ()) or any(row.get("split") != "val" for row in rows):
                    raise FileExistsError(f"Refusing to overwrite test or ambiguous results in '{table}'")


def recover_best_snapshot(
    run_dir: str | Path,
    *,
    target_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Restore top-level artifacts from the last atomically committed `latest_best.json` snapshot.

    Completed or registered runs are protected from in-place modification: pass `target_dir`
    to recover snapshot files into a fresh directory. Unregistered incomplete/interrupted runs
    can still be recovered in-place.
    """
    rdir = Path(run_dir)
    idx_path = rdir / "latest_best.json"
    if not idx_path.exists():
        raise FileNotFoundError(f"No committed best-step snapshot index found at '{idx_path}'")
    index_doc = json.loads(idx_path.read_text(encoding="utf-8"))
    if not isinstance(index_doc, dict) or idx_path.is_symlink():
        raise ValueError(f"Invalid snapshot index '{idx_path}'")
    step = index_doc.get("best_step")
    if type(step) is not int or step <= 0:
        raise ValueError(f"Invalid best_step in {idx_path}")
    snap_rel = f"snapshots/step_{step:06d}"
    snap_dir = rdir / snap_rel
    files = index_doc.get("files", list(SNAPSHOT_FILES))
    if (index_doc.get("snapshot_rel") != snap_rel or files != list(SNAPSHOT_FILES)
            or snap_dir.resolve() != rdir.resolve() / snap_rel
            or any((snap_dir / name).is_symlink() for name in files)):
        raise ValueError(f"Invalid snapshot path or file set in '{idx_path}'")
    snapshot_meta = json.loads((snap_dir / "metadata.json").read_text(encoding="utf-8"))
    for field in ("experiment_id", "run_id", "dataset_fingerprint", "split_fingerprint", "best_step"):
        if not index_doc.get(field) or index_doc[field] != snapshot_meta.get(field):
            raise ValueError(f"Snapshot {field} mismatch with '{idx_path}'")

    _verify_snapshot_contents(snap_dir, index_doc, snapshot_meta)
    if target_dir is not None:
        dst_dir = Path(target_dir)
        if dst_dir.resolve() == rdir.resolve() or rdir.resolve() in dst_dir.resolve().parents:
            raise FileExistsError(f"Refusing in-place snapshot recovery inside '{rdir}'. Specify a new target_dir.")
        _assert_run_dir_writable(dst_dir, get_drive_root(create=False))
        _promote_snapshot_to_run_dir(dst_dir, snap_dir, files)
        return index_doc

    if find_registered_run(rdir):
        raise FileExistsError(f"Refusing in-place snapshot recovery on registered run '{rdir}'. Use target_dir.")
    meta_path = rdir / "metadata.json"
    if meta_path.exists() or meta_path.is_symlink():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Unreadable metadata '{meta_path}'. Recover into a new target_dir.") from exc
        if (not isinstance(meta, dict) or meta.get("status") != "running"
                or any(meta.get(k) != snapshot_meta.get(k)
                       for k in ("experiment_id", "run_id", "seed", "dataset_fingerprint", "split_fingerprint"))):
            raise FileExistsError(f"Refusing in-place snapshot recovery on completed or ambiguous run '{rdir}'. Use target_dir.")
    elif (rdir / "train_log.csv").exists() or (rdir / "predictions.csv").exists():
        raise FileExistsError(f"Refusing in-place snapshot recovery without metadata in '{rdir}'. Use target_dir.")

    _protect_test_tables(rdir)
    _promote_snapshot_to_run_dir(rdir, snap_dir, files)
    return index_doc


SUPPORTED_AUGMENTATIONS: tuple[str, ...] = (
    "none",
    "union_direct",
    "union_denoised",
    "mixup",
    "cutmix",
    "real_resample",
    "proxy_full_or",
    "proxy_local_or",
    "proxy_random_or",
    "local_transplant_s5",
    "local_transplant_all13",
    "full_or_all13",
)


def _is_legal_low_order_mix_pair(
    y_i: torch.Tensor,
    y_j: torch.Tensor,
    valid_i: torch.Tensor,
    valid_j: torch.Tensor,
) -> bool:
    """Enforce identical valid wafer mask and legal low-order union support <= 2 (SPEC v2.2 §6)."""
    if not torch.equal(valid_i, valid_j):
        return False
    union_y = ((y_i >= 0.5) | (y_j >= 0.5)).float()
    support = int(union_y.sum().item())
    if support > 2:
        return False
    if support > 1 and (union_y[5] > 0.5 or union_y[7] > 0.5):
        return False
    if (union_y[0] > 0.5 and union_y[1] > 0.5) or (union_y[2] > 0.5 and union_y[3] > 0.5):
        return False
    return True


def _mixup_batch(
    x: torch.Tensor, y: torch.Tensor, rng: np.random.Generator, alpha: float = 0.4
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optional P1 low-order Mixup constrained to compatible masks and <=2 active labels (SPEC v2.2 §6).

    Valid wafer regions are derived directly from the current batch's One-Hot background channel (`x[:, 0] < 0.5`)
    so shuffled DataLoader batches always compare the exact samples being mixed.
    """
    bsz = x.size(0)
    if bsz < 2:
        return x, y
    x_out = x.clone()
    y_out = y.clone()
    valid_masks = x[:, 0] < 0.5
    perm = rng.permutation(bsz)
    for i in range(bsz):
        j = int(perm[i])
        if i == j:
            continue
        if not _is_legal_low_order_mix_pair(y[i], y[j], valid_masks[i], valid_masks[j]):
            continue
        lam = float(rng.beta(alpha, alpha))
        x_out[i] = lam * x[i] + (1.0 - lam) * x[j]
        y_out[i] = lam * y[i] + (1.0 - lam) * y[j]
    return x_out, y_out


def _cutmix_batch(
    x: torch.Tensor, y: torch.Tensor, rng: np.random.Generator, alpha: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optional P2 low-order CutMix constrained to compatible masks and <=2 active labels (SPEC v2.2 §6).

    Samples a rectangle via `Beta(alpha, alpha)` (default Beta(1, 1)), replaces pixels strictly inside
    the valid wafer region (`x[:, 0] < 0.5`), and mixes labels by actual replaced valid-die area ratio.
    """
    bsz = x.size(0)
    if bsz < 2:
        return x, y
    _, _, h, w = x.shape
    x_out = x.clone()
    y_out = y.clone()
    valid_masks = x[:, 0] < 0.5
    perm = rng.permutation(bsz)
    for i in range(bsz):
        j = int(perm[i])
        if i == j:
            continue
        if not _is_legal_low_order_mix_pair(y[i], y[j], valid_masks[i], valid_masks[j]):
            continue
        valid_area = int(valid_masks[i].sum().item())
        if valid_area <= 0:
            continue

        lam_raw = float(rng.beta(alpha, alpha))
        cut_ratio = math.sqrt(max(0.0, 1.0 - lam_raw))
        cut_h = max(1, int(round(h * cut_ratio)))
        cut_w = max(1, int(round(w * cut_ratio)))
        cy = int(rng.integers(0, h))
        cx = int(rng.integers(0, w))
        y1 = max(0, cy - cut_h // 2)
        y2 = min(h, cy + (cut_h - cut_h // 2))
        x1 = max(0, cx - cut_w // 2)
        x2 = min(w, cx + (cut_w - cut_w // 2))
        if y2 <= y1 or x2 <= x1:
            continue

        box_mask = torch.zeros((h, w), dtype=torch.bool, device=x.device)
        box_mask[y1:y2, x1:x2] = True
        replace_mask = box_mask & valid_masks[i]
        replaced_area = int(replace_mask.sum().item())
        if replaced_area <= 0:
            continue

        x_out[i, :, replace_mask] = x[j, :, replace_mask]
        lam_eff = 1.0 - (replaced_area / float(valid_area))
        y_out[i] = lam_eff * y[i] + (1.0 - lam_eff) * y[j]
    return x_out, y_out


class _TrainPoolDataset(Dataset):
    """Unified training epoch dataset supporting raw, offline union (B2/B3), and offline soft-mix (B4/B5) pools."""

    def __init__(
        self,
        chosen_indices: np.ndarray,
        raw_wafers: np.ndarray,
        raw_y: np.ndarray,
        raw_ids: list[str],
        syn_wafers: np.ndarray | None = None,
        syn_y: np.ndarray | None = None,
        syn_ids: list[str] | None = None,
        soft_records: list[dict[str, Any]] | None = None,
        corpus: WaferCorpus | None = None,
    ) -> None:
        self.chosen_indices = np.asarray(chosen_indices, dtype=np.int64)
        self.raw_wafers = raw_wafers
        self.raw_y = raw_y
        self.raw_ids = raw_ids
        self.n_raw = len(raw_wafers)
        self.syn_wafers = syn_wafers
        self.syn_y = syn_y
        self.syn_ids = syn_ids
        self.soft_records = soft_records
        self.corpus = corpus

    def __len__(self) -> int:
        return len(self.chosen_indices)

    def __getitem__(self, pos: int) -> tuple[torch.Tensor, torch.Tensor, str, int]:
        pool_idx = int(self.chosen_indices[pos])
        if pool_idx < self.n_raw:
            x = torch.from_numpy(encode(self.raw_wafers[pool_idx]))
            y = torch.from_numpy(self.raw_y[pool_idx].copy())
            return x, y, self.raw_ids[pool_idx], 0

        aug_idx = pool_idx - self.n_raw
        if self.syn_wafers is not None and self.syn_y is not None and self.syn_ids is not None:
            x = torch.from_numpy(encode(self.syn_wafers[aug_idx]))
            y = torch.from_numpy(self.syn_y[aug_idx].copy())
            return x, y, self.syn_ids[aug_idx], 1

        if self.soft_records is not None and self.corpus is not None:
            rec = self.soft_records[aug_idx]
            ia = self.corpus.id_to_index[str(rec["source_id_a"])]
            ib = self.corpus.id_to_index[str(rec["source_id_b"])]
            x_arr, y_arr = reconstruct_soft_mix_sample(
                self.corpus.wafers[ia],
                self.corpus.wafers[ib],
                self.corpus.y[ia],
                self.corpus.y[ib],
                rec,
            )
            return torch.from_numpy(x_arr), torch.from_numpy(y_arr), str(rec["pair_id"]), 1

        raise RuntimeError(f"Pool index {pool_idx} out of bounds for raw size {self.n_raw}")


EXPECTED_WEIGHT_RULE_BY_LOSS: dict[str, str] = {
    "bce": "none",
    "focal": "none",
    "focal_loss": "none",
    "weighted_bce": "sqrt_neg_pos_ratio_cap",
}

ALLOWED_MATCH_MODES_BY_AUG: dict[str, frozenset[str]] = {
    "none": frozenset({"none"}),
    "union_direct": frozenset({"strict_then_iou098", "strict"}),
    "union_denoised": frozenset({"strict_then_iou098", "strict"}),
    "real_resample": frozenset({"slot_aligned_real_2mix", "strict_manifest"}),
    "mixup": frozenset({"strict_manifest", "online_unmatched"}),
    "cutmix": frozenset({"strict_manifest", "online_unmatched"}),
    "local_transplant_s5": frozenset({"strict_diversified_s5_866", "strict_manifest"}),
    "local_transplant_all13": frozenset({"strict_diversified_all13_2253", "strict_manifest"}),
    "full_or_all13": frozenset({"strict_diversified_all13_2253_full_or", "strict_manifest"}),
    "proxy_full_or": frozenset({"strict_unique_200", "strict_manifest"}),
    "proxy_local_or": frozenset({"strict_unique_200", "strict_manifest"}),
    "proxy_random_or": frozenset({"strict_unique_200", "strict_manifest"}),
}


def validate_training_config(cfg: dict[str, Any]) -> None:
    """Validate runtime hyperparameters and frozen contract fields before training starts."""
    for key in ("seed", "batch_size", "max_steps", "eval_interval"):
        if key in cfg and type(cfg[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    if not 0 <= cfg.get("seed", 42) < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    for key in ("weight_decay", "synthetic_ratio"):
        value = float(cfg.get(key, 0.0))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be nonnegative and finite")
    batch_size = int(cfg.get("batch_size", 128))
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    lr = float(cfg.get("lr", 1e-3))
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError(f"lr must be finite and positive, got {lr}")

    if "max_steps" not in cfg:
        raise ValueError("Training config requires 'max_steps'")
    max_steps = int(cfg["max_steps"])
    if max_steps <= 0:
        raise ValueError(f"max_steps must be positive, got {max_steps}")

    if "eval_interval" in cfg and cfg["eval_interval"] is not None:
        ev_int = int(cfg["eval_interval"])
        if ev_int <= 0:
            raise ValueError(f"eval_interval must be positive, got {ev_int}")

    weight_cap = float(cfg.get("weight_cap", 15.0))
    if not math.isfinite(weight_cap) or weight_cap <= 0:
        raise ValueError(f"weight_cap must be finite and positive, got {weight_cap}")

    loss_name = str(cfg.get("loss", "weighted_bce")).strip().lower()
    if loss_name not in EXPECTED_WEIGHT_RULE_BY_LOSS:
        raise ValueError(
            f"Unsupported loss '{cfg.get('loss')}'. Expected one of {sorted(EXPECTED_WEIGHT_RULE_BY_LOSS)}"
        )

    if "weight_rule" in cfg and cfg["weight_rule"] is not None:
        rule = str(cfg["weight_rule"]).strip().lower()
        expected_rule = EXPECTED_WEIGHT_RULE_BY_LOSS[loss_name]
        if rule != expected_rule:
            raise ValueError(
                f"Config contract mismatch: weight_rule='{cfg['weight_rule']}' is incompatible with "
                f"loss='{loss_name}' (expected '{expected_rule}')."
            )

    if "threshold" in cfg and cfg["threshold"] is not None:
        thr = float(cfg["threshold"])
        if not math.isfinite(thr) or abs(thr - 0.5) > 1e-9:
            raise ValueError(
                f"Config contract mismatch: frozen raw threshold must be 0.5, got {cfg['threshold']}."
            )

    if "decode_protocol" in cfg and cfg["decode_protocol"] is not None:
        proto = [str(m).strip() for m in cfg["decode_protocol"]]
        if proto != list(DECODE_MODES):
            raise ValueError(
                f"Config contract mismatch: decode_protocol={proto} does not match frozen protocol {list(DECODE_MODES)}."
            )

    augmentation = str(cfg.get("augmentation", "none")).strip().lower()
    if augmentation not in SUPPORTED_AUGMENTATIONS:
        raise ValueError(
            f"Unsupported augmentation '{augmentation}'. Expected one of {SUPPORTED_AUGMENTATIONS}"
        )

    if "match_mode" in cfg and cfg["match_mode"] is not None:
        mm = str(cfg["match_mode"]).strip().lower()
        allowed_mm = ALLOWED_MATCH_MODES_BY_AUG[augmentation]
        if mm not in allowed_mm:
            raise ValueError(
                f"Config contract mismatch: match_mode='{cfg['match_mode']}' is unsupported for "
                f"augmentation='{augmentation}' (allowed: {sorted(allowed_mm)})."
            )
    if augmentation in ("mixup", "cutmix"):
        # Older configs specify an offline manifest without naming the mode.
        pairs_path = str(cfg.get("pairs_path") or "").strip()
        mode = str(cfg.get("match_mode") or "strict_manifest").strip().lower()
        if mode == "strict_manifest" and not pairs_path:
            raise ValueError(f"Config contract mismatch: {augmentation} strict_manifest requires pairs_path")
        if mode == "online_unmatched" and cfg.get("pairs_path"):
            raise ValueError("Config contract mismatch: online_unmatched cannot specify pairs_path")
        alpha = float(cfg.get(f"{augmentation}_alpha", 0.4 if augmentation == "mixup" else 1.0))
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError(f"{augmentation}_alpha must be positive and finite")


def _assert_run_dir_writable(run_dir: Path, drive_root: Path) -> None:
    """Protect registered runs and existing non-empty run directories from accidental overwrite."""
    reg_match = find_registered_run(run_dir, drive_root=drive_root)
    if reg_match is not None:
        raise FileExistsError(
            f"Refusing to overwrite registered run directory '{run_dir}' "
            f"(protected by {reg_match['registry_name']}); specify a new --run-id."
        )

    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing non-empty run directory '{run_dir}'; specify a new --run-id."
        )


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
        cfg["max_steps"] = max_steps_override
    if eval_interval_override is not None:
        cfg["eval_interval"] = eval_interval_override

    validate_training_config(cfg)

    exp_id = str(cfg["experiment_id"])
    seed = int(cfg.get("seed", 42))
    cfg["seed"] = seed
    arch = str(cfg.get("arch", "resnet18"))
    loss_name = str(cfg.get("loss", "weighted_bce")).strip().lower()
    cfg["loss"] = loss_name
    batch_size = int(cfg.get("batch_size", 128))
    lr = float(cfg.get("lr", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    max_steps = int(cfg["max_steps"])
    eval_interval = max(1, int(cfg.get("eval_interval", max(1, max_steps // 10))))
    weight_cap = float(cfg.get("weight_cap", 15.0))
    augmentation = str(cfg.get("augmentation", "none")).strip().lower()
    mixup_alpha = float(cfg.get("mixup_alpha", 0.4))
    cutmix_alpha = float(cfg.get("cutmix_alpha", 1.0))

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
    verified_fp = verify_split_integrity(
        corpus,
        split_data,
        split_file=split_file,
        experiment_id=exp_id,
        augmentation=augmentation,
        require_parent=True,
    )
    dataset_fp = verified_fp["dataset_fingerprint"]
    split_fp = verified_fp["split_fingerprint"]

    raw_train_ids = split_data["train_ids"]
    val_ids = split_data["val_ids"]
    raw_train_idxs = [corpus.id_to_index[sid] for sid in raw_train_ids]
    raw_wafers = corpus.wafers[raw_train_idxs]
    raw_y = corpus.y[raw_train_idxs]

    # SPEC §3.3: Class weights are computed STRICTLY from raw training split (never synthetic)
    pos_weight = compute_pos_weight(raw_y, cap=weight_cap)

    pairs_fp: str | None = None
    synthetic_fp: str | None = None
    syn_wafers: np.ndarray | None = None
    syn_y: np.ndarray | None = None
    syn_ids: list[str] | None = None
    soft_records: list[dict[str, Any]] | None = None
    augmentation_mode = "none"
    target_aug = 0
    generated_aug = 0

    if augmentation in ("union_direct", "union_denoised"):
        syn_rel = cfg.get("synthetic_path")
        if not syn_rel:
            raise ValueError(f"Augmentation '{augmentation}' requires 'synthetic_path' in config")
        pairs_rel = cfg.get("pairs_path")
        if not pairs_rel:
            raise ValueError(f"Augmentation '{augmentation}' requires 'pairs_path' in config for manifest verification")
        syn_file = resolve_data_path(syn_rel)
        if not syn_file.exists():
            raise FileNotFoundError(f"Synthetic pool not found at {syn_file}. Run `python -m src.augment` first.")
        syn_wafers, syn_y, syn_ids, syn_check = load_verified_union_pool(
            corpus, split_data, syn_file, pairs_rel, augmentation, int(cfg.get("max_area", 0)) or None,
        )
        pairs_fp = syn_check["pairs_fingerprint"]
        synthetic_fp = syn_check["synthetic_fingerprint"]
        augmentation_mode = "offline_union_pool"
        target_aug = int(round(float(cfg.get("synthetic_ratio", 0.25)) * len(raw_train_ids)))
        generated_aug = len(syn_wafers)
    elif augmentation in ("proxy_full_or", "proxy_local_or", "proxy_random_or"):
        pairs_rel = cfg.get("pairs_path")
        if not pairs_rel:
            raise ValueError(f"Augmentation '{augmentation}' requires 'pairs_path' in config")
        p_check = verify_proxy_ls_manifest(
            corpus=corpus,
            split_data=split_data,
            pairs_path=pairs_rel,
        )
        pairs_fp = p_check["pairs_fingerprint"]
        synthetic_fp = p_check["synthetic_fingerprint"]
        p_recs = p_check["pairs"]
        syn_wafers = np.stack(
            [
                reconstruct_proxy_ls_wafer(
                    corpus.wafers[corpus.id_to_index[str(r["source_id_a"])]],
                    corpus.wafers[corpus.id_to_index[str(r["source_id_b"])]],
                    r,
                    augmentation=augmentation,
                )
                for r in p_recs
            ],
            axis=0,
        ).astype(np.uint8)
        syn_y = np.array([r["label"] for r in p_recs], dtype=np.float32)
        syn_ids = [str(r["pair_id"]) for r in p_recs]
        augmentation_mode = f"offline_{augmentation}_pool"
        target_aug = int(cfg.get("target_augmented_samples", len(p_recs)))
        generated_aug = len(syn_wafers)
    elif augmentation in ("local_transplant_s5", "local_transplant_all13", "full_or_all13"):
        pairs_rel = cfg.get("pairs_path")
        if not pairs_rel:
            raise ValueError(f"Augmentation '{augmentation}' requires 'pairs_path' in config")
        expected_subset = "s5" if augmentation == "local_transplant_s5" else None
        recon_variant = "full_or" if augmentation == "full_or_all13" else "local_transplant"
        lt_check = verify_local_transplant_manifest(
            corpus=corpus,
            split_data=split_data,
            pairs_path=pairs_rel,
            expected_subset=expected_subset,
            variant=recon_variant,
        )
        exp_fp = cfg.get("expected_pairs_fingerprint")
        if exp_fp and str(lt_check["pairs_fingerprint"]) != str(exp_fp):
            raise ValueError(
                f"Frozen pairs_fingerprint mismatch for '{exp_id}': "
                f"expected={exp_fp}, got={lt_check['pairs_fingerprint']}"
            )
        pairs_fp = lt_check["pairs_fingerprint"]
        synthetic_fp = lt_check["synthetic_fingerprint"]
        syn_wafers = lt_check["wafers"]
        syn_y = lt_check["y"]
        syn_ids = lt_check["pair_ids"]
        augmentation_mode = f"offline_{augmentation}_pool"
        target_aug = int(cfg.get("target_augmented_samples", len(syn_wafers)))
        generated_aug = len(syn_wafers)
    elif augmentation == "real_resample":
        pairs_rel = cfg.get("pairs_path")
        if not pairs_rel:
            raise ValueError("Augmentation 'real_resample' requires 'pairs_path' in config")
        real_check = verify_real_resample_manifest(
            corpus=corpus,
            split_data=split_data,
            pairs_path=pairs_rel,
        )
        pairs_fp = real_check["pairs_fingerprint"]
        synthetic_fp = real_check["synthetic_fingerprint"]
        r_recs = real_check["pairs"]
        r_idxs = [corpus.id_to_index[str(r["source_id"])] for r in r_recs]
        syn_wafers = corpus.wafers[r_idxs]
        syn_y = corpus.y[r_idxs]
        syn_ids = [str(r["pair_id"]) for r in r_recs]
        augmentation_mode = "offline_real_resample_pool"
        target_aug = int(round(float(cfg.get("synthetic_ratio", 0.25)) * len(raw_train_ids)))
        generated_aug = len(syn_wafers)
    elif augmentation in ("mixup", "cutmix"):
        pairs_rel = cfg.get("pairs_path")
        mm = str(cfg.get("match_mode") or "strict_manifest").strip().lower()
        cfg["match_mode"] = mm
        if mm == "strict_manifest":
            exp_alpha = mixup_alpha if augmentation == "mixup" else cutmix_alpha
            soft_check = verify_soft_mix_manifest(
                corpus=corpus,
                split_data=split_data,
                pairs_path=pairs_rel,
                augmentation=augmentation,
                expected_alpha=exp_alpha,
            )
            pairs_fp = soft_check["pairs_fingerprint"]
            synthetic_fp = soft_check["synthetic_fingerprint"]
            soft_records = soft_check["pairs"]
            augmentation_mode = "offline_manifest_pool"
            target_aug = int(round(float(cfg.get("synthetic_ratio", 0.25)) * len(raw_train_ids)))
            generated_aug = len(soft_records)
        else:
            augmentation_mode = "online_unmatched"

    if augmentation != "none" and augmentation_mode != "online_unmatched" and target_aug > 0 and generated_aug != target_aug:
        warnings.warn(
            f"[{exp_id}] Offline augmented pool size ({generated_aug}) differs from config target ({target_aug}); "
            "offline manifests are frozen at generation time and are not regenerated dynamically during train().",
            UserWarning,
            stacklevel=2,
        )

    total_pool_size = len(raw_train_ids) + generated_aug
    n_epoch_draw = len(raw_train_ids)  # SPEC §3.3 & §6: B1..B5 draw identical sample count per epoch
    val_ds = WaferDataset.from_split(corpus, val_ids)

    # SPEC §5.1: Block training upfront if validation split has zero classes with both positive and negative examples
    val_y_bin = (val_ds.y >= 0.5).astype(np.int32)
    val_n = len(val_y_bin)
    val_valid_class_cnt = sum(1 for j in range(NUM_CLASSES) if 0 < int(val_y_bin[:, j].sum()) < val_n)
    if val_valid_class_cnt == 0:
        raise ValueError(
            "Split block: validation set has zero valid classes with both positive and negative examples for Macro-AP"
        )

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = run_id_override or f"run_{ts}"
    for label, component in (("experiment_id", exp_id), ("run_id", run_id)):
        if component.strip() in ("", ".", "..") or any(c in component for c in ("/", "\\", ":")):
            raise ValueError(f"Invalid {label}: {component!r}")
    git_commit = get_git_commit()
    provenance = runtime_provenance(cfg)
    drive_root = get_drive_root(create=True)
    out_rel = Path(cfg.get("output_dir", "results")) / exp_id / f"seed{seed}" / run_id
    run_dir = drive_root / out_rel
    _assert_run_dir_writable(run_dir, drive_root)
    run_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(device_override or ("cuda" if torch.cuda.is_available() else "cpu"))
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    model = build_model(arch).to(dev)
    criterion = build_loss(loss_name, pos_weight=pos_weight, config=cfg).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    atomic_write_text(run_dir / "config.json", json.dumps(cfg, indent=2, ensure_ascii=False))

    best_macro_ap = -1.0
    best_step = 0
    best_valid_cls = 0

    log_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    global_step = 0
    epoch_idx = 0
    raw_samples_drawn_total = 0
    augmented_samples_drawn_total = 0
    interval_loss_sum = 0.0
    interval_sample_cnt = 0

    def _build_metadata(
        status: str,
        cur_step: int,
        b_step: int,
        b_ap: float,
        b_valid_cls: int,
        snapshot_rel: str | None = None,
    ) -> dict[str, Any]:
        elapsed_now = time.perf_counter() - t0
        cur_peak_vram = (
            round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 2) if dev.type == "cuda" else 0.0
        )
        return {
            "experiment_id": exp_id,
            "priority": cfg.get("priority", "P0"),
            "run_id": run_id,
            "git_commit": git_commit,
            "runtime_provenance": provenance,
            "dataset_fingerprint": dataset_fp,
            "split_fingerprint": split_fp,
            "split_path": split_rel,
            "pairs_fingerprint": pairs_fp,
            "synthetic_fingerprint": synthetic_fp,
            "arch": arch,
            "loss": loss_name,
            "augmentation": augmentation,
            "augmentation_mode": augmentation_mode,
            "seed": seed,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "max_steps": max_steps,
            "actual_steps": cur_step,
            "eval_interval": eval_interval,
            "raw_train_samples": len(raw_train_ids),
            "target_augmented_samples": target_aug,
            "generated_augmented_samples": generated_aug,
            "augmented_shortfall": max(0, target_aug - generated_aug),
            "total_pool_samples": total_pool_size,
            "raw_samples_drawn_total": raw_samples_drawn_total,
            "augmented_samples_drawn_total": augmented_samples_drawn_total,
            "val_samples": len(val_ids),
            "pos_weight": [round(float(w), 6) for w in pos_weight.tolist()],
            "best_step": b_step,
            "best_val_macro_ap": round(float(b_ap), 6),
            "best_val_valid_ap_classes": int(b_valid_cls),
            "best_snapshot": snapshot_rel,
            "device": gpu_name,
            "peak_vram_mb": cur_peak_vram,
            "elapsed_sec": round(elapsed_now, 2),
            "steps_per_sec": round(cur_step / max(elapsed_now, 1e-6), 2),
            "status": status,
        }

    def _save_best_checkpoint(
        cur_step: int,
        cur_ap: float,
        cur_valid_cls: int,
        v_logits: np.ndarray,
        v_y: np.ndarray,
        v_ids: list[str],
    ) -> None:
        snap_rel = f"snapshots/step_{cur_step:06d}"
        snap_dir = run_dir / snap_rel
        snap_dir.mkdir(parents=True, exist_ok=True)

        thr_info = fit_val_thresholds(v_y, v_logits, pos_weight=pos_weight, loss_name=loss_name)
        thr_info["best_step"] = cur_step
        thr_info["best_macro_ap"] = cur_ap
        thr_info["valid_ap_classes"] = int(cur_valid_cls)
        thr_info["dataset_fingerprint"] = dataset_fp
        thr_info["split_fingerprint"] = split_fp
        thr_info["pairs_fingerprint"] = pairs_fp
        thr_info["synthetic_fingerprint"] = synthetic_fp
        thr_info["checkpoint_path"] = str(run_dir / "best.pth")

        payload = {
            "experiment_id": exp_id,
            "arch": arch,
            "seed": seed,
            "run_id": run_id,
            "git_commit": git_commit,
            "runtime_provenance": provenance,
            "dataset_fingerprint": dataset_fp,
            "split_fingerprint": split_fp,
            "split_path": split_rel,
            "pairs_fingerprint": pairs_fp,
            "synthetic_fingerprint": synthetic_fp,
            "input_shape": list(INPUT_SHAPE),
            "label_order": list(LABEL_ORDER),
            "pos_weight": pos_weight.tolist(),
            "thresholds": thr_info["thresholds"],
            "best_step": cur_step,
            "best_macro_ap": cur_ap,
            "valid_ap_classes": int(cur_valid_cls),
            "config": cfg,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }

        # Stage all artifacts for `cur_step` inside an isolated step snapshot directory first
        tmp_ckpt = snap_dir / ".tmp_best.pth"
        torch.save(payload, tmp_ckpt)
        atomic_copy(tmp_ckpt, snap_dir / "best.pth")
        tmp_ckpt.unlink(missing_ok=True)

        atomic_write_text(
            snap_dir / "thresholds.json",
            json.dumps(thr_info, indent=2, ensure_ascii=False),
        )

        # Persist validation sample IDs, logits, scores, predictions, and metrics from already computed logits
        evaluate_from_logits(
            logits=v_logits,
            y_true=v_y,
            sample_ids=v_ids,
            thresholds=thr_info["thresholds"],
            exp_id=exp_id,
            split_name="val",
            run_dir=snap_dir,
            save_outputs=True,
            require_valid=True,
        )

        meta_now = _build_metadata("running", cur_step, cur_step, cur_ap, cur_valid_cls, snapshot_rel=snap_rel)
        atomic_write_text(snap_dir / "metadata.json", json.dumps(meta_now, indent=2, ensure_ascii=False))

        # Single atomic commit point: publish pointer index to this complete step snapshot
        index_doc = {
            "experiment_id": exp_id,
            "run_id": run_id,
            "best_step": cur_step,
            "best_macro_ap": round(float(cur_ap), 6),
            "valid_ap_classes": int(cur_valid_cls),
            "snapshot_rel": snap_rel,
            "dataset_fingerprint": dataset_fp,
            "split_fingerprint": split_fp,
            "pairs_fingerprint": pairs_fp,
            "synthetic_fingerprint": synthetic_fp,
            "snapshot_version": 2,
            "files": list(SNAPSHOT_FILES),
            "file_sha256": {name: file_sha256(snap_dir / name) for name in SNAPSHOT_FILES},
        }
        atomic_write_text(run_dir / "latest_best.json", json.dumps(index_doc, indent=2, ensure_ascii=False))

        # Promote committed snapshot to standard top-level SPEC §5.2 paths and prune superseded snapshots
        _promote_snapshot_to_run_dir(run_dir, snap_dir, SNAPSHOT_FILES)
        snaps_root = run_dir / "snapshots"
        if snaps_root.exists():
            for child in snaps_root.iterdir():
                if child.is_dir() and child.resolve() != snap_dir.resolve():
                    shutil.rmtree(child, ignore_errors=True)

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
        # Unbiased draw of n_epoch_draw samples from pool (for A1..A5/B1 pool==n_epoch_draw -> full shuffle;
        # for B2/B3/B4/B5 identical pool size=raw+2253 -> strictly matched augmented sample draw rate)
        chosen = rng.choice(total_pool_size, size=n_epoch_draw, replace=False)
        ep_ds = _TrainPoolDataset(
            chosen_indices=chosen,
            raw_wafers=raw_wafers,
            raw_y=raw_y,
            raw_ids=list(raw_train_ids),
            syn_wafers=syn_wafers,
            syn_y=syn_y,
            syn_ids=syn_ids,
            soft_records=soft_records,
            corpus=corpus if soft_records is not None else None,
        )
        g_torch = torch.Generator()
        g_torch.manual_seed(seed + epoch_idx)
        loader = DataLoader(ep_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=g_torch)

        for x_b, y_b, _, is_aug_b in loader:
            if global_step >= max_steps:
                break
            model.train()
            if augmentation_mode == "online_unmatched":
                x_before = x_b
                y_before = y_b
                if augmentation == "mixup":
                    x_b, y_b = _mixup_batch(x_b, y_b, rng, alpha=mixup_alpha)
                elif augmentation == "cutmix":
                    x_b, y_b = _cutmix_batch(x_b, y_b, rng, alpha=cutmix_alpha)
                changed = (x_b != x_before).flatten(1).any(dim=1) | (y_b != y_before).any(dim=1)
                n_aug = int(changed.sum().item())
            else:
                n_aug = int((is_aug_b > 0).sum().item())
            augmented_samples_drawn_total += n_aug
            raw_samples_drawn_total += int(x_b.size(0)) - n_aug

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
            batch_n = int(x_b.size(0))
            interval_loss_sum += loss_val * batch_n
            interval_sample_cnt += batch_n

            if global_step % eval_interval == 0 or global_step == max_steps:
                mean_train_loss = interval_loss_sum / max(interval_sample_cnt, 1)
                interval_loss_sum = 0.0
                interval_sample_cnt = 0
                model.eval()
                v_logits, v_y, v_ids = infer_split_logits(model, val_ds, batch_size=max(batch_size, 256), device=dev)
                with torch.no_grad():
                    v_loss = float(
                        criterion(
                            torch.from_numpy(v_logits).to(dev),
                            torch.from_numpy(v_y).to(dev),
                        )
                        .cpu()
                        .item()
                    )
                if not math.isfinite(v_loss) or not np.isfinite(v_logits).all():
                    raise RuntimeError(f"Non-finite validation outputs at step {global_step}")
                macro_ap, valid_cls = compute_macro_ap(v_y, v_logits, require_valid=True)
                raw_preds = decode_predictions(v_logits, mode="raw")
                val_m = compute_metrics(v_y, raw_preds)

                # SPEC §3.3: strictly greater by >1e-8 (tie keeps earlier validation step)
                is_best = macro_ap > (best_macro_ap + 1e-8)
                if is_best:
                    best_macro_ap = macro_ap
                    best_step = global_step
                    best_valid_cls = valid_cls
                    _save_best_checkpoint(global_step, macro_ap, valid_cls, v_logits, v_y, v_ids)

                elapsed = time.perf_counter() - t0
                log_rows.append(
                    {
                        "step": global_step,
                        "epoch": epoch_idx,
                        "train_loss": round(mean_train_loss, 6),
                        "last_batch_train_loss": round(loss_val, 6),
                        "val_loss": round(v_loss, 6),
                        "val_macro_ap": round(macro_ap, 6),
                        "val_valid_ap_classes": int(valid_cls),
                        "val_raw_emr": round(val_m["emr"], 6),
                        "val_raw_macro_f1": round(val_m["macro_f1"], 6),
                        "raw_samples_drawn": raw_samples_drawn_total,
                        "augmented_samples_drawn": augmented_samples_drawn_total,
                        "is_best": int(is_best),
                        "elapsed_sec": round(elapsed, 2),
                    }
                )
                _flush_train_log()
                print(
                    f"[{exp_id} step {global_step}/{max_steps}] "
                    f"train_loss={mean_train_loss:.4f} (last_batch={loss_val:.4f}) val_loss={v_loss:.4f} "
                    f"Macro-AP={macro_ap:.4f} (valid_cls={valid_cls}/{NUM_CLASSES}) "
                    f"raw_EMR={val_m['emr']:.4f} "
                    f"{'(*BEST*)' if is_best else ''}"
                )

    if best_step == 0:
        raise RuntimeError(f"Training ended without saving a valid best checkpoint (global_step={global_step}).")

    final_snap_rel = f"snapshots/step_{best_step:06d}"
    metadata = _build_metadata(
        "completed", global_step, best_step, best_macro_ap, best_valid_cls, snapshot_rel=final_snap_rel
    )
    atomic_write_text(run_dir / "metadata.json", json.dumps(metadata, indent=2, ensure_ascii=False))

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
