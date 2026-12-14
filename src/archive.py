"""Read-only verification of the independently reviewed historical experiment files."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src import DECODE_MODES, INPUT_SHAPE, LABEL_ORDER, NUM_CLASSES
from src.paths import (
    REPO_ROOT, archive_catalog, archive_index, file_sha256, find_registered_run, read_registry, resolve_data_path,
)


def verify_run_file(rel_run: str, path: Path, content: bytes | None = None) -> None:
    """Check the bytes actually used, including legacy CSVs without any run ID."""
    record = archive_index().get(rel_run)
    if record is None:
        raise ValueError(f"No independent archive binding for {rel_run}")
    expected = record.get("metadata_sha256") if path.name == "metadata.json" else record["files"].get(path.name)
    if not expected:
        raise ValueError(f"No independent archive binding for {rel_run}/{path.name}")
    digest = hashlib.sha256(content).hexdigest() if content is not None else file_sha256(path)
    if digest != expected:
        raise ValueError(f"Archive SHA-256 mismatch for {rel_run}/{path.name}")


def document_sha256(obj: Any) -> str:
    """Hash JSON values independent of object key order, indentation and line endings."""
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def verify_document(rel: str, obj: Any) -> None:
    """Hash JSON values in order, independent of key order, indentation and line endings."""
    index = archive_catalog()
    expected = index["documents"].get(rel)
    if document_sha256(obj) != expected:
        raise ValueError(f"Frozen document SHA-256 mismatch for {rel}")


def load_checked_checkpoint(path: Path, registry_path: str | Path | None = None) -> dict[str, Any]:
    """Verify source identity and the reviewed weights before constructing a model."""
    match = find_registered_run(path.parent, extra_registry_path=registry_path)
    if match and match["rel_run"] in archive_index():
        if path.name != "best.pth":
            raise ValueError(f"Unexpected checkpoint inside archived run: {path}")
        content = path.read_bytes()
        verify_run_file(match["rel_run"], path, content)
        payload = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
    else:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("config", {}), dict):
        raise ValueError(f"Invalid checkpoint payload: {path}")
    if tuple(payload.get("input_shape", ())) != INPUT_SHAPE or tuple(payload.get("label_order", ())) != LABEL_ORDER:
        raise ValueError(f"Incompatible checkpoint input_shape or label_order: {path}")
    if match and (payload.get("experiment_id") != match["experiment_id"]
                  or str(payload.get("seed")) != match["seed"]
                  or payload.get("run_id") != Path(match["rel_run"]).name):
        raise ValueError(f"Checkpoint identity does not match registered run '{path.parent}'")
    cfg = payload.get("config", {})
    provenance = payload.get("runtime_provenance")
    if provenance is not None and (
        not isinstance(provenance, dict) or provenance.get("config_sha256") != document_sha256(cfg)
    ):
        raise ValueError(f"Checkpoint configuration SHA-256 mismatch for {path}")
    for field in ("experiment_id", "arch", "seed", "split_path"):
        if field in cfg and field in payload and cfg[field] != payload[field]:
            raise ValueError(f"Checkpoint/config {field} mismatch for {path}")
    return payload


def registered_runs(repo_root: Path, results_root: Path | None = None) -> dict[str, tuple[str, Path, str]]:
    """Resolve the reviewed seed-42 cohort in its original registration tiers."""
    index = archive_index()
    runs: dict[str, tuple[str, Path, str]] = {}
    for tier in ("frozen", "diagnostic"):
        registry = read_registry(repo_root / "results" / f"{tier}_registry.json")
        verify_document(f"results/{tier}_registry.json", registry)
        if registry["status"] != "frozen":
            raise ValueError(f"Expected frozen status in {tier} registry")
        for name, entry in registry["models"].items():
            rel = entry["runs"].get("42")
            if name in runs or not rel or index.get(rel, {}).get("tier") != tier:
                raise ValueError(f"Unverified registry tier or run for {name} in {tier}")
            directory = results_root / rel if results_root is not None else resolve_data_path(Path("results") / rel)
            runs[name] = (tier, directory, rel)
    expected = {k for k, v in index.items() if v["tier"] != "proxy"}
    if {v[2] for v in runs.values()} != expected:
        raise ValueError("Registered runs do not match the reviewed cohort")
    return runs


def read_run_metadata(directory: Path, rel: str, corpus: Any, split: dict[str, Any]) -> dict[str, Any]:
    exp, seed_part, run_id = rel.split("/")
    config = directory / "config.json"
    raw = config.read_bytes()
    verify_run_file(rel, config, raw)
    cfg = json.loads(raw)
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    expected = {
        "experiment_id": exp, "seed": int(seed_part[4:]), "run_id": run_id, "status": "completed",
        "dataset_fingerprint": corpus.dataset_fingerprint, "split_fingerprint": split["split_fingerprint"],
    }
    for key, value in expected.items():
        if key in ("experiment_id", "seed") and cfg.get(key) != value:
            raise ValueError(f"Config {key} mismatch for {rel}")
        # A missing legacy seed may only come from the independently verified config.
        actual = cfg["seed"] if key == "seed" and meta.get(key) is None else meta.get(key)
        if actual != value:
            raise ValueError(f"Metadata {key} mismatch for {rel}: {actual!r} vs {value!r}")
    for key in ("arch", "augmentation", "loss", "split_path", "batch_size", "max_steps", "eval_interval"):
        if meta.get(key) is not None and cfg.get(key) != meta[key]:
            raise ValueError(f"Metadata/config {key} mismatch for {rel}")
    index = directory / "latest_best.json"
    if index.exists():
        raw = index.read_bytes()
        verify_run_file(rel, index, raw)
        snapshot = json.loads(raw)
        for key in ("experiment_id", "run_id", "dataset_fingerprint", "split_fingerprint",
                    "pairs_fingerprint", "synthetic_fingerprint", "best_step"):
            if key == "best_step" and meta.get(key) is None:
                continue
            if meta.get(key) != snapshot.get(key):
                raise ValueError(f"Best snapshot {key} mismatch for {rel}")
    return meta


def vector_column(frame: pd.DataFrame, name: str, *, binary: bool = True) -> np.ndarray:
    """Validate before conversion so fractional, overflowing and nonfinite values cannot pass."""
    values = np.asarray([json.loads(value) for value in frame[name]])
    if (values.shape != (len(frame), NUM_CLASSES) or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all() or (binary and not np.isin(values, [0, 1]).all())):
        raise ValueError(f"Invalid eight-label vectors in {name}")
    return values.astype(np.int32 if binary else np.float64)


def read_predictions(
    directory: Path, rel: str, part: str, corpus: Any, ids: list[str], *, regenerated: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, np.ndarray]]:
    """Validate every row against corpus order, including models outside the clipping subset."""
    if part not in ("test", "val"):
        raise ValueError(f"Unsupported archive split: {part}")
    path = directory / ("predictions.csv" if part == "test" else "predictions_val.csv")
    raw = path.read_bytes()
    frame = pd.read_csv(io.BytesIO(raw))
    required = {"split", "sample_id", "y_true", "logits", "scores", *(f"pred_{m}" for m in DECODE_MODES)}
    if frame.empty or not required.issubset(frame) or not frame["split"].eq(part).all():
        raise ValueError(f"Invalid {part} prediction archive for {rel}")
    if frame["sample_id"].tolist() != ids or not frame["sample_id"].is_unique:
        raise ValueError(f"Prediction sample_id order mismatch for {rel}/{part}")
    truth = corpus.y[[corpus.id_to_index[s] for s in ids]].astype(np.int32)
    if not np.array_equal(vector_column(frame, "y_true"), truth):
        raise ValueError(f"Prediction y_true mismatch with corpus for {rel}/{part}")
    if not regenerated:
        verify_run_file(rel, path, raw)
    vector_column(frame, "logits", binary=False)
    scores = vector_column(frame, "scores", binary=False)
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError(f"Invalid scores for {rel}/{part}")
    return frame, truth, {m: vector_column(frame, f"pred_{m}") for m in DECODE_MODES}


def read_test_metrics(directory: Path, rel: str) -> pd.DataFrame:
    path = directory / "metrics_test.csv"
    raw = path.read_bytes()
    df = pd.read_csv(io.BytesIO(raw))
    if (df.empty or not {"experiment", "split", "variant", "group", "emr"}.issubset(df)
            or not df["experiment"].eq(rel.split("/")[0]).all() or not df["split"].eq("test").all()
            or df.duplicated(["variant", "group"]).any() or set(df["variant"]) != set(DECODE_MODES)):
        raise ValueError(f"Invalid metrics_test.csv experiment, split or variant for {rel}")
    verify_run_file(rel, path, raw)
    return df


def verify_archive(*, repo_only: bool = False) -> dict[str, int]:
    """Verify historical inputs and effective artifact paths without writing files or loading a model."""
    catalog = archive_catalog()
    summary = {"documents": 0, "runs": 0, "run_files": 0, "snapshot_files": 0}
    for rel in catalog["documents"]:
        raw = (REPO_ROOT / rel).read_text(encoding="utf-8-sig")
        document = ([json.loads(line) for line in raw.splitlines() if line.strip()]
                    if rel.endswith(".jsonl") else json.loads(raw))
        verify_document(rel, document)
        summary["documents"] += 1
    if repo_only:
        return summary

    from src.dataset import load_data, verify_split_integrity

    corpus = load_data()
    registered_runs(REPO_ROOT)
    splits = {}
    for name in ("standard", "comp_gen", "proxy_ls"):
        path = REPO_ROOT / "splits" / f"{name}.json"
        split = json.loads(path.read_text(encoding="utf-8"))
        verify_split_integrity(corpus, split, split_file=path, require_parent=True)
        splits[name] = split
    for rel, record in archive_index().items():
        directory = resolve_data_path(Path("results") / rel)
        for name in (*record["files"], "metadata.json"):
            verify_run_file(rel, directory / name)
            summary["run_files"] += 1
        role = "proxy_ls" if record["tier"] == "proxy" else ("standard" if rel.startswith("A") else "comp_gen")
        meta = read_run_metadata(directory, rel, corpus, splits[role])
        pointer = json.loads((directory / "latest_best.json").read_text(encoding="utf-8"))
        selected = f"snapshots/step_{meta['best_step']:06d}"
        if pointer["snapshot_rel"] != selected or meta.get("best_snapshot") != selected:
            raise ValueError(f"Unexpected best snapshot path for {rel}")
        if set(pointer["files"]) != set(record["snapshot_files"]):
            raise ValueError(f"Unexpected snapshot inventory for {rel}")
        for name, expected in record["snapshot_files"].items():
            if file_sha256(directory / selected / name) != expected:
                raise ValueError(f"Snapshot SHA-256 mismatch for {rel}/{selected}/{name}")
            summary["snapshot_files"] += 1
        summary["runs"] += 1
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only verification of the reviewed wafer archives")
    parser.add_argument("--repo-only", action="store_true", help="Only verify repository JSON/JSONL inputs")
    args = parser.parse_args()
    try:
        result = verify_archive(repo_only=args.repo_only)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.exit(1, f"Archive verification failed: {exc}\\n")
    print("Verified repository inputs only" if args.repo_only else "Verified historical archive", result)


if __name__ == "__main__":
    main()
