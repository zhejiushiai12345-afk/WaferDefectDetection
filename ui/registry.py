"""Frozen registry loader & Streamlit cache helpers (SPEC v2.2 §5.2, §7.3)."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src import DECODE_MODES, LABEL_ORDER
from src.archive import verify_document, verify_run_file
from src.dataset import WaferCorpus, load_data
from src.paths import REPO_ROOT, archive_index, file_sha256, read_registry, resolve_data_path, resolve_registry_path
from src.predict import load_checkpoint_bundle


def get_registry_path() -> Path:
    return resolve_registry_path()


def load_frozen_registry(mtime_ns: int, reg_path_str: str) -> dict[str, Any]:
    _ = mtime_ns
    p = Path(reg_path_str)
    if not p.exists():
        return {"version": "2.2", "status": "missing", "models": {}}
    return read_registry(p)


def get_current_registry() -> dict[str, Any]:
    try:
        p = get_registry_path()
        mtime_ns = p.stat().st_mtime_ns if p.exists() else 0
        return load_frozen_registry(mtime_ns, str(p))
    except (OSError, ValueError) as exc:
        st.warning(f"注册表无法核验，暂时停用相关模型。{exc}")
        return {"status": "invalid", "models": {}}


def resolve_registered_models(registry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return available validated model entries strictly from `frozen_registry.json`."""
    available: dict[str, dict[str, Any]] = {}
    models = registry.get("models", {})
    for exp_id, entry in models.items():
        demo_seed = str(entry.get("demo_seed", 42))
        runs = entry.get("runs", {})
        rel_run = runs.get(demo_seed)
        if not rel_run:
            continue
        run_dir = resolve_data_path(Path("results") / rel_run)
        ckpt_path = run_dir / "best.pth"
        if ckpt_path.exists():
            st_stat = ckpt_path.stat()
            available[exp_id] = {
                "experiment_id": exp_id,
                "demo_seed": demo_seed,
                "run_dir": run_dir,
                "checkpoint": ckpt_path,
                "mtime": st_stat.st_mtime,
                "mtime_ns": st_stat.st_mtime_ns,
                "all_runs": runs,
            }
    return available


def is_test_demo_unlocked(
    registry: dict[str, Any],
    available_models: dict[str, dict[str, Any]],
) -> bool:
    """Return True only after D6 unified test evaluation is completed and registry is frozen."""
    if str(registry.get("status", "")).strip().lower() != "frozen":
        return False
    if not available_models or set(available_models) != set(registry.get("models", {})):
        return False
    try:
        index = archive_index()
    except (OSError, ValueError):
        return False
    for exp_id, info in available_models.items():
        run_dir = Path(info["run_dir"])
        entry = registry["models"][exp_id]
        rel = entry["runs"].get(str(entry.get("demo_seed", 42)))
        try:
            path = run_dir / "metrics_test.csv"
            if not path.is_file() or not rel or run_dir.name != Path(rel).name:
                return False
            if rel in index:
                verify_run_file(rel, path)
            else:
                df = pd.read_csv(path)
                if df.empty or not df["experiment"].eq(exp_id).all() or not df["split"].eq("test").all():
                    return False
        except (OSError, ValueError, KeyError):
            return False
    return True


def load_reviewed_split(name: str, corpus: WaferCorpus | None = None) -> dict[str, Any]:
    """Use the independently reviewed list for UI sample selection and split counts."""
    if name not in ("standard", "comp_gen", "proxy_ls"):
        raise ValueError(f"Unknown split {name!r}")
    rel = f"splits/{name}.json"
    doc = json.loads((REPO_ROOT / rel).read_text(encoding="utf-8-sig"))
    verify_document(rel, doc)
    if corpus is not None and corpus.dataset_fingerprint != doc["dataset_fingerprint"]:
        raise ValueError(f"Dataset fingerprint does not match {rel}")
    return doc


@st.cache_resource(show_spinner=False, max_entries=16)
def _model_for_content(path: str, digest: str, threshold_digest: str) -> dict[str, Any]:
    return load_checkpoint_bundle(path, device="cpu")


def get_cached_model_bundle(ckpt_path_str: str, mtime_ns: int) -> dict[str, Any]:
    """Both weight and threshold changes invalidate the cache, even under preserved mtimes."""
    path = Path(ckpt_path_str)
    sidecar = path.with_name("thresholds.json")
    return _model_for_content(
        ckpt_path_str, file_sha256(path), file_sha256(sidecar) if sidecar.exists() else "absent",
    )


@st.cache_data(show_spinner=False, max_entries=2)
def _corpus_for_content(path: str, digest: str) -> WaferCorpus:
    return load_data(path)


def get_cached_corpus(raw_path_str: str, mtime_ns: int) -> WaferCorpus:
    return _corpus_for_content(raw_path_str, file_sha256(Path(raw_path_str)))


def try_load_corpus() -> WaferCorpus | None:
    try:
        p = resolve_data_path("data/raw.npz")
        if not p.exists():
            p = resolve_data_path("data/Wafer_Map_Datasets.npz")
        if not p.exists():
            return None
        corpus = get_cached_corpus(str(p), p.stat().st_mtime_ns)
        load_reviewed_split("standard", corpus)
        return corpus
    except (OSError, ValueError, TypeError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        st.warning(f"数据集或标准划分无法核验，已停用内置样本。{exc}")
        return None


@st.cache_data(show_spinner=False)
def load_defect_knowledge() -> dict[str, Any]:
    p = REPO_ROOT / "assets" / "defect_knowledge.json"
    if not p.exists():
        return {"disclaimer": "", "labels": {}}
    return json.loads(p.read_text(encoding="utf-8"))


def load_demo_cases(mtime_ns: int) -> list[dict[str, Any]]:
    _ = mtime_ns
    p = REPO_ROOT / "assets" / "demo_cases.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8")).get("cases", [])


def get_registered_tables_signature(registry: dict[str, Any]) -> tuple[tuple[str, int, str], ...]:
    """Include the content digest since synchronization can preserve the old mtime."""
    sig: list[tuple[str, int, str]] = []
    for exp_id in sorted(registry.get("models", {}).keys()):
        entry = registry["models"][exp_id]
        for seed_str in sorted(entry.get("runs", {}).keys()):
            rel_run = entry["runs"][seed_str]
            run_dir = resolve_data_path(Path("results") / rel_run)
            for fname in ("metrics.csv", "per_class.csv"):
                fp = run_dir / fname
                try:
                    sig.append((str(fp), fp.stat().st_mtime_ns, hashlib.sha256(fp.read_bytes()).hexdigest()))
                except OSError:
                    sig.append((str(fp), 0, ""))
    return tuple(sig)


def _read_metric_table(path: Path, rel_run: str, exp_id: str, seed: int) -> pd.DataFrame:
    raw = path.read_bytes()
    df = pd.read_csv(io.BytesIO(raw))
    per_class = path.name == "per_class.csv"
    group, count = ("class", "support") if per_class else ("group", "n")
    metrics = ["precision", "recall", "f1"] if per_class else ["emr", "macro_f1"]
    required = {"experiment", "variant", "split", group, count, *metrics}
    if df.empty or not required.issubset(df):
        raise ValueError(f"空表或缺少列 {sorted(required.difference(df))}")
    if not df["experiment"].eq(exp_id).all() or ("seed" in df and not df["seed"].eq(seed).all()):
        raise ValueError("文件内实验或种子与注册表不符")
    if "run_id" in df and not df["run_id"].eq(Path(rel_run).name).all():
        raise ValueError("文件内运行编号不符")
    allowed = LABEL_ORDER if per_class else ("overall", "order_0", "order_1", "order_2", "order_3", "order_4", "order_3_4")
    if (not df["split"].isin(["val", "test"]).all() or not df["variant"].isin(DECODE_MODES).all()
            or not df[group].isin(allowed).all() or df.duplicated(["split", "variant", group]).any()):
        raise ValueError("划分、解码模式或分组不合法或重复")
    values = pd.to_numeric(df[count], errors="raise")
    if not (values.ge(0) & values.mod(1).eq(0)).all():
        raise ValueError(f"{count} 应为非负整数")
    df[count] = values.astype("int64")
    for metric in metrics:
        values = pd.to_numeric(df[metric], errors="raise")
        if not (values.between(0, 1) | (df[count].eq(0) & values.isna())).all():
            raise ValueError(f"{metric} 超出范围或缺失")
        df[metric] = values
    if rel_run in archive_index():
        verify_run_file(rel_run, path, raw)
    df["seed"] = seed
    return df


@st.cache_data(show_spinner=False)
def load_registered_tables(
    registry_json_str: str,
    file_sig: tuple[tuple[str, int, str], ...] = (),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load metrics.csv and per_class.csv strictly across runs listed in frozen_registry.json."""
    _ = file_sig
    reg = json.loads(registry_json_str)
    m_frames: list[pd.DataFrame] = []
    pc_frames: list[pd.DataFrame] = []
    warnings = []

    for exp_id, entry in reg.get("models", {}).items():
        for seed_str, rel_run in entry.get("runs", {}).items():
            run_dir = resolve_data_path(Path("results") / rel_run)
            for fname, frames in (("metrics.csv", m_frames), ("per_class.csv", pc_frames)):
                try:
                    frames.append(_read_metric_table(run_dir / fname, rel_run, exp_id, int(seed_str)))
                except (OSError, ValueError, TypeError, OverflowError) as exc:
                    detail = "文件未同步" if isinstance(exc, FileNotFoundError) else str(exc)
                    warnings.append(f"{exp_id} / seed {seed_str} 的 {fname} 已跳过。{detail}")

    metrics_df = pd.concat(m_frames, ignore_index=True) if m_frames else pd.DataFrame()
    per_class_df = pd.concat(pc_frames, ignore_index=True) if pc_frames else pd.DataFrame()
    metrics_df.attrs["issues"] = warnings
    return metrics_df, per_class_df
