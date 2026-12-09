"""Frozen registry loader & Streamlit cache helpers (SPEC v2.2 §5.2, §7.3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.dataset import WaferCorpus, load_data
from src.paths import REPO_ROOT, resolve_data_path, resolve_registry_path
from src.predict import load_checkpoint_bundle


def get_registry_path() -> Path:
    return resolve_registry_path()


@st.cache_data(show_spinner=False)
def load_frozen_registry(_mtime: float, reg_path_str: str) -> dict[str, Any]:
    p = Path(reg_path_str)
    if not p.exists():
        return {"version": "2.2", "status": "missing", "models": {}}
    return json.loads(p.read_text(encoding="utf-8"))


def get_current_registry() -> dict[str, Any]:
    p = get_registry_path()
    mtime = p.stat().st_mtime if p.exists() else 0.0
    return load_frozen_registry(mtime, str(p))


def resolve_registered_models(registry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return available validated model entries strictly from `frozen_registry.json`."""
    available: dict[str, dict[str, Any]] = {}
    models = registry.get("models", {})
    for exp_id, entry in models.items():
        demo_seed = str(entry.get("demo_seed", 42))
        runs = entry.get("runs", {})
        rel_run = runs.get(demo_seed) or (next(iter(runs.values())) if runs else None)
        if not rel_run:
            continue
        run_dir = resolve_data_path(Path("results") / rel_run)
        ckpt_path = run_dir / "best.pth"
        if ckpt_path.exists():
            available[exp_id] = {
                "experiment_id": exp_id,
                "demo_seed": demo_seed,
                "run_dir": run_dir,
                "checkpoint": ckpt_path,
                "mtime": ckpt_path.stat().st_mtime,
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
    if not available_models:
        return False
    for info in available_models.values():
        run_dir = Path(info["run_dir"])
        has_test_metrics = (run_dir / "metrics_test.csv").exists()
        has_test_preds = (run_dir / "predictions.csv").exists()
        if not (has_test_metrics or has_test_preds):
            return False
    return True


@st.cache_resource(show_spinner=False)
def get_cached_model_bundle(ckpt_path_str: str, _mtime: float) -> dict[str, Any]:
    return load_checkpoint_bundle(ckpt_path_str, device="cpu")


@st.cache_data(show_spinner=False)
def get_cached_corpus(raw_path_str: str, _mtime: float) -> WaferCorpus:
    return load_data(raw_path_str)


def try_load_corpus() -> WaferCorpus | None:
    p = resolve_data_path("data/raw.npz")
    if not p.exists():
        alt = resolve_data_path("data/Wafer_Map_Datasets.npz")
        p = alt if alt.exists() else p
    if not p.exists():
        return None
    return get_cached_corpus(str(p), p.stat().st_mtime)


@st.cache_data(show_spinner=False)
def load_defect_knowledge() -> dict[str, Any]:
    p = REPO_ROOT / "assets" / "defect_knowledge.json"
    if not p.exists():
        return {"disclaimer": "", "labels": {}}
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_demo_cases(_mtime: float) -> list[dict[str, Any]]:
    p = REPO_ROOT / "assets" / "demo_cases.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8")).get("cases", [])


@st.cache_data(show_spinner=False)
def load_registered_tables(registry_json_str: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load metrics.csv and per_class.csv strictly across runs listed in frozen_registry.json."""
    reg = json.loads(registry_json_str)
    m_frames: list[pd.DataFrame] = []
    pc_frames: list[pd.DataFrame] = []

    for exp_id, entry in reg.get("models", {}).items():
        for seed_str, rel_run in entry.get("runs", {}).items():
            run_dir = resolve_data_path(Path("results") / rel_run)
            m_path = run_dir / "metrics.csv"
            pc_path = run_dir / "per_class.csv"
            if m_path.exists():
                df_m = pd.read_csv(m_path)
                df_m["seed"] = int(seed_str)
                df_m["experiment"] = exp_id
                m_frames.append(df_m)
            if pc_path.exists():
                df_pc = pd.read_csv(pc_path)
                df_pc["seed"] = int(seed_str)
                df_pc["experiment"] = exp_id
                pc_frames.append(df_pc)

    metrics_df = pd.concat(m_frames, ignore_index=True) if m_frames else pd.DataFrame()
    per_class_df = pd.concat(pc_frames, ignore_index=True) if pc_frames else pd.DataFrame()
    return metrics_df, per_class_df
