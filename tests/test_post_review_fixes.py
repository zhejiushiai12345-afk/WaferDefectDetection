"""Regression & behavioral tests covering post-review hardening fixes (Round 1, Round 2 & Round 3).

All write tests run strictly on CPU inside temporary directories (`tmp_path`)
and never mutate frozen datasets, splits, manifests, registries, or Drive assets.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import inspect
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from scripts.boundary_sensitivity_audit import _collect_archive_mismatches
from scripts.statistical_rigor_audit import (
    _holm_adjust,
    _recover_verified_budget,
    _replay_group_b_training_draws,
)
from src.augment import (
    build_pairs,
    build_proxy_ls_split_and_manifest,
    compute_pairs_fingerprint,
    save_proxy_ls_artifacts,
    save_synthetic_artifacts,
)
from src.dataset import (
    compute_split_fingerprint,
    download_mixedwm38,
    import_and_save_canonical,
    load_data,
    make_splits,
    verify_split_integrity,
)
from src.evaluate import evaluate_checkpoint, sigmoid
from src.paths import REPO_ROOT, atomic_write_text, find_registered_run
import src.train as train_mod
from src.train import _assert_run_dir_writable, recover_best_snapshot, train, validate_training_config
from tests.test_review_fixes import _build_mini_project, _make_circular_wafer
from ui.registry import (
    get_cached_corpus,
    get_cached_model_bundle,
    get_registered_tables_signature,
    load_demo_cases,
    load_frozen_registry,
    load_registered_tables,
)
from ui.synthesis_lab import _load_pairs_manifest


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_notebook_function(cell_index: int, func_name: str) -> Any:
    """Compile only imports + target function definition from a notebook code cell."""
    nb = json.loads((REPO_ROOT / "notebooks" / "colab_bootstrap.ipynb").read_text(encoding="utf-8"))
    raw_lines = nb["cells"][cell_index]["source"]
    clean_src = "".join(ln for ln in raw_lines if not ln.lstrip().startswith(("%", "!")))
    tree = ast.parse(clean_src)
    kept = [
        node
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        or (isinstance(node, ast.FunctionDef) and node.name == func_name)
    ]
    mod = ast.Module(body=kept, type_ignores=[])
    ns: dict[str, Any] = {}
    exec(compile(mod, f"colab_bootstrap_cell{cell_index}", "exec"), ns)
    return ns[func_name]


def test_all_18_frozen_configs_pass_validate_training_config() -> None:
    cfg_files = sorted((REPO_ROOT / "configs").glob("*.json"))
    assert len(cfg_files) == 18
    for p in cfg_files:
        cfg = json.loads(p.read_text(encoding="utf-8"))
        validate_training_config(cfg)


def test_validate_training_config_rejects_mismatched_contracts() -> None:
    base_bce = json.loads((REPO_ROOT / "configs" / "A1.json").read_text(encoding="utf-8"))
    base_wbce = json.loads((REPO_ROOT / "configs" / "B2.json").read_text(encoding="utf-8"))
    base_focal = json.loads((REPO_ROOT / "configs" / "A5.json").read_text(encoding="utf-8"))

    with pytest.raises(ValueError, match="weight_rule"):
        validate_training_config(dict(base_bce, weight_rule="sqrt_neg_pos_ratio_cap"))
    with pytest.raises(ValueError, match="weight_rule"):
        validate_training_config(dict(base_wbce, weight_rule="none"))
    with pytest.raises(ValueError, match="weight_rule"):
        validate_training_config(dict(base_focal, weight_rule="sqrt_neg_pos_ratio_cap"))
    with pytest.raises(ValueError, match="threshold"):
        validate_training_config(dict(base_wbce, threshold=0.3))
    with pytest.raises(ValueError, match="decode_protocol"):
        validate_training_config(dict(base_wbce, decode_protocol=["raw"]))
    with pytest.raises(ValueError, match="max_steps"):
        validate_training_config(dict(base_wbce, max_steps=0))
    with pytest.raises(ValueError, match="batch_size"):
        validate_training_config(dict(base_wbce, batch_size=0))
    with pytest.raises(ValueError, match="lr"):
        validate_training_config(dict(base_wbce, lr=-1e-3))


def test_registered_run_dir_protection_both_registries(tmp_path: Path) -> None:
    frozen = json.loads((REPO_ROOT / "results" / "frozen_registry.json").read_text(encoding="utf-8"))
    diag = json.loads((REPO_ROOT / "results" / "diagnostic_registry.json").read_text(encoding="utf-8"))

    a1_rel = frozen["models"]["A1"]["runs"]["42"]
    b6_rel = diag["models"]["B6_local_s5"]["runs"]["42"]

    for rel_run in (a1_rel, b6_rel):
        target = tmp_path / "results" / rel_run
        # 1. Registered path does NOT exist yet -> MUST be rejected
        assert not target.exists()
        with pytest.raises(FileExistsError, match="registered run directory"):
            _assert_run_dir_writable(target, tmp_path)

        # 2. Registered path exists and is EMPTY -> MUST still be rejected
        target.mkdir(parents=True, exist_ok=True)
        assert not any(target.iterdir())
        with pytest.raises(FileExistsError, match="registered run directory"):
            _assert_run_dir_writable(target, tmp_path)

    # 3. Ordinary new path (missing or empty) -> allowed
    fresh_missing = tmp_path / "results" / "A1" / "seed42" / "run_brand_new_999"
    _assert_run_dir_writable(fresh_missing, tmp_path)

    fresh_empty = tmp_path / "results" / "A1" / "seed42" / "run_brand_new_empty"
    fresh_empty.mkdir(parents=True, exist_ok=True)
    _assert_run_dir_writable(fresh_empty, tmp_path)

    # 4. Ordinary non-empty directory -> rejected
    (fresh_empty / "sentinel.txt").write_text("occupied", encoding="utf-8")
    with pytest.raises(FileExistsError, match="non-empty"):
        _assert_run_dir_writable(fresh_empty, tmp_path)


def test_load_data_read_only_and_import_overwrite_protection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w0 = _make_circular_wafer([(25, 25)])
    w0[25, 26] = 3
    w1 = _make_circular_wafer([(10, 10)])
    arr_0 = np.stack([w0, w1], axis=0)
    arr_1 = np.array([[1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int32)

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_src = data_dir / "Wafer_Map_Datasets.npz"
    np.savez(raw_src, arr_0=arr_0, arr_1=arr_1)
    orig_sha = _sha256_file(raw_src)
    orig_mtime_ns = raw_src.stat().st_mtime_ns

    # 1. load_data on non-canonical file normalizes strictly in memory without touching disk
    corpus_mem = load_data(raw_src)
    assert len(corpus_mem.sample_ids) == 2
    assert np.all(np.isin(corpus_mem.wafers, [0, 1, 2]))
    assert corpus_mem.audit["raw_import_clamped_val3_pixels"] == 1
    assert _sha256_file(raw_src) == orig_sha
    assert raw_src.stat().st_mtime_ns == orig_mtime_ns

    # 2. Refusal of in-place overwrite
    with pytest.raises(ValueError, match="in-place"):
        import_and_save_canonical(raw_src, raw_src)

    # 3. Explicit import succeeds and protects existing target on repeat
    dest_raw = data_dir / "raw.npz"
    c_saved = import_and_save_canonical(raw_src, dest_raw)
    assert dest_raw.exists()
    assert c_saved.dataset_fingerprint == corpus_mem.dataset_fingerprint
    with pytest.raises(FileExistsError):
        import_and_save_canonical(raw_src, dest_raw)

    # 4. download_mixedwm38 reuses matching raw.npz and rejects conflicting source
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))
    big_wafers = np.repeat(arr_0, 50, axis=0)
    big_labels = np.repeat(arr_1, 50, axis=0)
    np.savez(raw_src, arr_0=big_wafers, arr_1=big_labels)
    assert raw_src.stat().st_size >= 100_000

    with pytest.raises(ValueError, match="conflicts"):
        download_mixedwm38(dest_raw_npz=dest_raw)

    import_and_save_canonical(raw_src, dest_raw, overwrite=True)
    mtime_before = dest_raw.stat().st_mtime_ns
    reused = download_mixedwm38(dest_raw_npz=dest_raw)
    assert reused == dest_raw
    assert dest_raw.stat().st_mtime_ns == mtime_before


def test_make_splits_protects_frozen_splits_from_overwrite(tmp_path: Path) -> None:
    proj = _build_mini_project(tmp_path)
    corpus = proj["corpus"]
    sp_dir = tmp_path / "frozen_splits_guard"

    std1, cg1 = make_splits(corpus, seed=42, b_two_mix_ratio=0.25, save_dir=sp_dir)
    std_file = sp_dir / "standard.json"
    cg_file = sp_dir / "comp_gen.json"
    std_sha, std_mtime = _sha256_file(std_file), std_file.stat().st_mtime_ns
    cg_sha, cg_mtime = _sha256_file(cg_file), cg_file.stat().st_mtime_ns

    # 1. Identical parameters verify & reuse without rewriting either file
    std2, cg2 = make_splits(corpus, seed=42, b_two_mix_ratio=0.25, save_dir=sp_dir)
    assert std2["split_fingerprint"] == std1["split_fingerprint"]
    assert cg2["split_fingerprint"] == cg1["split_fingerprint"]
    assert _sha256_file(std_file) == std_sha and std_file.stat().st_mtime_ns == std_mtime
    assert _sha256_file(cg_file) == cg_sha and cg_file.stat().st_mtime_ns == cg_mtime

    # 2. Conflicting seed MUST raise FileExistsError and leave BOTH old files untouched
    with pytest.raises(FileExistsError, match="Refusing to overwrite frozen splits"):
        make_splits(corpus, seed=43, b_two_mix_ratio=0.25, save_dir=sp_dir)
    assert _sha256_file(std_file) == std_sha and std_file.stat().st_mtime_ns == std_mtime
    assert _sha256_file(cg_file) == cg_sha and cg_file.stat().st_mtime_ns == cg_mtime

    # 3. Conflicting b_two_mix_ratio MUST raise FileExistsError and leave BOTH old files untouched
    with pytest.raises(FileExistsError, match="Refusing to overwrite frozen splits"):
        make_splits(corpus, seed=42, b_two_mix_ratio=0.50, save_dir=sp_dir)
    assert _sha256_file(std_file) == std_sha and std_file.stat().st_mtime_ns == std_mtime
    assert _sha256_file(cg_file) == cg_sha and cg_file.stat().st_mtime_ns == cg_mtime


def test_interval_train_loss_exact_sample_weighted_mean_with_uneven_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _build_mini_project(tmp_path)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))

    cg_doc = json.loads(Path(proj["base_cfg"]["split_path"]).read_text(encoding="utf-8"))
    n_raw = len(cg_doc["train_ids"])
    assert n_raw >= 6
    batch_size = n_raw - 3  # Uneven 2-batch epoch: batch1=(n_raw-3), batch2=3
    n1, n2 = batch_size, n_raw - batch_size
    assert n1 != n2 and n2 == 3

    class _KnownBatchLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.train_calls = 0

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            if logits.requires_grad:
                self.train_calls += 1
                val = 1.0 if self.train_calls == 1 else 5.0
                return logits.sum() * 0.0 + val
            return torch.tensor(0.25, device=logits.device, dtype=logits.dtype)

    monkeypatch.setattr(train_mod, "build_loss", lambda *a, **kw: _KnownBatchLoss())
    cfg = dict(proj["base_cfg"], batch_size=batch_size)
    res = train(
        cfg,
        max_steps_override=2,
        eval_interval_override=2,
        run_id_override="run_weighted_loss_exact",
        device_override="cpu",
    )

    log_path = Path(res["run_dir"]) / "train_log.csv"
    with log_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1

    expected_weighted = (1.0 * n1 + 5.0 * n2) / float(n1 + n2)
    unweighted_mean = 3.0
    assert abs(expected_weighted - unweighted_mean) > 0.5
    assert abs(float(rows[0]["train_loss"]) - expected_weighted) < 1e-5
    assert abs(float(rows[0]["last_batch_train_loss"]) - 5.0) < 1e-5

    # Reusing the same non-empty run_id must be rejected immediately
    with pytest.raises(FileExistsError, match="non-empty"):
        train(
            cfg,
            max_steps_override=1,
            eval_interval_override=1,
            run_id_override="run_weighted_loss_exact",
            device_override="cpu",
        )


def test_dataloader_replay_matches_train_on_truncated_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _build_mini_project(tmp_path)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))

    b2_cfg = {
        **proj["base_cfg"],
        "experiment_id": "B2",
        "augmentation": "union_direct",
        "synthetic_path": str(proj["syn_paths"]["b2_npz"]),
        "pairs_path": str(proj["syn_paths"]["pairs_jsonl"]),
        "synthetic_ratio": 0.25,
        "max_area": 1,
    }
    cg_doc = json.loads(Path(b2_cfg["split_path"]).read_text(encoding="utf-8"))
    n_raw = len(cg_doc["train_ids"])
    batch_size = max(2, n_raw // 4)
    assert batch_size * 2 < n_raw  # Strictly truncated partial epoch (2 steps < 1 full epoch)

    b2_cfg["batch_size"] = batch_size

    # Spy on train_mod.DataLoader to record exact batch-by-batch sample IDs and label vectors seen by train()
    captured_train_batches: list[tuple[list[str], np.ndarray]] = []
    orig_dataloader = train_mod.DataLoader

    class _SpyDataLoader:
        def __init__(self, dataset: Any, *args: Any, **kwargs: Any) -> None:
            self._inner = orig_dataloader(dataset, *args, **kwargs)
            self._is_train_loader = bool(kwargs.get("shuffle", False))

        def __iter__(self):
            for batch in self._inner:
                if self._is_train_loader and len(captured_train_batches) < 2:
                    _, yb, ids_b, is_aug_b = batch
                    captured_train_batches.append(
                        (
                            list(ids_b),
                            yb.detach().cpu().numpy().copy(),
                            is_aug_b.detach().cpu().numpy().astype(np.int32).copy(),
                        )
                    )
                yield batch

        def __len__(self) -> int:
            return len(self._inner)

    monkeypatch.setattr(train_mod, "DataLoader", _SpyDataLoader)
    res = train(
        b2_cfg,
        max_steps_override=2,
        eval_interval_override=2,
        run_id_override="run_trunc_replay_parity",
        device_override="cpu",
    )
    meta = res["metadata"]

    corpus = proj["corpus"]
    raw_idxs = [corpus.id_to_index[sid] for sid in cg_doc["train_ids"]]
    raw_y = corpus.y[raw_idxs]
    with np.load(b2_cfg["synthetic_path"], allow_pickle=False) as sz:
        aug_y = sz["y"].astype(np.float64)
        aug_ids = [str(s) for s in sz["pair_ids"].tolist()]

    replay = _replay_group_b_training_draws(
        raw_y,
        aug_y,
        seed=int(b2_cfg["seed"]),
        max_steps=2,
        batch_size=batch_size,
        raw_ids=list(cg_doc["train_ids"]),
        aug_ids=aug_ids,
        return_batches=True,
    )
    assert isinstance(replay, dict)
    assert replay["raw_drawn"] == int(meta["raw_samples_drawn_total"])
    assert replay["aug_drawn"] == int(meta["augmented_samples_drawn_total"])
    assert len(captured_train_batches) == 2
    assert len(replay["batches"]) == 2
    for step_idx in range(2):
        actual_ids, actual_y, actual_is_aug = captured_train_batches[step_idx]
        rep_batch = replay["batches"][step_idx]
        assert actual_ids == rep_batch["sample_ids"], f"Batch {step_idx + 1} ID sequence mismatch"
        assert np.allclose(actual_y, rep_batch["labels"], atol=1e-6), f"Batch {step_idx + 1} label vector mismatch"
        assert np.array_equal(actual_is_aug, rep_batch["is_aug"]), f"Batch {step_idx + 1} is_aug flag mismatch"


def test_sigmoid_extreme_logits_zero_runtime_warnings() -> None:
    logits = np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0], dtype=np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        probs = sigmoid(logits)
    assert len(caught) == 0, f"Unexpected warnings from sigmoid: {[str(w.message) for w in caught]}"
    assert probs.dtype == np.float32
    assert np.all(np.isfinite(probs))
    assert probs[0] == 0.0
    assert abs(float(probs[2]) - 0.5) < 1e-6
    assert probs[4] == 1.0


def test_streamlit_cache_signatures_and_updated_csv_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for fn in (
        load_frozen_registry,
        get_cached_model_bundle,
        get_cached_corpus,
        load_demo_cases,
        load_registered_tables,
        _load_pairs_manifest,
    ):
        params = list(inspect.signature(fn).parameters.keys())
        assert all(not p.startswith("_") for p in params), f"{fn.__name__} has ignored cache arg: {params}"

    reg_file = tmp_path / "frozen_registry.json"
    reg_file.write_text(json.dumps({"version": "2.2", "status": "v1", "models": {}}), encoding="utf-8")
    m1 = reg_file.stat().st_mtime_ns
    assert load_frozen_registry(m1, str(reg_file))["status"] == "v1"

    reg_file.write_text(json.dumps({"version": "2.2", "status": "v2", "models": {}}), encoding="utf-8")
    os.utime(reg_file, ns=(m1 + 1_000_000_000, m1 + 1_000_000_000))
    m2 = reg_file.stat().st_mtime_ns
    assert load_frozen_registry(m2, str(reg_file))["status"] == "v2"

    # End-to-end behavioral test: updating metrics.csv actually returns the new EMR value
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))
    run_dir = tmp_path / "results" / "A1" / "seed42" / "r1"
    run_dir.mkdir(parents=True, exist_ok=True)
    m_csv = run_dir / "metrics.csv"
    m_csv.write_text("experiment,split,variant,group,n,emr,macro_f1\nA1,test,raw,overall,10,0.8,0.8\n", encoding="utf-8")

    reg = {"models": {"A1": {"runs": {"42": "A1/seed42/r1"}}}}
    reg_str = json.dumps(reg, sort_keys=True)
    sig1 = get_registered_tables_signature(reg)
    df1, _ = load_registered_tables(reg_str, file_sig=sig1)
    assert float(df1["emr"].iloc[0]) == pytest.approx(0.8)

    cm1 = m_csv.stat().st_mtime_ns
    m_csv.write_text("experiment,split,variant,group,n,emr,macro_f1\nA1,test,raw,overall,10,0.925,0.925\n", encoding="utf-8")
    os.utime(m_csv, ns=(cm1 + 1_000_000_000, cm1 + 1_000_000_000))
    sig2 = get_registered_tables_signature(reg)
    assert sig2 != sig1
    df2, _ = load_registered_tables(reg_str, file_sig=sig2)
    assert float(df2["emr"].iloc[0]) == pytest.approx(0.925)


def test_colab_notebook_existing_dir_source_switch_and_split_mismatch_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_fn = _extract_notebook_function(2, "sync_workspace_from_source")
    self_check_fn = _extract_notebook_function(3, "run_environment_self_check")

    # 1. Real git repo + bundle behavioral test: switch existing work_dir from bundle -> github remote
    upstream = tmp_path / "upstream_repo"
    upstream.mkdir()
    subprocess.run(["git", "-C", str(upstream), "init", "-b", "master"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(upstream), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(upstream), "config", "user.name", "Test"], check=True)

    (upstream / "README.md").write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(upstream), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(upstream), "commit", "-m", "c1"], check=True, capture_output=True)
    c1 = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()

    bundle_path = tmp_path / "repo.bundle"
    subprocess.run(["git", "-C", str(upstream), "bundle", "create", str(bundle_path), "master"], check=True, capture_output=True)

    # Advance upstream to c2 (simulating newer GitHub commit than older Drive bundle)
    (upstream / "README.md").write_text("v2\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(upstream), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(upstream), "commit", "-m", "c2"], check=True, capture_output=True)
    c2 = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    assert c1 != c2

    work_dir = tmp_path / "work_clone"
    res_bundle = sync_fn(str(work_dir), "bundle", str(upstream), str(bundle_path), "master")
    assert res_bundle["source_label"] == "drive_bundle"
    assert res_bundle["head_commit"] == c1

    # Switch existing work_dir explicitly to github_remote -> MUST advance to c2 (not stay stuck on bundle c1!)
    res_gh = sync_fn(str(work_dir), "github", str(upstream), str(bundle_path), "master")
    assert res_gh["source_label"] == "github_remote"
    assert res_gh["head_commit"] == c2
    origin_url = subprocess.check_output(["git", "-C", str(work_dir), "remote", "get-url", "origin"], text=True).strip()
    assert origin_url == str(upstream)

    # Switching back to older ancestor bundle must fail BEFORE touching origin URL
    with pytest.raises(RuntimeError, match="无法快进"):
        sync_fn(str(work_dir), "bundle", str(upstream), str(bundle_path), "master")
    origin_after_fail = subprocess.check_output(["git", "-C", str(work_dir), "remote", "get-url", "origin"], text=True).strip()
    assert origin_after_fail == str(upstream), "Failed switch must preserve existing origin URL"

    # Dirty local modification (while upstream modifies a different file) must fail without modifying origin or local file
    (upstream / "other.txt").write_text("upstream_other\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(upstream), "add", "other.txt"], check=True)
    subprocess.run(["git", "-C", str(upstream), "commit", "-m", "c3_other"], check=True, capture_output=True)

    (work_dir / "README.md").write_text("local_uncommitted_edit\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="未提交修改"):
        sync_fn(str(work_dir), "github", str(upstream), str(bundle_path), "master")
    assert (work_dir / "README.md").read_text(encoding="utf-8") == "local_uncommitted_edit\n"
    assert subprocess.check_output(["git", "-C", str(work_dir), "rev-parse", "HEAD"], text=True).strip() == c2

    # Clean dirty edit, then commit a diverged local commit -> must fail BEFORE modifying origin
    subprocess.run(["git", "-C", str(work_dir), "checkout", "--", "README.md"], check=True)
    (work_dir / "README.md").write_text("local_diverge\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(work_dir), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(work_dir), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(work_dir), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(work_dir), "commit", "-m", "diverge"], check=True, capture_output=True)
    with pytest.raises(RuntimeError, match="无法快进"):
        sync_fn(str(work_dir), "github", str(upstream), str(bundle_path), "master")

    # 2. Cell 3 self-check behavioral test: parent corruption invalidates child splits in verified_splits
    mini_sc_dir = tmp_path / "mini_sc"
    mini_sc_dir.mkdir(parents=True, exist_ok=True)
    proj = _build_mini_project(mini_sc_dir)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(mini_sc_dir))
    sp_root = mini_sc_dir / "splits"

    # Case A: comp_gen corrupted -> comp_gen gets FP MISMATCH, standard stays verified
    cg_file = sp_root / "comp_gen.json"
    orig_cg_text = cg_file.read_text(encoding="utf-8")
    cg_doc = json.loads(orig_cg_text)
    cg_doc["split_fingerprint"] = "0000deadbeef0000"
    cg_file.write_text(json.dumps(cg_doc, indent=2), encoding="utf-8")

    report = self_check_fn(
        repo_root=mini_sc_dir,
        raw_npz_path=proj["raw_npz"],
        splits_root=sp_root,
    )
    assert any("FP MISMATCH" in w and "comp_gen.json" in w for w in report["warnings"])
    assert "comp_gen.json" not in report["verified_splits"]

    # Case B: restore comp_gen, corrupt parent standard.json -> child comp_gen MUST NOT be listed as verified
    cg_file.write_text(orig_cg_text, encoding="utf-8")
    std_file = sp_root / "standard.json"
    std_doc = json.loads(std_file.read_text(encoding="utf-8"))
    std_doc["split_fingerprint"] = "ffff0000deadbeef"
    std_file.write_text(json.dumps(std_doc, indent=2), encoding="utf-8")

    report_parent_bad = self_check_fn(
        repo_root=mini_sc_dir,
        raw_npz_path=proj["raw_npz"],
        splits_root=sp_root,
    )
    assert any("FP MISMATCH" in w and "standard.json" in w for w in report_parent_bad["warnings"])
    assert any("PARENT UNVERIFIED" in w and "comp_gen.json" in w for w in report_parent_bad["warnings"])
    assert "standard.json" not in report_parent_bad["verified_splits"]
    assert "comp_gen.json" not in report_parent_bad["verified_splits"]


def test_frozen_write_bypass_paths_protected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = _build_mini_project(tmp_path)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))
    corpus = proj["corpus"]
    cg_doc = json.loads((proj["splits_dir"] / "comp_gen.json").read_text(encoding="utf-8"))

    # 1. save_synthetic_artifacts refuses overwriting existing synthetic outputs by default
    syn_dir = proj["syn_paths"]["pairs_jsonl"].parent
    b2_npz = proj["syn_paths"]["b2_npz"]
    pairs_jsonl = proj["syn_paths"]["pairs_jsonl"]
    b2_sha, b2_mtime = _sha256_file(b2_npz), b2_npz.stat().st_mtime_ns
    p_sha, p_mtime = _sha256_file(pairs_jsonl), pairs_jsonl.stat().st_mtime_ns

    pools_alt = build_pairs(corpus, cg_doc["train_ids"], ratio=0.25, max_area=1, seed=43)
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        save_synthetic_artifacts(
            pools_alt,
            out_dir=syn_dir,
            dataset_fingerprint=corpus.dataset_fingerprint,
            split_fingerprint=cg_doc["split_fingerprint"],
            mirror_to_repo=False,
        )
    assert _sha256_file(b2_npz) == b2_sha and b2_npz.stat().st_mtime_ns == b2_mtime
    assert _sha256_file(pairs_jsonl) == p_sha and pairs_jsonl.stat().st_mtime_ns == p_mtime

    # Writing to a fresh isolated out_dir succeeds cleanly
    fresh_syn = tmp_path / "fresh_syn_out"
    saved_fresh = save_synthetic_artifacts(
        pools_alt,
        out_dir=fresh_syn,
        dataset_fingerprint=corpus.dataset_fingerprint,
        split_fingerprint=cg_doc["split_fingerprint"],
        mirror_to_repo=False,
    )
    assert saved_fresh["pairs_jsonl"].exists() and saved_fresh["b2_npz"].exists()

    # 2. Train a miniature run, register it in a temporary frozen_registry.json, and verify evaluate_checkpoint
    #    & recover_best_snapshot protection
    a1_cfg = {
        **proj["base_cfg"],
        "experiment_id": "A1",
        "loss": "bce",
        "weight_rule": "none",
        "split_path": str(proj["splits_dir"] / "standard.json"),
    }
    res = train(
        a1_cfg,
        max_steps_override=2,
        eval_interval_override=2,
        run_id_override="run_reg_eval_guard",
        device_override="cpu",
    )
    run_dir = Path(res["run_dir"])
    ckpt_path = Path(res["checkpoint"])
    meta_path = run_dir / "metadata.json"

    # Initial unregistered val evaluation writes metrics_val.csv
    evaluate_checkpoint(ckpt_path, split_name="val", device="cpu", corpus=corpus, save_outputs=True)
    m_val = run_dir / "metrics_val.csv"
    assert m_val.exists()
    m_val_sha, m_val_mtime = _sha256_file(m_val), m_val.stat().st_mtime_ns
    meta_sha, meta_mtime = _sha256_file(meta_path), meta_path.stat().st_mtime_ns

    # Register this run in temporary Drive frozen_registry.json
    reg_dir = tmp_path / "results"
    reg_dir.mkdir(parents=True, exist_ok=True)
    rel_run = "A1/seed42/run_reg_eval_guard"
    (reg_dir / "frozen_registry.json").write_text(
        json.dumps({"status": "frozen", "models": {"A1": {"runs": {"42": rel_run}}}}),
        encoding="utf-8",
    )

    # 2a. Default evaluate_checkpoint on registered frozen run MUST be read-only (zero writes)
    ev_ro = evaluate_checkpoint(ckpt_path, split_name="val", device="cpu", corpus=corpus)
    assert "modes" in ev_ro
    assert _sha256_file(m_val) == m_val_sha and m_val.stat().st_mtime_ns == m_val_mtime

    # 2b. Explicit save_outputs=True without output_dir on registered run raises FileExistsError
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        evaluate_checkpoint(ckpt_path, split_name="val", device="cpu", corpus=corpus, save_outputs=True)
    assert _sha256_file(m_val) == m_val_sha and m_val.stat().st_mtime_ns == m_val_mtime

    # 2c. Passing isolated output_dir writes cleanly there while leaving original run_dir untouched
    reval_dir = tmp_path / "isolated_reval"
    ev_iso = evaluate_checkpoint(ckpt_path, split_name="val", device="cpu", corpus=corpus, output_dir=reval_dir)
    assert ev_iso["run_dir"] == str(reval_dir)
    assert (reval_dir / "metrics_val.csv").exists()
    assert _sha256_file(m_val) == m_val_sha and m_val.stat().st_mtime_ns == m_val_mtime

    # 3a. recover_best_snapshot refuses in-place recovery on registered / completed runs
    with pytest.raises(FileExistsError, match="Refusing in-place snapshot recovery"):
        recover_best_snapshot(run_dir)
    assert _sha256_file(meta_path) == meta_sha and meta_path.stat().st_mtime_ns == meta_mtime

    # 3b. Recovery into a fresh target_dir succeeds without modifying source run_dir
    rec_copy = tmp_path / "recovered_copy"
    rec_res = recover_best_snapshot(run_dir, target_dir=rec_copy)
    assert "snapshot_rel" in rec_res
    assert (rec_copy / "best.pth").exists()
    assert _sha256_file(meta_path) == meta_sha and meta_path.stat().st_mtime_ns == meta_mtime

    # 3c. Unregistered interrupted (status="running") run still recovers in-place cleanly
    unreg_res = train(
        a1_cfg,
        max_steps_override=2,
        eval_interval_override=2,
        run_id_override="run_unreg_interrupted",
        device_override="cpu",
    )
    unreg_dir = Path(unreg_res["run_dir"])
    unreg_meta = json.loads((unreg_dir / "metadata.json").read_text(encoding="utf-8"))
    unreg_meta["status"] = "running"
    (unreg_dir / "metadata.json").write_text(json.dumps(unreg_meta, indent=2), encoding="utf-8")
    in_place = recover_best_snapshot(unreg_dir)
    assert "snapshot_rel" in in_place and (unreg_dir / "best.pth").exists()


def test_split_lineage_and_derived_subset_tampering_rejected(tmp_path: Path) -> None:
    proj = _build_mini_project(tmp_path)
    base_corpus = proj["corpus"]

    # Add synthetic L+S samples so proxy_ls can be derived cleanly
    extra_w, extra_y = [], []
    for k in range(12):
        w = _make_circular_wafer([(18 + k % 4, 20), (19 + k % 4, 21), (30, 15 + k)])
        y = np.zeros(8, dtype=np.float32)
        y[4] = 1.0  # L
        y[6] = 1.0  # S
        extra_w.append(w)
        extra_y.append(y)
    src_npz = tmp_path / "src_lineage.npz"
    np.savez_compressed(
        src_npz,
        wafers=np.concatenate([base_corpus.wafers, np.stack(extra_w, axis=0)], axis=0),
        y=np.concatenate([base_corpus.y, np.stack(extra_y, axis=0)], axis=0),
    )
    raw_npz = tmp_path / "data_lineage" / "raw.npz"
    corpus = import_and_save_canonical(src_npz, raw_npz)
    sp_dir = tmp_path / "splits_lineage"
    std_doc, cg_doc = make_splits(corpus, seed=42, b_two_mix_ratio=0.5, save_dir=sp_dir)
    built = build_proxy_ls_split_and_manifest(corpus, cg_doc, target_pairs=4, seed=42)
    proxy_paths = save_proxy_ls_artifacts(
        built, split_out_dir=sp_dir, syn_out_dir=tmp_path / "syn_lineage", mirror_to_repo=False
    )

    # save_proxy_ls_artifacts refuses overwriting existing proxy_ls.json by default
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        save_proxy_ls_artifacts(
            built, split_out_dir=sp_dir, syn_out_dir=tmp_path / "syn_lineage", mirror_to_repo=False
        )

    std_file = sp_dir / "standard.json"
    cg_file = sp_dir / "comp_gen.json"
    proxy_file = proxy_paths["split_json"]
    proxy_doc = json.loads(proxy_file.read_text(encoding="utf-8"))

    # Valid chain passes completely
    assert verify_split_integrity(corpus, std_doc, split_file=std_file)["split_fingerprint"] == std_doc["split_fingerprint"]
    assert verify_split_integrity(corpus, cg_doc, split_file=cg_file, require_parent=True)["parent_verified"] is True
    assert verify_split_integrity(corpus, proxy_doc, split_file=proxy_file, require_parent=True)["parent_verified"] is True

    # 1. Tamper proxy_ls.eval_single_l_ids (swap with train ID)
    bad_p1 = json.loads(json.dumps(proxy_doc))
    if bad_p1["eval_single_l_ids"]:
        bad_p1["eval_single_l_ids"][0] = bad_p1["train_ids"][0]
    else:
        bad_p1["eval_single_l_ids"] = [bad_p1["train_ids"][0]]
    with pytest.raises(ValueError, match="eval_single_l_ids"):
        verify_split_integrity(corpus, bad_p1, split_file=proxy_file, require_parent=True)

    # 2. Tamper proxy_ls.eval_single_s_ids (swap with test ID from standard)
    bad_p2 = json.loads(json.dumps(proxy_doc))
    if bad_p2["eval_single_s_ids"]:
        bad_p2["eval_single_s_ids"][0] = std_doc["test_ids"][0]
    else:
        bad_p2["eval_single_s_ids"] = [std_doc["test_ids"][0]]
    with pytest.raises(ValueError, match="eval_single_s_ids"):
        verify_split_integrity(corpus, bad_p2, split_file=proxy_file, require_parent=True)

    # 3. Tamper comp_gen.test_subsets.order_3_4 with a train ID
    bad_cg1 = json.loads(json.dumps(cg_doc))
    bad_cg1["test_subsets"]["order_3_4"] = [cg_doc["train_ids"][0]]
    with pytest.raises(ValueError, match="test_subsets"):
        verify_split_integrity(corpus, bad_cg1, split_file=cg_file, require_parent=True)

    # 4. Clear comp_gen.excluded_train_ids
    bad_cg2 = json.loads(json.dumps(cg_doc))
    bad_cg2["excluded_train_ids"] = []
    with pytest.raises(ValueError, match="exact partition"):
        verify_split_integrity(corpus, bad_cg2, split_file=cg_file, require_parent=True)

    # 5. Swap 1 ID between comp_gen train/val AND recompute self-fingerprint -> parent partition check rejects!
    bad_cg3 = json.loads(json.dumps(cg_doc))
    t0, v0 = bad_cg3["train_ids"][0], bad_cg3["val_ids"][0]
    bad_cg3["train_ids"][0], bad_cg3["val_ids"][0] = v0, t0
    bad_cg3["split_fingerprint"] = compute_split_fingerprint(bad_cg3)
    with pytest.raises(ValueError, match="not belonging to parent"):
        verify_split_integrity(corpus, bad_cg3, split_file=cg_file, require_parent=True)

    # 6. Missing parent standard.json rejected when require_parent=True
    orphan_dir = tmp_path / "orphan_splits"
    orphan_dir.mkdir(parents=True, exist_ok=True)
    orphan_cg = orphan_dir / "comp_gen.json"
    orphan_cg.write_text(cg_file.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Parent split"):
        verify_split_integrity(corpus, cg_doc, split_file=orphan_cg, require_parent=True)


def test_audit_provenance_budget_recovery_and_optimize_mode_safety(tmp_path: Path) -> None:
    # 1. Reversed manifest order changes pairs_fingerprint (catches manifest permutation drift)
    recs = [
        {"pair_id": "p1", "source_id_a": "wm_0", "source_id_b": "wm_1", "class_a": "C", "class_b": "S", "label": [1, 0, 0, 0, 0, 0, 1, 0]},
        {"pair_id": "p2", "source_id_a": "wm_2", "source_id_b": "wm_3", "class_a": "D", "class_b": "S", "label": [0, 1, 0, 0, 0, 0, 1, 0]},
    ]
    assert compute_pairs_fingerprint(recs) != compute_pairs_fingerprint(list(reversed(recs)))

    # 2. _recover_verified_budget recovers from config+train_log and refuses unverifiable blanks (no hardcoded defaults)
    run_ok = tmp_path / "run_fallback"
    run_ok.mkdir(parents=True, exist_ok=True)
    (run_ok / "config.json").write_text(json.dumps({"seed": 42, "batch_size": 128}), encoding="utf-8")
    (run_ok / "train_log.csv").write_text(
        "step,train_loss,val_loss,val_macro_ap,is_best\n71,0.5,0.4,0.9,1\n142,0.3,0.3,0.95,1\n213,0.2,0.35,0.92,0\n",
        encoding="utf-8",
    )
    rec = _recover_verified_budget(run_ok, meta={})
    assert rec == {
        "seed": 42,
        "batch_size": 128,
        "actual_steps": 213,
        "best_step": 142,
        "budget_source": "config_and_train_log",
    }

    run_bad = tmp_path / "run_missing_budget"
    run_bad.mkdir(parents=True, exist_ok=True)
    with pytest.raises(ValueError, match="Cannot verify training budget"):
        _recover_verified_budget(run_bad, meta={})

    # 3. Holm step-down adjustment matches expected ordering & clipping
    adj = _holm_adjust([0.03864334878220895, 7.2612876018111725e-31, 0.5])
    assert adj[1] == pytest.approx(3 * 7.2612876018111725e-31)
    assert adj[0] == pytest.approx(2 * 0.03864334878220895)
    assert adj[2] == pytest.approx(0.5)

    # 4. _collect_archive_mismatches captures exact borderline 1-label discrepancy
    yt = np.array([[0, 0, 1, 0, 0, 0, 1, 0]], dtype=np.int32)
    thr = np.array([0.5, 0.5, 0.5, 0.5, 0.075, 0.5, 0.5, 0.5], dtype=np.float32)
    arch_scores = np.array([[0.01, 0.01, 0.95, 0.01, 0.075021, 0.01, 0.95, 0.01]], dtype=np.float64)
    cpu_scores = np.array([[0.01, 0.01, 0.95, 0.01, 0.074956, 0.01, 0.95, 0.01]], dtype=np.float64)
    arch_logits = np.log(arch_scores / (1.0 - arch_scores))
    cpu_logits = np.log(cpu_scores / (1.0 - cpu_scores))
    pred_same_raw = np.array([[0, 0, 1, 0, 0, 0, 1, 0]], dtype=np.int32)
    arch_con = np.array([[0, 0, 1, 0, 1, 0, 1, 0]], dtype=np.int32)
    cpu_con = np.array([[0, 0, 1, 0, 0, 0, 1, 0]], dtype=np.int32)
    mm = _collect_archive_mismatches(
        "B5", "comp_gen_val_d1_4", "predictions_val.csv", ["wm_35988"], yt, thr,
        cpu_logits, arch_logits, arch_scores, pred_same_raw, pred_same_raw, cpu_con, arch_con,
    )
    assert len(mm) == 1
    assert mm[0]["sample_id"] == "wm_35988" and mm[0]["label"] == "L"
    assert mm[0]["archived_pred"] == 1 and mm[0]["cpu_pred"] == 0

    # 5. Python -O optimization mode MUST NOT disable audit _require guards
    code = (
        "from scripts.statistical_rigor_audit import _require as r1\n"
        "from scripts.boundary_sensitivity_audit import _require as r2\n"
        "for fn in (r1, r2):\n"
        "    try:\n"
        "        fn(False, 'blocked_under_O')\n"
        "    except ValueError:\n"
        "        continue\n"
        "    raise SystemExit(2)\n"
        "print('OPT_GUARDS_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OPT_GUARDS_OK" in proc.stdout


def test_round3_edge_cases_config_raw_import_splits_registry_ui_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Config contract guards (§4.1): strict_manifest empty pairs_path, bad match_mode, eval_interval<=0
    b4_cfg = json.loads((REPO_ROOT / "configs" / "B4.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="strict_manifest"):
        validate_training_config(dict(b4_cfg, pairs_path=None))
    with pytest.raises(ValueError, match="strict_manifest"):
        validate_training_config(dict(b4_cfg, pairs_path=""))
    with pytest.raises(ValueError, match="match_mode"):
        validate_training_config(dict(b4_cfg, match_mode="nonexistent_mode"))
    with pytest.raises(ValueError, match="eval_interval"):
        validate_training_config(dict(b4_cfg, eval_interval=0))
    with pytest.raises(ValueError, match="eval_interval"):
        validate_training_config(dict(b4_cfg, eval_interval=-5))

    # 2. Raw NPZ pre-cast strict validation (§4.4): reject float 1.8, NaN, out-of-range, mismatched row count BEFORE write
    w_ok = _make_circular_wafer([(25, 25)]).astype(np.float32)
    y_ok = np.array([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    bad_cases: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("float_frac", np.where(w_ok == 1, 1.8, w_ok)[None, ...], y_ok),
        ("nan_pixel", np.where(w_ok == 2, np.nan, w_ok)[None, ...], y_ok),
        ("out_of_range", np.where(w_ok == 2, 5.0, w_ok)[None, ...], y_ok),
        ("row_mismatch", np.stack([w_ok, w_ok], axis=0), np.repeat(y_ok, 3, axis=0)),
    ]
    for tag, bw, by in bad_cases:
        bad_src = tmp_path / f"bad_{tag}.npz"
        bad_dst = tmp_path / f"out_{tag}.npz"
        np.savez(bad_src, arr_0=bw, arr_1=by)
        with pytest.raises(ValueError):
            import_and_save_canonical(bad_src, bad_dst)
        assert not bad_dst.exists(), f"Invalid raw input '{tag}' must fail before writing {bad_dst}"

    # 3. make_splits ratio bounds + stale proxy_ls invalidation on overwrite (§4.5)
    proj = _build_mini_project(tmp_path)
    corpus = proj["corpus"]
    for bad_ratio in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="b_two_mix_ratio"):
            make_splits(corpus, seed=42, b_two_mix_ratio=bad_ratio, save_dir=None)

    sp_inv = tmp_path / "splits_inv"
    _, cg_init = make_splits(corpus, seed=42, b_two_mix_ratio=0.25, save_dir=sp_inv)
    stale_proxy = {
        "split_name": "proxy_ls",
        "dataset_fingerprint": corpus.dataset_fingerprint,
        "parent_split_fingerprint": cg_init["split_fingerprint"],
        "seed": 42,
        "held_out_class": "L+S",
        "train_ids": cg_init["train_ids"][:2],
        "val_ids": cg_init["val_ids"][:2],
        "eval_ls_ids": [cg_init["train_ids"][2]],
        "eval_single_l_ids": [],
        "eval_single_s_ids": [],
    }
    stale_proxy["split_fingerprint"] = compute_split_fingerprint(stale_proxy)
    stale_proxy_file = sp_inv / "proxy_ls.json"
    stale_proxy_file.write_text(json.dumps(stale_proxy, indent=2), encoding="utf-8")

    # Explicit overwrite with different seed rebuilds standard+comp_gen and marks old proxy_ls as invalidated
    make_splits(corpus, seed=43, b_two_mix_ratio=0.25, save_dir=sp_inv, overwrite=True)
    updated_proxy = json.loads(stale_proxy_file.read_text(encoding="utf-8"))
    assert updated_proxy.get("status") == "invalidated_by_parent_rebuild"
    with pytest.raises(ValueError, match="invalidated"):
        verify_split_integrity(corpus, updated_proxy, split_file=stale_proxy_file)

    # 4. Corrupted existing registry JSON raises ValueError instead of silent skip (§4.6)
    bad_drive = tmp_path / "corrupt_drive"
    (bad_drive / "results").mkdir(parents=True, exist_ok=True)
    (bad_drive / "results" / "frozen_registry.json").write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted or unreadable registry"):
        find_registered_run(bad_drive / "results" / "A1" / "seed42" / "r1", drive_root=bad_drive)

    # 5. Analytics UI partial-sync guard (§4.3): missing per_class.csv renders cleanly without KeyError
    from streamlit.testing.v1 import AppTest

    ui_drive = tmp_path / "ui_partial_drive"
    r_dir = ui_drive / "results" / "A1" / "seed42" / "r1"
    r_dir.mkdir(parents=True, exist_ok=True)
    (r_dir / "metrics.csv").write_text(
        "experiment,split,variant,group,n,emr,macro_f1\n"
        "A1,test,raw,overall,10,0.9,0.9\n"
        "A1,test,raw,order_2,5,0.8,0.8\n",
        encoding="utf-8",
    )
    reg_file = ui_drive / "results" / "frozen_registry.json"
    reg_file.write_text(
        json.dumps({"status": "frozen", "models": {"A1": {"runs": {"42": "A1/seed42/r1"}}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(ui_drive))

    def _run_analytics_app() -> None:
        from ui.analytics import render_analytics_page
        render_analytics_page()

    at = AppTest.from_function(_run_analytics_app)
    at.run(timeout=30)
    assert not at.exception, f"Analytics page raised exception when per_class.csv missing: {at.exception}"
    assert any("per_class.csv" in str(w.value) for w in at.warning)

    # 6. CSV / text atomic writer produces zero \r\r\n double-CR bytes (§4.7)
    csv_out = tmp_path / "newline_test.csv"
    atomic_write_text(csv_out, "a,b\r\n1,2\r\n3,4\r\n")
    raw_bytes = csv_out.read_bytes()
    assert b"\r\r\n" not in raw_bytes and b"\r" not in raw_bytes
    for audit_sub in ("statistical_audit", "boundary_audit"):
        audit_dir = REPO_ROOT / "results" / "error_analysis" / audit_sub
        for f in sorted(audit_dir.glob("*.csv")):
            assert b"\r\r\n" not in f.read_bytes(), f"Double-CR detected in {f}"


def test_zero_doc_file_uri_dead_links() -> None:
    for md_file in [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").glob("*.md"))]:
        text = md_file.read_text(encoding="utf-8")
        assert "file:///" not in text, f"Found broken local file:/// link in {md_file}"
