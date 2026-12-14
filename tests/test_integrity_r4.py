"""Regression cases from the fourth integrity pass. No production writes or GPU required."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.archive as archive
import src.augment as augment
import src.dataset as dataset
import src.paths as paths
from scripts.eval_local_transplant import DEFAULT_CANDIDATES
from scripts.statistical_rigor_audit import _recover_verified_budget
from src import DECODE_MODES
from src.evaluate import evaluate_checkpoint, evaluate_from_logits
from src.train import recover_best_snapshot, train, validate_training_config
from tests.test_review_fixes import _build_mini_project
from ui.registry import get_registered_tables_signature, load_registered_tables


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def snapshot(folder):
    return {p.relative_to(folder): (paths.file_sha256(p), p.stat().st_mtime_ns)
            for p in folder.rglob("*") if p.is_file()}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))
    monkeypatch.setenv("WAFER_CACHE_DIR", str(tmp_path / "cache"))


def test_registered_roots_and_descendants_share_the_same_protection(tmp_path):
    registry = tmp_path / "export" / "frozen_registry.json"
    rel = "B1/seed42/example"
    write_json(registry, {"status": "frozen", "models": {"B1": {"runs": {"42": rel}}}})
    for root in paths.result_roots(registry=registry):
        for suffix in ("", "snapshots/step_000071", "exports"):
            match = paths.find_registered_run(root / rel / suffix, extra_registry_path=registry)
            assert match["root"] == (root / rel).resolve()
            assert match["experiment_id"] == "B1"
    assert not (tmp_path / "cache").exists()
    assert not paths.find_registered_run(tmp_path / "results" / (rel + "_different"), extra_registry_path=registry)
    assert len(paths.archive_index()) == 20
    for key in paths.archive_index():
        assert paths.find_registered_run(tmp_path / "results" / key)["status"] == "frozen"


@pytest.mark.parametrize("entry", [None, [], {}, {"runs": []}, {"runs": {"42": "../escape"}},
                                  {"runs": {"42": "A1/seed43/run"}}])
def test_invalid_registry_entries_fail_closed(tmp_path, entry):
    write_json(tmp_path / "results/frozen_registry.json", {"status": "frozen", "models": {"A1": entry}})
    with pytest.raises(ValueError, match="Corrupted registry"):
        paths.find_registered_run(tmp_path / "results/A1/seed42/run")


def test_registered_export_first_test_and_recovery(tmp_path):
    proj = _build_mini_project(tmp_path)
    result = train(proj["base_cfg"], run_id_override="mini", device_override="cpu")
    run = Path(result["run_dir"])
    best = run / "best.pth"
    reg = tmp_path / "results/frozen_registry.json"
    other = tmp_path / "results/A1/seed42/other"
    registry = {"status": "locked_for_test", "models": {
        "B1": {"runs": {"42": "B1/seed42/mini"}}, "A1": {"runs": {"42": "A1/seed42/other"}},
    }}
    write_json(reg, registry)
    kwargs = dict(corpus=proj["corpus"], device="cpu", registry_path=reg)
    before = snapshot(run)
    for output in (run, other, other / "nested", run / "snapshots/step_000001"):
        with pytest.raises(FileExistsError):
            evaluate_checkpoint(best, output_dir=output, **kwargs)
    assert snapshot(run) == before and not other.exists()
    readonly = tmp_path / "read-only"
    evaluate_checkpoint(best, save_outputs=False, output_dir=readonly, **kwargs)
    assert not readonly.exists()
    independent = tmp_path / "independent"
    evaluate_checkpoint(best, output_dir=independent, **kwargs)
    assert len(list(independent.glob("*.csv"))) == 5
    with pytest.raises(FileExistsError):
        evaluate_checkpoint(best, output_dir=independent, **kwargs)
    assert snapshot(run) == before
    with pytest.raises(FileExistsError):
        evaluate_from_logits(
            np.zeros((2, 8)), np.array([[0] * 8, [1] * 8]), ["a", "b"], [0.5] * 8,
            "B1", split_name="test", run_dir=run, registry_path=reg,
        )
    assert snapshot(run) == before
    evaluate_checkpoint(best, split_name="test", **kwargs)
    metrics = pd.read_csv(run / "metrics.csv")
    assert set(metrics.split) == {"val", "test"} and set(metrics.experiment) == {"B1"}
    after = snapshot(run)
    evaluate_checkpoint(best, split_name="test", **kwargs)
    with pytest.raises(FileExistsError):
        evaluate_checkpoint(best, split_name="test", save_outputs=True, **kwargs)
    with pytest.raises(ValueError, match="overwrite_registered"):
        evaluate_checkpoint(best, split_name="test", overwrite_registered=True, **kwargs)
    assert snapshot(run) == after

    # No bypass through the lower-level writer.
    x = np.zeros((2, 8))
    truth = np.array([[0] * 8, [1] * 8])
    with pytest.raises(FileExistsError):
        evaluate_from_logits(x, truth, ["a", "b"], [0.5] * 8, "B1", run_dir=run)
    reg.unlink()
    meta = json.loads((run / "metadata.json").read_bytes())
    provenance = meta["runtime_provenance"]
    assert all(len(provenance[key]) == 64 for key in ("source_sha256", "config_sha256"))
    assert provenance["versions"]["torch"] and provenance["versions"]["python"]
    import torch

    payload = torch.load(best, map_location="cpu", weights_only=True)
    assert provenance["config_sha256"] == archive.document_sha256(payload["config"])
    payload["config"]["lr"] *= 2.0
    forged = tmp_path / "forged.pth"
    torch.save(payload, forged)
    with pytest.raises(ValueError, match="configuration SHA-256"):
        archive.load_checked_checkpoint(forged)
    write_json(run / "metadata.json", dict(meta, status="running"))
    before = snapshot(run)
    with pytest.raises(FileExistsError, match="test results"):
        recover_best_snapshot(run)
    assert snapshot(run) == before
    for filename in ("metrics_test.csv", "per_class_test.csv", "predictions.csv"):
        (run / filename).unlink()
    before = snapshot(run)
    with pytest.raises(FileExistsError, match="ambiguous"):
        recover_best_snapshot(run)
    assert snapshot(run) == before
    (run / "metadata.json").write_text("{broken", encoding="utf-8")
    before = snapshot(run)
    with pytest.raises((ValueError, FileExistsError)):
        recover_best_snapshot(run)
    recover_best_snapshot(run, target_dir=tmp_path / "recovered")
    assert snapshot(run) == before
    index = json.loads((run / "latest_best.json").read_text(encoding="utf-8"))
    assert index["snapshot_version"] == 2 and len(index["file_sha256"]) == 8
    assert {f.name: paths.file_sha256(f) for f in (tmp_path / "recovered").iterdir()} == index["file_sha256"]
    broken = run / index["snapshot_rel"] / "predictions_val.csv"
    saved = broken.read_bytes()
    broken.write_bytes(saved[:-3])
    with pytest.raises(ValueError, match="Snapshot SHA-256"):
        recover_best_snapshot(run, target_dir=tmp_path / "incomplete")
    assert not (tmp_path / "incomplete").exists()
    broken.write_bytes(saved)
    index["files"].append("../outside.csv")
    write_json(run / "latest_best.json", index)
    with pytest.raises(ValueError, match="snapshot path or file set"):
        recover_best_snapshot(run, target_dir=tmp_path / "invalid")


def test_cache_equal_size_and_newer_mtime_still_verifies_bytes(tmp_path):
    src = tmp_path / "data/x.npz"
    dst = tmp_path / "cache/data/x.npz"
    for f, b in ((src, b"good"), (dst, b"oops")):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b)
    newer = src.stat().st_mtime_ns + 10**9
    os.utime(dst, ns=(newer, newer))
    paths.stage_to_colab_cache(["data/x.npz"])
    assert dst.read_bytes() == src.read_bytes()
    src.unlink()
    with pytest.raises(FileNotFoundError):
        paths.stage_to_colab_cache(["data/x.npz"])


def test_reports_never_overwrite_different_or_partial_archive(tmp_path):
    assert "B6_full_or_all13" in DEFAULT_CANDIDATES
    directory = tmp_path / "reports"
    files = {directory / "a.csv": "a\n1\n", directory / "b.csv": "b\n2\n"}
    paths.write_audit_tables(files, canonical=directory, default_run=True)
    before = snapshot(directory)
    paths.write_audit_tables(files, canonical=directory, default_run=True)
    with pytest.raises(FileExistsError):
        paths.write_audit_tables(files, canonical=directory, default_run=False)
    with pytest.raises(FileExistsError):
        paths.write_audit_tables({directory / "a.csv": "bad"}, canonical=directory, default_run=True)
    with pytest.raises(FileExistsError):
        paths.report_directories("proxy", directory)
    assert snapshot(directory) == before
    assert paths.report_directories("recheck", tmp_path / "scratch")[1] is None
    assert not (tmp_path / "results").exists()


def test_swapped_results_and_modified_truth_are_rejected(tmp_path, monkeypatch):
    project = _build_mini_project(tmp_path)
    corpus = project["corpus"]
    ids = list(corpus.sample_ids[:2])
    rel = "B3/seed42/pinned"
    rows = []
    for i, sid in enumerate(ids):
        label = json.dumps(corpus.y[i].astype(int).tolist())
        rows.append({"split": "test", "sample_id": sid, "y_true": label,
                     "logits": json.dumps([0.0] * 8), "scores": json.dumps([0.5] * 8),
                     **{f"pred_{m}": label for m in DECODE_MODES}})
    frame = pd.DataFrame(rows)
    pred = tmp_path / "predictions.csv"
    frame.to_csv(pred, index=False)
    digest = paths.file_sha256(pred)
    monkeypatch.setattr(archive, "archive_index", lambda: {rel: {"files": {pred.name: digest}}})
    _, truth, decoded = archive.read_predictions(tmp_path, rel, "test", corpus, ids)
    assert np.array_equal(decoded["raw"], truth)
    for key, value, reason in [
        ("split", "val", "Invalid test"),
        ("y_true", json.dumps((1 - truth[0]).tolist()), "y_true mismatch"),
        ("y_true", "[0.5,0,0,0,0,0,0,0]", "eight-label"),
        ("sample_id", ids[1], "order mismatch"),
        ("pred_raw", json.dumps((1 - truth[0]).tolist()), "SHA-256"),
    ]:
        changed = frame.copy()
        changed.loc[0, key] = value
        changed.to_csv(pred, index=False)
        with pytest.raises(ValueError, match=reason):
            archive.read_predictions(tmp_path, rel, "test", corpus, ids)
    metrics = pd.DataFrame([{"experiment": "B2", "split": "test", "variant": m,
                             "group": "order_3_4", "emr": 0.51} for m in DECODE_MODES])
    metrics.to_csv(tmp_path / "metrics_test.csv", index=False)
    with pytest.raises(ValueError, match="experiment"):
        archive.read_test_metrics(tmp_path, rel)


def test_fixed_budget_requires_consistent_log_config_and_snapshot(tmp_path):
    config = {"seed": 42, "batch_size": 8, "max_steps": 12, "eval_interval": 4}
    meta = dict(config, actual_steps=12, best_step=8)
    write_json(tmp_path / "config.json", config)
    log = tmp_path / "train_log.csv"
    valid = "step,is_best,val_macro_ap\n4,1,0.7\n8,1,0.9\n12,0,0.8\n"
    log.write_text(valid, encoding="utf-8")
    write_json(tmp_path / "latest_best.json", {"best_step": 8, "snapshot_rel": "snapshots/step_000008"})
    assert _recover_verified_budget(tmp_path, meta)["budget_source"] == "metadata"
    assert _recover_verified_budget(tmp_path, {})["actual_steps"] == 12
    for key, value in [("seed", 43), ("batch_size", 7), ("actual_steps", 11), ("best_step", 4)]:
        with pytest.raises(ValueError, match=key):
            _recover_verified_budget(tmp_path, dict(meta, **{key: value}))
    for bad in [valid.rsplit("12", 1)[0], valid.replace("8,1", "4,1"), valid.replace("8,1", "8,0"),
                valid.replace("8,1,0.9", "8,1,NaN")]:
        log.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            _recover_verified_budget(tmp_path, config)


def test_dashboard_isolates_missing_and_mixed_tables_even_when_mtime_is_preserved(tmp_path):
    models = {"A3": {"runs": {"42": "A3/seed42/run"}}, "A4": {"runs": {"42": "A4/seed42/run"}}}
    reg = {"status": "frozen", "models": models}
    for exp, info in models.items():
        root = tmp_path / "results" / info["runs"]["42"]
        root.mkdir(parents=True)
        (root / "metrics.csv").write_text(
            f"experiment,split,variant,group,n,emr,macro_f1\n{exp},val,raw,overall,10,0.8,0.7\n",
            encoding="utf-8",
        )
        (root / "per_class.csv").write_text(
            f"experiment,split,variant,class,support,precision,recall,f1\n{exp},val,raw,C,2,1,1,1\n",
            encoding="utf-8",
        )

    def read():
        return load_registered_tables(json.dumps(reg), get_registered_tables_signature(reg))

    metrics, classes = read()
    assert len(metrics) == len(classes) == 2
    bad = tmp_path / "results/A4/seed42/run/per_class.csv"
    original = bad.read_bytes()
    for content in (b"", original.replace(b"support", b"missing"), original.replace(b",2,", b",nan,")):
        bad.write_bytes(content)
        metrics, classes = read()
        assert len(metrics) == 2 and classes["experiment"].tolist() == ["A3"]
        assert any("A4" in w for w in metrics.attrs["issues"])
    bad.write_bytes(original)
    metric = bad.with_name("metrics.csv")
    stamp = metric.stat().st_mtime_ns
    sig = get_registered_tables_signature(reg)
    metric.write_bytes(metric.read_bytes().replace(b"A4", b"A3"))
    os.utime(metric, ns=(stamp, stamp))
    assert get_registered_tables_signature(reg) != sig
    metrics, classes = read()
    assert metrics["experiment"].tolist() == ["A3"] and len(classes) == 2


def test_queue_preflights_all_selected_jobs_before_training(tmp_path, monkeypatch):
    from src import run_queue
    launched = []
    monkeypatch.setattr(run_queue, "train", lambda config: launched.append(config))
    queue = tmp_path / "queue.json"
    first = {"experiment_id": "A1", "config": "configs/A1.json", "seed": 42}
    for second in (first, dict(first, experiment_id="A2"), dict(first, seed=42.5)):
        write_json(queue, {"queue": [first, second]})
        before = queue.read_bytes()
        with pytest.raises(ValueError):
            run_queue.run_queue(queue)
        assert not launched and queue.read_bytes() == before
    with pytest.raises(ValueError, match="selection"):
        run_queue.run_queue(queue, only_ids={"absent"})


def test_arrays_are_validated_before_narrowing(tmp_path):
    proj = _build_mini_project(tmp_path)
    bad = tmp_path / "bad.npz"
    with np.load(proj["raw_npz"], allow_pickle=False) as source:
        original = {k: source[k] for k in source.files}
    for key, value in (("wafers", 1.8), ("wafers", 257), ("wafers", np.nan),
                       ("y", 1.000000001), ("y", np.inf)):
        values = original[key].astype(np.int32 if value == 257 else np.float64)
        values.flat[0] = value
        np.savez(bad, **{**original, key: values})
        with pytest.raises(ValueError, match="Canonical dataset"):
            dataset.load_data(bad)
    np.savez(bad, **{k: v for k, v in original.items() if k != "sample_ids"})
    with pytest.raises(ValueError, match="Incomplete canonical"):
        dataset.load_data(bad)
    with np.load(proj["syn_paths"]["b2_npz"], allow_pickle=False) as source:
        pool = {k: source[k] for k in source.files}
    for field, value in (("wafers", 257), ("y", 0.075)):
        changed = pool[field].astype(np.int32 if value == 257 else np.float64)
        changed.flat[0] = value
        np.savez(bad, **{**pool, field: changed})
        with pytest.raises(ValueError, match="illegal|strictly binary"):
            augment.load_verified_union_pool(
                proj["corpus"], proj["cg_split"], bad, proj["syn_paths"]["pairs_jsonl"], "union_direct",
            )


def test_split_roles_derived_fields_and_orphan_proxy(tmp_path):
    proj = _build_mini_project(tmp_path)
    corpus, split = proj["corpus"], proj["cg_split"]
    with pytest.raises(ValueError, match="split_name"):
        dataset.verify_split_integrity(corpus, split, split_file=proj["splits_dir"] / "proxy_ls.json")
    with pytest.raises(ValueError, match="test_subsets"):
        dataset.verify_split_integrity(corpus, {k: v for k, v in split.items() if k != "test_subsets"})
    with pytest.raises(ValueError, match="split_file"):
        dataset.verify_split_integrity(corpus, split, require_parent=True)

    # A self-consistent hash cannot authorize swapping in excluded training IDs.
    alternate = dict(split, train_ids=list(split["train_ids"]), excluded_train_ids=list(split["excluded_train_ids"]))
    alternate["train_ids"].reverse()
    alternate["split_fingerprint"] = dataset.compute_split_fingerprint(alternate)
    with pytest.raises(ValueError, match="deterministic"):
        dataset.verify_split_integrity(corpus, alternate, split_file=proj["splits_dir"] / "comp_gen.json")
    lonely = tmp_path / "orphan"
    write_json(lonely / "proxy_ls.json", {"split_name": "proxy_ls"})
    before = snapshot(lonely)
    with pytest.raises(FileExistsError):
        dataset.make_splits(corpus, seed=43, save_dir=lonely)
    assert snapshot(lonely) == before


@pytest.mark.parametrize("fail_at", ["standard.json", "comp_gen.json", "proxy_ls.json"])
def test_split_writes_rollback_bytes_and_mtime_after_each_replace(tmp_path, monkeypatch, fail_at):
    proj = _build_mini_project(tmp_path)
    directory = proj["splits_dir"]
    write_json(directory / "proxy_ls.json", {"split_name": "proxy_ls", "parent_split_fingerprint": "obsolete"})
    initial = snapshot(directory)
    original = dataset.atomic_write_text

    def fail_after_publish(path, text):
        original(path, text)
        if path.name == fail_at:
            raise OSError("injected write failure")

    monkeypatch.setattr(dataset, "atomic_write_text", fail_after_publish)
    with pytest.raises(OSError, match="injected"):
        dataset.make_splits(proj["corpus"], seed=43, save_dir=directory, overwrite=True)
    assert snapshot(directory) == initial


def test_batch_generation_conflict_and_rollback(tmp_path, monkeypatch):
    import sys

    proj = _build_mini_project(tmp_path)
    dst = tmp_path / "independent"
    dst.mkdir()
    existing = dst / "b5_cutmix_pairs.jsonl"
    existing.write_bytes(b"unchanged")
    args = ["augment", "--mode", "soft_all", "--out-dir", str(dst), "--data", str(proj["raw_npz"]),
            "--split", str(proj["splits_dir"] / "comp_gen.json")]
    monkeypatch.setattr(sys, "argv", args)
    before = snapshot(dst)
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        augment.main()
    assert snapshot(dst) == before

    original = augment.atomic_write_text

    def fail_on_second_group(path, text):
        original(path, text)
        if path.name == "b5_qa_summary.json":
            raise OSError("injected failure in second group")

    monkeypatch.setattr(augment, "atomic_write_text", fail_on_second_group)
    monkeypatch.setattr(sys, "argv", [*args, "--overwrite"])
    with pytest.raises(OSError, match="second group"):
        augment.main()
    assert snapshot(dst) == before


@pytest.mark.parametrize("experiment", ["B4", "B5"])
def test_offline_and_online_modes_are_consistent(experiment):
    config = json.loads((paths.REPO_ROOT / f"configs/{experiment}.json").read_text(encoding="utf-8"))
    validate_training_config(config)
    validate_training_config(dict(config, match_mode="online_unmatched", pairs_path=None))
    with pytest.raises(ValueError, match="online_unmatched"):
        validate_training_config(dict(config, match_mode="online_unmatched"))
    with pytest.raises(ValueError, match="strict_manifest"):
        validate_training_config(dict(config, match_mode=None, pairs_path=None))
    with pytest.raises(ValueError, match="batch_size"):
        validate_training_config(dict(config, batch_size=7.3))


def test_registry_rejects_duplicate_keys_invalid_names_and_demo_seeds(tmp_path):
    f = tmp_path / "registry.json"
    f.write_text(
        '{"status":"frozen","models":{"A3":{"runs":{"42":"A3/seed42/a","42":"A3/seed42/b"}}}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        paths.read_registry(f)
    for name, seed in [("..", 42), ("A3", 43), ("A3.", 42)]:
        runs = {"42": f"{name}/seed42/run"}
        write_json(f, {"status": "frozen", "models": {name: {"demo_seed": seed, "runs": runs}}})
        with pytest.raises(ValueError, match="registry"):
            paths.read_registry(f)


def test_offline_archive_rejects_truncated_index_and_changed_document(tmp_path, monkeypatch):
    assert archive.verify_archive(repo_only=True) == {
        "documents": 37, "runs": 0, "run_files": 0, "snapshot_files": 0,
    }
    cfg = json.loads((paths.REPO_ROOT / "configs/A1.json").read_bytes())
    with pytest.raises(ValueError, match="document"):
        archive.verify_document("configs/A1.json", dict(cfg, seed=9876))
    index = paths.archive_catalog()
    assert sum(len(rec["snapshot_files"]) for rec in index["runs"].values()) == 160
    index["runs"].popitem()
    write_json(tmp_path / "assets/archive_sha256.json", index)
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    with pytest.raises(ValueError, match="index"):
        archive.verify_archive(repo_only=True)


def test_rollback_retains_recovery_copy_when_restore_itself_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    old = tmp_path / "first"
    new = tmp_path / "second"
    old.write_bytes(b"original")

    def fail_restore(*args):
        raise OSError("destination disconnected")

    monkeypatch.setattr(paths, "atomic_copy", fail_restore)
    with pytest.raises(OSError, match="recovery.json retained"):
        with paths.rollback_files([old, new]):
            old.write_bytes(b"changed")
            new.write_bytes(b"new")
            raise KeyboardInterrupt
    recovery, = tmp_path.glob("wafer-rollback-*/recovery.json")
    mapping = json.loads(recovery.read_bytes())
    assert (recovery.parent / mapping[str(old)]).read_bytes() == b"original"
    assert mapping[str(new)] is None and not new.exists()


def test_canonical_roundtrip_retains_audit_and_rejects_silent_fallback(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    folder.mkdir()
    source = folder / "Wafer_Map_Datasets.npz"
    w = np.ones((2, 52, 52), dtype=np.uint8)
    w[0, 0, 0] = 3
    np.savez(source, arr_0=w, arr_1=np.zeros((2, 8)))
    canonical = folder / "canonical.npz"
    a = dataset.import_and_save_canonical(source, canonical)
    other = folder / "copy.npz"
    b = dataset.import_and_save_canonical(canonical, other)
    assert a.audit == b.audit and b.audit["raw_import_clamped_val3_pixels"] == 1
    assert dataset.load_data().dataset_fingerprint == a.dataset_fingerprint
    with pytest.raises(FileNotFoundError):
        dataset.load_data(folder / "missing.npz")
    with np.load(canonical) as z:
        contents = {key: z[key] for key in z.files}
    bad = folder / "swapped.npz"
    np.savez(bad, **dict(contents, sample_ids=contents["sample_ids"][::-1]))
    initial = snapshot(folder)
    with pytest.raises(ValueError, match="sample_id"):
        dataset.import_and_save_canonical(bad, other, overwrite=True)
    assert snapshot(folder) == initial

    def interrupted(path, **kwargs):
        path.write_bytes(b"incomplete")
        raise KeyboardInterrupt

    monkeypatch.setattr(np, "savez_compressed", interrupted)
    with pytest.raises(KeyboardInterrupt):
        dataset.import_and_save_canonical(source, other, overwrite=True)
    assert snapshot(folder) == initial and not list(folder.glob(".wafer-import-*"))


def test_interrupted_download_does_not_replace_existing_source(tmp_path, monkeypatch):
    import gdown

    folder = tmp_path / "data"
    folder.mkdir()
    source = folder / "Wafer_Map_Datasets.npz"
    source.write_bytes(b"existing")
    initial = snapshot(folder)

    def interrupted(url, output, **kwargs):
        Path(output).write_bytes(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(gdown, "download", interrupted)
    with pytest.raises(KeyboardInterrupt):
        dataset.download_mixedwm38()
    assert snapshot(folder) == initial and not list(folder.glob(".wafer-download-*"))


def test_invalid_values_never_reach_metric_threshold_or_decode_outputs(tmp_path):
    from src.evaluate import compute_macro_ap, compute_metrics, decode_predictions, fit_val_thresholds

    logs = np.zeros((2, 8))
    truth = np.array([[0.0] * 8, [1.0] * 8])
    invalid = truth.copy()
    invalid[0, 0] = 0.001
    for operation in (compute_metrics, compute_macro_ap, fit_val_thresholds):
        with pytest.raises(ValueError, match="binary"):
            operation(invalid, logs)
    with pytest.raises(ValueError, match="binary"):
        compute_metrics(truth, invalid)
    with pytest.raises(ValueError, match="match y_val"):
        fit_val_thresholds(truth, logs[:1])
    for value in (np.nan, np.inf, -np.inf):
        bad = logs.copy()
        bad[1, 1] = value
        for operation in (compute_macro_ap, fit_val_thresholds):
            with pytest.raises(ValueError, match="finite"):
                operation(truth, bad)
        with pytest.raises(ValueError, match="finite"):
            decode_predictions(bad)
    for value in (0, 1, np.nan):
        with pytest.raises(ValueError, match="thresholds"):
            evaluate_from_logits(
                logs, truth, ["a", "b"], [0.5] * 7 + [value], "B1", run_dir=tmp_path / "evaluation",
            )
    assert not (tmp_path / "evaluation").exists()


def test_ui_reads_new_registry_weights_and_thresholds_with_same_mtime(tmp_path, monkeypatch):
    from ui import registry as ui

    def same_time(p, raw):
        old = p.stat().st_mtime_ns
        p.write_bytes(raw)
        os.utime(p, ns=(old, old))
        assert p.stat().st_mtime_ns == old

    reg = tmp_path / "registry.json"
    write_json(reg, {"status": "frozen", "models": {}})
    stamp = reg.stat().st_mtime_ns
    assert ui.load_frozen_registry(stamp, str(reg))["status"] == "frozen"
    same_time(reg, reg.read_bytes().replace(b"frozen", b"paused"))
    assert ui.load_frozen_registry(stamp, str(reg))["status"] == "paused"

    def current(path, device):
        model = Path(path)
        return {"model": model.read_bytes(), "sidecar": model.with_name("thresholds.json").read_bytes()}

    monkeypatch.setattr(ui, "load_checkpoint_bundle", current)
    ckpt, thr = tmp_path / "best.pth", tmp_path / "thresholds.json"
    ckpt.write_bytes(b"v1")
    thr.write_bytes(b"t1")
    stamp = ckpt.stat().st_mtime_ns
    assert ui.get_cached_model_bundle(str(ckpt), stamp)["model"] == b"v1"
    same_time(ckpt, b"v2")
    assert ui.get_cached_model_bundle(str(ckpt), stamp)["model"] == b"v2"
    same_time(thr, b"t2")
    assert ui.get_cached_model_bundle(str(ckpt), stamp)["sidecar"] == b"t2"

    original = _build_mini_project(tmp_path)["raw_npz"]
    stamp = original.stat().st_mtime_ns
    assert ui.get_cached_corpus(str(original), stamp).sample_ids
    same_time(original, b"bad")
    with pytest.raises(ValueError):
        ui.get_cached_corpus(str(original), stamp)


def test_ui_never_exposes_test_id_from_tampered_validation_or_pairs(tmp_path, monkeypatch):
    from ui import diagnosis, registry, synthesis_lab

    cg = registry.load_reviewed_split("comp_gen")
    sid = cg["test_ids"].pop()
    cg["val_ids"].insert(0, sid)
    cg["split_fingerprint"] = dataset.compute_split_fingerprint(cg)
    write_json(tmp_path / "splits/comp_gen.json", cg)
    monkeypatch.setattr(registry, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(diagnosis, "REPO_ROOT", tmp_path)
    split, cases = diagnosis.select_diagnosis_cases({"status": "draft", "models": {}}, {}, corpus=object())
    assert split == "val" and cases == []
    dest = tmp_path / "pairs.jsonl"
    original = (paths.REPO_ROOT / "synthetic/pairs.jsonl").read_bytes()
    dest.write_bytes(original)
    stamp = dest.stat().st_mtime_ns
    row = synthesis_lab._load_pairs_manifest(stamp, str(dest))[0]
    dest.write_bytes(original.replace(row["source_id_a"].encode(), sid.encode(), 1))
    os.utime(dest, ns=(stamp, stamp))
    with pytest.raises(ValueError, match="SHA-256"):
        synthesis_lab._load_pairs_manifest(stamp, str(dest))
