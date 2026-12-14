"""Module A — Sequential batch queue runner for Colab GPU execution (`run_queue.json`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.paths import REPO_ROOT, atomic_write_text
from src.train import get_git_commit, train, validate_training_config


def run_queue(queue_file: Path, only_ids: set[str] | None = None) -> list[dict]:
    queue_doc = json.loads(queue_file.read_text(encoding="utf-8"))
    items = queue_doc.get("queue", [])
    cur_commit = get_git_commit()
    completed: list[dict] = []
    jobs = []
    if not isinstance(items, list) or not items:
        raise ValueError("Training queue is empty or invalid")
    available = {entry["experiment_id"] for entry in items}
    if only_ids is not None and (not only_ids or not only_ids.issubset(available)):
        raise ValueError(f"Invalid --only selection. Available experiments: {sorted(available)}")
    seen: set[tuple[str, int]] = set()

    # Validate every selected job before starting the first training step.
    for entry in items:
        exp_id = entry["experiment_id"]
        if only_ids and exp_id not in only_ids:
            continue
        if entry.get("status") == "completed":
            print(f"[Queue] Skipping already completed {exp_id} (seed={entry.get('seed')})")
            continue

        expected_commit = entry.get("commit", "HEAD")
        if expected_commit not in ("HEAD", "", cur_commit):
            raise RuntimeError(
                f"Git commit mismatch for queued job {exp_id}: expected {expected_commit}, got {cur_commit}"
            )

        cfg_path = REPO_ROOT / entry["config"]
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("experiment_id") != exp_id:
            raise ValueError(f"Queue experiment_id mismatch: {exp_id} vs {cfg_path}")
        cfg["seed"] = entry.get("seed", cfg.get("seed", 42))
        validate_training_config(cfg)
        key = (exp_id, cfg["seed"])
        if key in seen:
            raise ValueError(f"Duplicate queued experiment and seed: {key}")
        seen.add(key)
        jobs.append((entry, cfg))

    for entry, cfg in jobs:
        exp_id = entry["experiment_id"]
        print(f"=== [Queue] Starting {exp_id} (seed={cfg['seed']}) ===")
        res = train(cfg)
        meta = res["metadata"]
        if (meta.get("status") != "completed" or meta.get("experiment_id") != exp_id
                or meta.get("seed") != cfg["seed"] or meta.get("actual_steps") != cfg["max_steps"]):
            raise RuntimeError(f"Training output conflicts with queued experiment {exp_id}")
        entry["status"] = "completed"
        entry["actual_commit"] = cur_commit
        entry["checkpoint"] = str(res["checkpoint"])
        entry["best_val_macro_ap"] = res["metadata"]["best_val_macro_ap"]
        atomic_write_text(queue_file, json.dumps(queue_doc, indent=2, ensure_ascii=False))
        completed.append(res["metadata"])

    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute approved training queue sequentially")
    parser.add_argument("--queue", type=str, default="run_queue.json")
    parser.add_argument("--only", type=str, nargs="+", default=None, help="Optional subset of experiment IDs")
    args = parser.parse_args()

    q_path = REPO_ROOT / args.queue if not Path(args.queue).is_absolute() else Path(args.queue)
    only_set = set(args.only) if args.only else None
    done = run_queue(q_path, only_ids=only_set)
    print(f"Queue finished: {len(done)} experiment(s) executed.")


if __name__ == "__main__":
    main()
