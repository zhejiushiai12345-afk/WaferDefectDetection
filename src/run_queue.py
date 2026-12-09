"""Module A — Sequential batch queue runner for Colab GPU execution (`run_queue.json`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.paths import REPO_ROOT, atomic_write_text
from src.train import get_git_commit, train


def run_queue(queue_file: Path, only_ids: set[str] | None = None) -> list[dict]:
    queue_doc = json.loads(queue_file.read_text(encoding="utf-8"))
    items = queue_doc.get("queue", [])
    cur_commit = get_git_commit()
    completed: list[dict] = []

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
        if "seed" in entry:
            cfg["seed"] = int(entry["seed"])

        print(f"=== [Queue] Starting {exp_id} (seed={cfg['seed']}) ===")
        res = train(cfg)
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
    parser.add_argument("--only", type=str, nargs="*", default=None, help="Optional subset of experiment IDs")
    args = parser.parse_args()

    q_path = REPO_ROOT / args.queue if not Path(args.queue).is_absolute() else Path(args.queue)
    only_set = set(args.only) if args.only else None
    done = run_queue(q_path, only_ids=only_set)
    print(f"Queue finished: {len(done)} experiment(s) executed.")


if __name__ == "__main__":
    main()
