"""Export current Git repository as a single bundle file into Google Drive.

Useful before a GitHub remote is configured: Colab can `git clone` directly
from `/content/drive/MyDrive/WaferDefectDetection_Drive/repo.bundle`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.paths import REPO_ROOT, atomic_copy, get_drive_root


def main() -> None:
    drive_root = get_drive_root(create=True)
    tmp_bundle = REPO_ROOT / ".tmp_repo.bundle"
    target_bundle = drive_root / "repo.bundle"
    try:
        subprocess.run(
            ["git", "-C", str(REPO_ROOT), "bundle", "create", str(tmp_bundle), "--all"],
            check=True,
        )
        atomic_copy(tmp_bundle, target_bundle)
        print(f"Exported git bundle to: {target_bundle}")
    finally:
        tmp_bundle.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
