"""Cross-environment path resolution and atomic Google Drive synchronization.

Supports three execution environments seamlessly:
1. Local Windows Desktop (with Google Drive mounted at G:\\我的云端硬盘\\WaferDefectDetection_Drive)
2. Google Colab Runtime (Drive at /content/drive/MyDrive/WaferDefectDetection_Drive + fast SSD cache at /content/wafer_cache)
3. Explicit override via environment variables:
   - WAFER_DRIVE_DIR: path to persistent storage root (data, synthetic, results)
   - WAFER_CACHE_DIR: optional fast SSD cache directory on Colab
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CANDIDATE_DRIVES = (
    Path("/content/drive/MyDrive/WaferDefectDetection_Drive"),
    Path("G:/我的云端硬盘/WaferDefectDetection_Drive"),
    Path("G:/My Drive/WaferDefectDetection_Drive"),
)


def is_colab() -> bool:
    return Path("/content").exists() and ("COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ or Path("/content/drive").exists())


def get_drive_root(create: bool = False) -> Path:
    """Return persistent storage root (Google Drive if mounted, else repo root)."""
    env_dir = os.environ.get("WAFER_DRIVE_DIR")
    if env_dir:
        p = Path(env_dir)
        if create:
            p.mkdir(parents=True, exist_ok=True)
        return p

    for candidate in DEFAULT_CANDIDATE_DRIVES:
        if candidate.exists() or candidate.parent.exists():
            if create:
                candidate.mkdir(parents=True, exist_ok=True)
            if candidate.exists():
                return candidate

    return REPO_ROOT


def get_cache_root() -> Path | None:
    """Return Colab local SSD cache directory if configured or running on Colab."""
    env_cache = os.environ.get("WAFER_CACHE_DIR")
    if env_cache:
        p = Path(env_cache)
        p.mkdir(parents=True, exist_ok=True)
        return p
    if is_colab():
        p = Path("/content/wafer_cache")
        p.mkdir(parents=True, exist_ok=True)
        return p
    return None


def resolve_data_path(rel_path: str | Path) -> Path:
    """Resolve a data/synthetic/results path, preferring SSD cache > Drive > repo."""
    rel = Path(rel_path)
    if rel.is_absolute():
        return rel

    cache_root = get_cache_root()
    if cache_root is not None:
        cached = cache_root / rel
        if cached.exists():
            return cached

    drive_root = get_drive_root(create=False)
    drive_candidate = drive_root / rel
    if drive_candidate.exists():
        return drive_candidate

    repo_candidate = REPO_ROOT / rel
    if repo_candidate.exists():
        return repo_candidate

    # Default target location for new large artifacts goes to Drive if available
    return drive_root / rel


def stage_to_colab_cache(rel_paths: list[str | Path]) -> dict[str, Path]:
    """Copy large dataset/synthetic files from Google Drive to /content SSD cache."""
    cache_root = get_cache_root()
    drive_root = get_drive_root(create=False)
    staged: dict[str, Path] = {}

    for rel in rel_paths:
        rel_p = Path(rel)
        src = drive_root / rel_p if (drive_root / rel_p).exists() else (REPO_ROOT / rel_p)
        if not src.exists():
            continue
        if cache_root is None or src.resolve().is_relative_to(cache_root.resolve()):
            staged[str(rel_p)] = src
            continue
        dst = cache_root / rel_p
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        staged[str(rel_p)] = dst
    return staged


def atomic_copy(src: Path, dst: Path) -> None:
    """Atomically copy `src` to `dst` via a temporary sibling file (prevents partial Drive writes)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=f".tmp_{dst.name}_")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        if tmp_path.stat().st_size != src.stat().st_size:
            raise IOError(f"Size mismatch during atomic copy to {dst}")
        os.replace(tmp_path, dst)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
