"""Cross-environment path resolution and atomic Google Drive synchronization.

Supports three execution environments seamlessly:
1. Local Windows Desktop (with Google Drive mounted at G:\\我的云端硬盘\\WaferDefectDetection_Drive)
2. Google Colab Runtime (Drive at /content/drive/MyDrive/WaferDefectDetection_Drive + fast SSD cache at /content/wafer_cache)
3. Explicit override via environment variables:
   - WAFER_DRIVE_DIR: path to persistent storage root (data, synthetic, results)
   - WAFER_CACHE_DIR: optional fast SSD cache directory on Colab
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CANDIDATE_DRIVES = (
    Path("/content/drive/MyDrive/WaferDefectDetection_Drive"),
    Path("G:/我的云端硬盘/WaferDefectDetection_Drive"),
    Path("G:/My Drive/WaferDefectDetection_Drive"),
)


def _safe_exists(path: Path) -> bool:
    """Return True if path exists and is accessible, False if missing or raising OSError."""
    try:
        return path.exists()
    except OSError:
        return False


def _probe_dir_accessible(path: Path) -> bool:
    """Verify a directory exists and can be listed/accessed without OS permission errors."""
    try:
        if not path.exists() or not path.is_dir():
            return False
        next(path.iterdir(), None)
        return True
    except OSError:
        return False


def is_colab() -> bool:
    return _safe_exists(Path("/content")) and (
        "COLAB_GPU" in os.environ
        or "COLAB_RELEASE_TAG" in os.environ
        or _safe_exists(Path("/content/drive"))
    )


def get_drive_root(create: bool = False) -> Path:
    """Return persistent storage root (explicit WAFER_DRIVE_DIR > accessible default Drive > repo root).

    Explicitly configured `WAFER_DRIVE_DIR` failures raise an informative error with path and cause.
    Inaccessible default Drive candidates (e.g., sandboxed G: drive raising PermissionError) fall back cleanly.
    """
    env_dir = os.environ.get("WAFER_DRIVE_DIR")
    if env_dir:
        p = Path(env_dir)
        try:
            if create:
                p.mkdir(parents=True, exist_ok=True)
            if p.exists():
                next(p.iterdir(), None)
        except OSError as exc:
            raise PermissionError(
                f"Explicitly configured WAFER_DRIVE_DIR '{p}' is not accessible: {exc}"
            ) from exc
        return p

    for candidate in DEFAULT_CANDIDATE_DRIVES:
        try:
            cand_exists = candidate.exists()
            parent_exists = False if cand_exists else candidate.parent.exists()
            if cand_exists or parent_exists:
                if create and not cand_exists:
                    candidate.mkdir(parents=True, exist_ok=True)
                    cand_exists = candidate.exists()
                if cand_exists:
                    next(candidate.iterdir(), None)
                    return candidate
        except OSError:
            continue

    return REPO_ROOT


def get_cache_root(*, create: bool = True) -> Path | None:
    """Return Colab local SSD cache directory if configured or running on Colab."""
    env_cache = os.environ.get("WAFER_CACHE_DIR")
    if env_cache:
        p = Path(env_cache)
        try:
            if create:
                p.mkdir(parents=True, exist_ok=True)
            if p.exists():
                next(p.iterdir(), None)
        except OSError as exc:
            raise PermissionError(
                f"Explicitly configured WAFER_CACHE_DIR '{p}' is not accessible: {exc}"
            ) from exc
        return p
    if is_colab():
        p = Path("/content/wafer_cache")
        try:
            if create:
                p.mkdir(parents=True, exist_ok=True)
            return p
        except OSError:
            return None
    return None


def resolve_data_path(rel_path: str | Path) -> Path:
    """Resolve a data/synthetic/results path, preferring SSD cache > Drive > repo."""
    rel = Path(rel_path)
    if rel.is_absolute():
        try:
            rel.exists()
        except OSError as exc:
            raise PermissionError(
                f"Explicitly specified path '{rel}' is not accessible: {exc}"
            ) from exc
        return rel

    explicit_cache = bool(os.environ.get("WAFER_CACHE_DIR"))
    cache_root = get_cache_root(create=False)
    if cache_root is not None:
        cached = cache_root / rel
        try:
            if cached.exists():
                return cached
        except OSError as exc:
            if explicit_cache:
                raise PermissionError(
                    f"Cannot access '{cached}' under explicit WAFER_CACHE_DIR '{cache_root}': {exc}"
                ) from exc

    explicit_drive = bool(os.environ.get("WAFER_DRIVE_DIR"))
    drive_root = get_drive_root(create=False)
    drive_candidate = drive_root / rel
    drive_accessible = True
    try:
        if drive_candidate.exists():
            return drive_candidate
    except OSError as exc:
        if explicit_drive:
            raise PermissionError(
                f"Cannot access '{drive_candidate}' under explicit WAFER_DRIVE_DIR '{drive_root}': {exc}"
            ) from exc
        drive_accessible = False

    repo_candidate = REPO_ROOT / rel
    if repo_candidate.exists():
        return repo_candidate

    # Default target location for new large artifacts goes to accessible Drive if available, else repo
    return drive_candidate if drive_accessible else repo_candidate


def resolve_registry_path(explicit_path: str | Path | None = None) -> Path:
    """Resolve `results/frozen_registry.json` cleanly across explicit path, Drive, and repo."""
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.is_absolute():
            p = REPO_ROOT / p
        try:
            p.exists()
        except OSError as exc:
            raise PermissionError(
                f"Explicitly specified registry path '{p}' is not accessible: {exc}"
            ) from exc
        return p

    env_dir = os.environ.get("WAFER_DRIVE_DIR")
    if env_dir:
        env_reg = get_drive_root(create=False) / "results" / "frozen_registry.json"
        try:
            if env_reg.exists():
                return env_reg
        except OSError as exc:
            raise PermissionError(
                f"Cannot access '{env_reg}' under explicit WAFER_DRIVE_DIR: {exc}"
            ) from exc

    drive_reg = resolve_data_path("results/frozen_registry.json")
    repo_reg = REPO_ROOT / "results" / "frozen_registry.json"
    if _safe_exists(drive_reg) and drive_reg.resolve() != repo_reg.resolve():
        doc = read_registry(drive_reg)
        status = doc["status"].strip().lower()
        if doc["models"] or status in ("locked_for_test", "locked", "frozen"):
            return drive_reg
    return repo_reg


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stage_to_colab_cache(rel_paths: list[str | Path]) -> dict[str, Path]:
    """Copy large dataset/synthetic files from Google Drive to /content SSD cache."""
    cache_root = get_cache_root()
    drive_root = get_drive_root(create=False)
    staged: dict[str, Path] = {}

    for rel in rel_paths:
        rel_p = Path(rel)
        if ".." in rel_p.parts:
            raise ValueError(f"Invalid relative cache path: {rel_p}")
        drive_src = drive_root / rel_p
        src = drive_src if drive_src.is_file() else (REPO_ROOT / rel_p)
        if not src.is_file():
            if cache_root is not None and (cache_root / rel_p).exists():
                raise FileNotFoundError(f"Cache has no verifiable source for '{rel_p}'")
            continue
        if rel_p.is_absolute() or cache_root is None or src.resolve().is_relative_to(cache_root.resolve()):
            staged[str(rel_p)] = src
            continue
        dst = cache_root / rel_p
        if not dst.resolve().is_relative_to(cache_root.resolve()):
            raise ValueError(f"Cache destination escapes root: {dst}")
        source_digest = file_sha256(src)
        if not dst.is_file() or source_digest != file_sha256(dst):
            atomic_copy(src, dst)
            if file_sha256(dst) != source_digest:
                raise OSError(f"Staged file differs from source: {dst}")
        staged[str(rel_p)] = dst
    return staged


def read_registry(path: Path) -> dict[str, Any]:
    """Validate the entire registry, including entries not selected by a caller."""
    def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate registry key {key!r}")
            obj[key] = value
        return obj

    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_pairs)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Corrupted or unreadable registry file '{path}': {exc}") from exc
    if (not isinstance(doc, dict) or not isinstance(doc.get("models"), dict)
            or not isinstance(doc.get("status"), str) or not doc["status"].strip()):
        raise ValueError(f"Corrupted registry file '{path}': expected status and models")
    seen: set[Path] = set()
    for name, entry in doc["models"].items():
        runs = entry.get("runs") if isinstance(entry, dict) else None
        if (not name or name.strip() != name or name.endswith(".") or not isinstance(runs, dict)
                or not runs or ("demo_seed" in entry and str(entry["demo_seed"]) not in runs)):
            raise ValueError(f"Corrupted registry '{path}': invalid runs for {name!r}")
        for seed, rel in runs.items():
            parts = rel.split("/") if isinstance(rel, str) else []
            if (not seed.isdecimal() or str(int(seed)) != seed or len(parts) != 3
                    or parts[:2] != [name, f"seed{seed}"] or not parts[2]
                    or parts[2].strip() != parts[2] or parts[2].endswith(".")
                    or "\\" in rel or ":" in rel or Path(rel) in seen):
                raise ValueError(f"Corrupted registry '{path}': invalid run {name}/{seed} = {rel!r}")
            seen.add(Path(rel))
    return doc


# Digest of the reviewed index, normalized for Git line endings.
_ARCHIVE_SHA256 = "025fb3c808ac7f04a958702933abbf08cb70c66a8dbcf713350f1342741d8ccd"


def archive_catalog() -> dict[str, Any]:
    raw = (REPO_ROOT / "assets/archive_sha256.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != _ARCHIVE_SHA256:
        raise ValueError("Archive SHA-256 index has changed. Restore the reviewed index before use.")
    return json.loads(raw)


def archive_index() -> dict[str, Any]:
    return archive_catalog()["runs"]


def result_roots(drive_root: Path | None = None, registry: Path | None = None) -> tuple[Path, ...]:
    """Use the same candidate roots for checkpoint authorization and write protection."""
    drive = drive_root if drive_root is not None else get_drive_root(create=False)
    cache = get_cache_root(create=False)
    roots = [drive / "results", REPO_ROOT / "results"]
    if cache is not None:
        roots.append(cache / "results")
    if registry is not None:
        roots.append(registry.resolve().parent)
    return tuple(dict.fromkeys(p.resolve() for p in roots))


def find_registered_run(
    run_dir: str | Path,
    drive_root: Path | None = None,
    extra_registry_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Match a run or descendant. A frozen mirror always outranks a less restrictive one."""
    target = Path(run_dir).resolve()
    extra = resolve_registry_path(extra_registry_path) if extra_registry_path is not None else None
    roots = list(result_roots(drive_root, extra))
    # Standalone exported trees can also contain their own two registries.
    roots.extend(p for p in (target, *target.parents) if p.name == "results" and p not in roots)
    candidates = [base / name for base in roots for name in ("frozen_registry.json", "diagnostic_registry.json")]
    if extra is not None:
        candidates.insert(0, extra)
    matches = []
    for rp in dict.fromkeys(candidates):
        if not rp.exists() and not rp.is_symlink() and rp != extra:
            continue
        doc = read_registry(rp)
        for exp_id, entry in doc["models"].items():
            for seed, rel in entry["runs"].items():
                for base in roots:
                    run_root = (base / rel).resolve()
                    if target == run_root or run_root in target.parents:
                        matches.append({
                            "registry_path": str(rp), "registry_name": rp.name,
                            "status": doc["status"].strip().lower(), "experiment_id": exp_id,
                            "seed": seed, "rel_run": rel, "root": run_root,
                        })
    # The reviewed proxy experiments are intentionally outside the formal registry.
    # The independent index also protects these paths when a registry mirror is absent.
    for rel in archive_index():
        exp_id, seed, _ = rel.split("/")
        for base in roots:
            root = (base / rel).resolve()
            if target == root or root in target.parents:
                matches.append({
                    "registry_path": str(REPO_ROOT / "assets/archive_sha256.json"),
                    "registry_name": "archive_sha256.json", "status": "frozen",
                    "experiment_id": exp_id, "seed": seed[4:], "rel_run": rel, "root": root,
                })
    return max(matches, key=lambda m: m["status"] == "frozen", default=None)


@contextmanager
def rollback_files(paths: Iterable[Path]) -> Iterator[None]:
    """Restore bytes and mtimes on a failed multi-file update (single writer).

    Writers replace individual files atomically. This protects against exceptions,
    not a process kill or concurrent writers. Never follow symlinks at the file leaf.
    """
    targets = list(dict.fromkeys(Path(p) for p in paths))
    backups: dict[Path, Path | None] = {}
    temp = Path(tempfile.mkdtemp(prefix="wafer-rollback-"))
    keep_backups = False
    try:
        for i, target in enumerate(targets):
            if target.is_symlink() or (target.exists() and not target.is_file()):
                raise ValueError(f"Refusing non-regular file target '{target}'")
            backup = None
            if target.exists():
                backup = temp / str(i)
                shutil.copy2(target, backup)
            backups[target] = backup
        manifest = {str(p.absolute()): b.name if b else None for p, b in backups.items()}
        (temp / "recovery.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        try:
            yield
        except BaseException:
            failures = []
            for target, backup in reversed(list(backups.items())):
                try:
                    if backup is None:
                        target.unlink(missing_ok=True)
                    elif (not target.exists() or target.stat().st_mtime_ns != backup.stat().st_mtime_ns
                          or file_sha256(target) != file_sha256(backup)):
                        atomic_copy(backup, target)
                except BaseException as exc:
                    failures.append(f"{target}: {exc}")
            if failures:
                keep_backups = True
                raise OSError(f"Rollback incomplete. Backups and recovery.json retained at '{temp}': {failures}")
            raise
    finally:
        if not keep_backups:
            shutil.rmtree(temp)


def write_text_batch(files: dict[Path, str]) -> None:
    """Precompute the group, then publish with individual atomic replaces and rollback."""
    with rollback_files(files):
        for dst, text in files.items():
            atomic_write_text(dst, text)


def report_directories(
    label: str, out_dir: Path | None, mirror_drive: bool = False,
) -> tuple[Path, Path | None]:
    """Rechecks never publish over an archive, even with an explicit mirror request."""
    if out_dir is None:
        target = Path(tempfile.mkdtemp(prefix=f"wafer-{label}-"))
    else:
        target = Path(out_dir)
        if find_registered_run(target) or (target.exists() and (not target.is_dir() or any(target.iterdir()))):
            raise FileExistsError(f"Use a new empty output directory outside registered runs: {target}")
        target.mkdir(parents=True, exist_ok=True)
    mirror = None
    if mirror_drive:
        root = get_drive_root(create=True) / "results" / "rechecks"
        root.mkdir(parents=True, exist_ok=True)
        mirror = Path(tempfile.mkdtemp(dir=root, prefix=f"{label}-"))
    print(f"[{label}] output: {target}" + (f", mirror: {mirror}" if mirror else ""))
    return target, mirror


def write_audit_tables(
    files: dict[Path, str], *, canonical: Path, default_run: bool,
) -> None:
    """Publish an independent table set, or compare with an existing set without rewriting it."""
    directory = next(iter(files)).parent
    if find_registered_run(directory) or (not default_run and directory.resolve() == canonical.resolve()):
        raise FileExistsError(f"Protected archive output directory: {directory}")
    if directory.exists() and any(directory.iterdir()):
        if (set(directory.iterdir()) != set(files)
                or any(not f.is_file() or f.is_symlink()
                       or f.read_bytes() != text.replace("\r\n", "\n").encode("utf-8")
                       for f, text in files.items())):
            raise FileExistsError(f"Output conflicts with existing tables in '{directory}'. Use a fresh --out-dir.")
        return
    write_text_batch(files)


def atomic_write_text(dst: Path, text: str, encoding: str = "utf-8") -> None:
    """Atomically write text content to `dst` with canonical LF line endings (avoids Windows \\r\\r\\n)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=f".tmp_{dst.name}_")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_bytes(normalized.encode(encoding))
        os.replace(tmp_path, dst)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def atomic_copy(src: Path, dst: Path) -> None:
    """Atomically copy `src` to `dst` via a temporary sibling file (prevents partial Drive writes)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=f".tmp_{dst.name}_")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        if tmp_path.stat().st_size != src.stat().st_size or file_sha256(tmp_path) != file_sha256(src):
            raise IOError(f"Content mismatch during atomic copy to {dst}")
        os.replace(tmp_path, dst)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
