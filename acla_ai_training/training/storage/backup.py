"""Archive the JSON documents in the local telemetry store."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory

from training.storage import JsonTelemetryStore, get_shared_telemetry_store


ARCHIVE_PREFIX = "telemetry_json"
ARCHIVE_SUFFIX = ".tar.gz"


def _backup_directory(store: JsonTelemetryStore, override: Path | None) -> Path:
    if override is not None:
        return override
    configured = os.environ.get("TELEMETRY_BACKUP_DIR")
    return Path(configured) if configured else store.store_dir.parent / "telemetry_json_backups"


def _archive_info(path: Path) -> dict:
    stat = path.stat()
    return {
        "filename": path.name,
        "path": str(path),
        "size_bytes": stat.st_size,
        "size_mb": round(stat.st_size / (1024 * 1024), 2),
        "created_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
    }


def create_telemetry_backup(
    store: JsonTelemetryStore | None = None,
    *,
    backup_dir: Path | None = None,
    prefix: str = ARCHIVE_PREFIX,
) -> dict:
    store = store or get_shared_telemetry_store()
    backup_dir = _backup_directory(store, backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%d_%H%M%S_%f")
    archive_path = backup_dir / f"{prefix}_{stamp}{ARCHIVE_SUFFIX}"
    store_info = store.get_cache_info()
    directory_overrides = store.registered_directories()
    path_overrides = store.registered_paths()
    datasets = []
    documents = []
    for index, entry in enumerate(store_info["entries"]):
        key = entry["cache_key"]
        directory = directory_overrides.get(key)
        datasets.append({
            "cache_key": key,
            "directory": str(directory.resolve()) if directory is not None else None,
            "path": str(path_overrides[key]) if key in path_overrides else None,
            "single_file": store.is_file_dataset(key),
        })
        for path in sorted(store.dataset_files(key)):
            if path.is_file() and not path.is_symlink():
                documents.append((path, f"datasets/{index}/{path.name}"))

    manifest = {
        "format": ARCHIVE_PREFIX,
        "created_at": now.isoformat(),
        "store_directory": str(store.store_dir),
        "entry_count": len(datasets),
        "file_count": len(documents),
        "size_bytes": sum(path.stat().st_size for path, _ in documents),
        "entries": store_info["entries"],
        "datasets": datasets,
    }
    with NamedTemporaryFile(dir=backup_dir, delete=False) as temp_file:
        temp_path = Path(temp_file.name)
    try:
        with tarfile.open(temp_path, "w:gz") as archive:
            manifest_data = json.dumps(manifest, ensure_ascii=False).encode("utf-8")
            manifest_member = tarfile.TarInfo("manifest.json")
            manifest_member.size = len(manifest_data)
            archive.addfile(manifest_member, BytesIO(manifest_data))
            for path, member_name in documents:
                with path.open("rb") as document:
                    info = os.fstat(document.fileno())
                    member = tarfile.TarInfo(member_name)
                    member.size = info.st_size
                    member.mtime = info.st_mtime
                    archive.addfile(member, document)
        temp_path.replace(archive_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return {"status": "success", "backup": _archive_info(archive_path), "manifest": manifest}


def list_telemetry_backups(
    store: JsonTelemetryStore | None = None,
    *,
    backup_dir: Path | None = None,
) -> dict:
    store = store or get_shared_telemetry_store()
    backup_dir = _backup_directory(store, backup_dir)
    backups = sorted(
        (_archive_info(path) for path in backup_dir.glob(f"{ARCHIVE_PREFIX}_*{ARCHIVE_SUFFIX}")
         if path.is_file()),
        key=lambda item: item["created_at"],
        reverse=True,
    )
    return {
        "backup_directory": str(backup_dir),
        "backup_count": len(backups),
        "backups": backups,
    }


def restore_telemetry_backup(
    backup_name: str,
    store: JsonTelemetryStore | None = None,
    *,
    backup_dir: Path | None = None,
    create_safety_backup: bool = True,
) -> dict:
    store = store or get_shared_telemetry_store()
    backup_dir = _backup_directory(store, backup_dir)
    if (Path(backup_name).name != backup_name
            or not backup_name.startswith(f"{ARCHIVE_PREFIX}_")
            or not backup_name.endswith(ARCHIVE_SUFFIX)):
        raise ValueError("Expected a JSON telemetry backup filename")
    archive_path = backup_dir / backup_name

    with TemporaryDirectory(prefix="telemetry_restore_", dir=backup_dir) as temp_dir:
        staging = Path(temp_dir)
        with tarfile.open(archive_path, "r|gz") as archive:
            manifest_member = archive.next()
            if (manifest_member is None or manifest_member.name != "manifest.json"
                    or not manifest_member.isfile()):
                raise ValueError("Telemetry backup has no manifest")
            with archive.extractfile(manifest_member) as manifest_file:
                manifest = json.load(manifest_file)
            if manifest.get("format") != ARCHIVE_PREFIX:
                raise ValueError("Unrecognized telemetry backup format")
            datasets = manifest["datasets"]
            locations = {}
            exact_paths = {}
            single_files = set()
            for dataset in datasets:
                key = dataset["cache_key"]
                if key in locations:
                    raise ValueError(f"Duplicate dataset {key!r} in telemetry backup")
                store.dataset_directory(key)
                directory = dataset["directory"]
                if directory is not None and not Path(directory).is_absolute():
                    raise ValueError(f"Invalid custom directory for {key!r} in telemetry backup")
                locations[key] = directory
                exact = dataset.get("path")
                if exact is not None and not Path(exact).is_absolute():
                    raise ValueError(f"Invalid custom path for {key!r} in telemetry backup")
                exact_paths[key] = exact
                if dataset.get("single_file"):
                    if exact is None:
                        raise ValueError(f"Missing path for JSON dataset {key!r}")
                    single_files.add(key)

            dataset_roots = {f"datasets/{index}": staging / str(index) for index in range(len(datasets))}
            member = archive.next()
            while member is not None:
                member_dir, _, filename = member.name.rpartition("/")
                if member_dir not in dataset_roots or not filename.endswith(".json") or not member.isfile():
                    raise ValueError(f"Invalid backup document {member.name!r}")
                target = dataset_roots[member_dir] / filename
                target.parent.mkdir(exist_ok=True)
                with archive.extractfile(member) as source, target.open("xb") as destination:
                    shutil.copyfileobj(source, destination)
                os.utime(target, (member.mtime, member.mtime))
                member = archive.next()
            if sum(1 for path in staging.glob("*/*.json")) != manifest["file_count"]:
                raise ValueError("Telemetry backup has missing documents")

        custom_keys = store.registered_directories()
        custom_paths = store.registered_paths()
        safety_backup = None
        if create_safety_backup:
            snapshot_store = JsonTelemetryStore(store.store_dir)
            for key, directory in {**custom_keys, **locations}.items():
                snapshot_store.register_directory(key, directory)
            for key, location in {**custom_paths, **exact_paths}.items():
                snapshot_store.register_path(key, location)
            if snapshot_store.list_cache_keys():
                safety_backup = create_telemetry_backup(
                    snapshot_store, backup_dir=backup_dir, prefix=f"{ARCHIVE_PREFIX}_prerestore",
                )["backup"]

        for key in store.list_cache_keys():
            if key not in custom_keys and key not in custom_paths and key not in locations:
                store.clear_cache(key)

        for index, (key, directory) in enumerate(locations.items()):
            store.register_directory(key, directory)
            store.register_path(key, exact_paths[key])
            store.clear_cache(key)
            location = store.dataset_path(key)
            target_dir = location.parent if key in single_files else location
            target_dir.mkdir(parents=True, exist_ok=True)
            for path in (staging / str(index)).glob("*.json"):
                with NamedTemporaryFile(dir=target_dir, delete=False) as temp_file:
                    temp_path = Path(temp_file.name)
                    try:
                        with path.open("rb") as source:
                            shutil.copyfileobj(source, temp_file)
                        temp_file.close()
                        info = path.stat()
                        os.utime(temp_path, ns=(info.st_atime_ns, info.st_mtime_ns))
                        temp_path.replace(location if key in single_files else target_dir / path.name)
                    finally:
                        temp_path.unlink(missing_ok=True)

    return {
        "status": "success",
        "restored_backup": _archive_info(archive_path),
        "safety_backup": safety_backup,
        "store_info": store.get_cache_info(),
    }
