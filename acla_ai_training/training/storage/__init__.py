"""JSON document storage for telemetry preparation and annotation."""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import RLock
from typing import Any, Iterator
from urllib.parse import quote, unquote

logger = logging.getLogger(__name__)

_SINGLE_FILE_FORMAT = "acla.telemetry.documents"
_UNCHANGED = object()


@dataclass(frozen=True)
class DatasetInfo:
    document_count: int
    total_bytes: int
    updated_at: str


def _filename_part(value: str) -> str:
    if not value or value in (".", ".."):
        raise ValueError("Dataset keys and document IDs must be non-empty names")
    return quote(value, safe="")


def _json_value(value: Any) -> Any:
    # Pandas emits NaN for missing numeric telemetry. Persist it as JSON null.
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


class JsonTelemetryStore:
    """Store each complete session or top lap as a JSON document."""

    def __init__(self, store_directory: str | Path | None = None) -> None:
        default_dir = Path(__file__).resolve().parents[2] / "storage" / "telemetry_json_store"
        self.store_dir = Path(store_directory or os.environ.get("TELEMETRY_STORE_DIR", default_dir))
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._key_dirs: dict[str, Path] = {}
        self._key_paths: dict[str, Path] = {}
        self.annotation_lock = RLock()

    def register_directory(self, cache_key: str, directory: str | Path | None) -> None:
        if directory:
            path = Path(directory)
            path.mkdir(parents=True, exist_ok=True)
            self._key_dirs[cache_key] = path
        else:
            self._key_dirs.pop(cache_key, None)

    def registered_directories(self) -> dict[str, Path]:
        return dict(self._key_dirs)

    def register_path(self, cache_key: str, path: str | Path | None) -> None:
        """Register the exact location of a managed annotation dataset."""
        if path:
            self._key_paths[cache_key] = Path(path).expanduser().resolve()
        else:
            self._key_paths.pop(cache_key, None)

    def registered_paths(self) -> dict[str, Path]:
        return dict(self._key_paths)

    def dataset_path(self, cache_key: str) -> Path:
        location = Path(cache_key)
        if location.is_absolute():
            return location
        if cache_key in self._key_paths:
            return self._key_paths[cache_key]
        return self._key_dirs.get(cache_key, self.store_dir) / _filename_part(cache_key)

    def dataset_directory(self, cache_key: str) -> Path:
        return self.dataset_path(cache_key)

    def is_file_dataset(self, cache_key: str) -> bool:
        path = self.dataset_path(cache_key)
        if path.is_dir():
            return False
        return path.is_file() or (
            path.suffix.lower() == ".json"
            and (cache_key in self._key_paths or Path(cache_key).is_absolute())
        )

    def document_path(self, cache_key: str, document_id: str) -> Path:
        directory = self.dataset_path(cache_key)
        if self.is_file_dataset(cache_key):
            return directory
        name = _filename_part(str(document_id))
        encoded = directory / f"{name}.json"
        literal = f"{document_id}.json"
        if not encoded.exists() and Path(literal).name == literal and (directory / literal).is_file():
            return directory / literal
        return encoded

    def dataset_files(self, cache_key: str) -> Iterator[Path]:
        path = self.dataset_path(cache_key)
        candidates = (path,) if self.is_file_dataset(cache_key) else path.glob("*.json")
        for item in candidates:
            if item.is_file():
                yield item

    @staticmethod
    def _read_json(path: Path) -> Any:
        with path.open(encoding="utf-8") as source:
            return json.load(source)

    @staticmethod
    def _is_envelope(document: Any) -> bool:
        if not isinstance(document, dict) or "data" not in document:
            return False
        metadata = document.get("metadata")
        return isinstance(metadata, dict) and "cache_key" in metadata and "document_id" in metadata

    def _file_entries(self, cache_key: str) -> dict[str, Any]:
        path = self.dataset_path(cache_key)
        try:
            document = self._read_json(path)
        except FileNotFoundError:
            return {}
        if isinstance(document, dict) and document.get("format") == _SINGLE_FILE_FORMAT:
            return document["documents"]
        return {path.stem: document}

    @staticmethod
    def _write_json(path: Path, value: Any) -> bool:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as temporary_dir:
                temporary_path = Path(temporary_dir) / path.name
                with temporary_path.open("w", encoding="utf-8") as output:
                    json.dump(_json_value(value), output, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                    output.write("\n")
                temporary_path.replace(path)
        except (OSError, TypeError, ValueError):
            logger.exception("Could not save telemetry document %s", path)
            return False
        return True

    @staticmethod
    def _copy_file(source: Path, destination: Path) -> bool:
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=destination.parent) as temporary_dir:
                temporary = Path(temporary_dir) / destination.name
                copyfile(source, temporary)
                temporary.replace(destination)
        except OSError:
            logger.exception("Could not copy %s to %s", source, destination)
            return False
        return True

    @staticmethod
    def _require_managed(cache_key: str) -> None:
        if Path(cache_key).is_absolute():
            raise ValueError("Direct source paths are read-only")

    def copy_dataset_file(self, source_key: str, copy_key: str) -> bool:
        self._require_managed(copy_key)
        return self._copy_file(self.dataset_path(source_key), self.dataset_path(copy_key))

    def copy_document(self, source_key: str, copy_key: str, document_id: str, *, payload: Any = _UNCHANGED) -> bool:
        self._require_managed(copy_key)
        if self.is_file_dataset(source_key):
            document = self._file_entries(source_key)[document_id]
        else:
            original = self.document_path(source_key, document_id)
            if payload is _UNCHANGED and not self.is_file_dataset(copy_key):
                return self._copy_file(original, self.dataset_path(copy_key) / original.name)
            document = self._read_json(original)
        if payload is not _UNCHANGED:
            document = {**document, "data": payload} if self._is_envelope(document) else payload
        if self.is_file_dataset(copy_key):
            entries = self._file_entries(copy_key)
            entries[str(document_id)] = document
            return self._write_json(self.dataset_path(copy_key), {"format": _SINGLE_FILE_FORMAT, "documents": entries})
        return self._write_json(self.document_path(copy_key, document_id), document)

    def save_document(
        self,
        cache_key: str,
        document_id: str,
        payload: Any,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        self._require_managed(cache_key)
        records = payload.get("data", payload) if isinstance(payload, dict) else payload
        document_metadata = {
            **(metadata or {}),
            "cache_key": cache_key,
            "document_id": str(document_id),
            "record_count": len(records) if isinstance(records, (list, dict)) else int(records is not None),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        document = {"metadata": document_metadata, "data": payload}
        with self.annotation_lock:
            if self.is_file_dataset(cache_key):
                entries = self._file_entries(cache_key)
                entries[str(document_id)] = document
                return self._write_json(self.dataset_path(cache_key), {"format": _SINGLE_FILE_FORMAT, "documents": entries})
            return self._write_json(self.document_path(cache_key, document_id), document)

    def get_document(self, cache_key: str, document_id: str) -> Any:
        try:
            if self.is_file_dataset(cache_key):
                document = self._file_entries(cache_key).get(str(document_id))
            else:
                document = self._read_json(self.document_path(cache_key, document_id))
        except FileNotFoundError:
            return None
        return document["data"] if self._is_envelope(document) else document

    def list_document_ids(self, cache_key: str) -> list[str]:
        if self.is_file_dataset(cache_key):
            return sorted(self._file_entries(cache_key))
        return sorted({unquote(path.stem) for path in self.dataset_files(cache_key)})

    def iter_documents(self, cache_key: str, include_ids: bool = False) -> Iterator[Any]:
        for document_id in self.list_document_ids(cache_key):
            payload = self.get_document(cache_key, document_id)
            if payload is not None:
                yield (payload, document_id) if include_ids else payload

    def delete_document(self, cache_key: str, document_id: str) -> bool:
        self._require_managed(cache_key)
        with self.annotation_lock:
            path = self.document_path(cache_key, document_id)
            if self.is_file_dataset(cache_key):
                entries = self._file_entries(cache_key)
                if str(document_id) not in entries:
                    return False
                del entries[str(document_id)]
                if entries:
                    return self._write_json(path, {"format": _SINGLE_FILE_FORMAT, "documents": entries})
            try:
                path.unlink()
            except FileNotFoundError:
                return False
            return True

    def has_cached_data(self, cache_key: str) -> bool:
        return bool(self.list_document_ids(cache_key))

    def list_cache_keys(self) -> list[str]:
        overrides = {path.resolve() for path in self._key_paths.values()}
        keys = {
            unquote(path.name) for path in self.store_dir.iterdir()
            if path.is_dir() and path.resolve() not in overrides
        }
        keys.update(self._key_dirs)
        keys.update(self._key_paths)
        return sorted(key for key in keys if self.has_cached_data(key))

    def clear_cache(self, cache_key: str | None = None) -> None:
        with self.annotation_lock:
            for key in self.list_cache_keys() if cache_key is None else [cache_key]:
                self._require_managed(key)
                for path in self.dataset_files(key):
                    path.unlink(missing_ok=True)

    def get_cache_metadata(self, cache_key: str) -> DatasetInfo | None:
        count = total_bytes = 0
        last_modified = 0.0
        for path in self.dataset_files(cache_key):
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            count += 1
            total_bytes += info.st_size
            last_modified = max(last_modified, info.st_mtime)
        if not count:
            return None
        return DatasetInfo(
            document_count=len(self.list_document_ids(cache_key)) if self.is_file_dataset(cache_key) else count,
            total_bytes=total_bytes,
            updated_at=datetime.fromtimestamp(last_modified, timezone.utc).isoformat(),
        )

    def get_cache_info(self) -> dict[str, Any]:
        entries = []
        total_bytes = 0
        for key in self.list_cache_keys():
            info = self.get_cache_metadata(key)
            if info is None:
                continue
            entries.append({
                "cache_key": key,
                "document_count": info.document_count,
                "directory": str(self.dataset_directory(key)),
                "updated_at": info.updated_at,
                "size_mb": round(info.total_bytes / (1024 * 1024), 2),
            })
            total_bytes += info.total_bytes
        return {
            "store_directory": str(self.store_dir),
            "entry_count": len(entries),
            "total_size_mb": round(total_bytes / (1024 * 1024), 2),
            "entries": entries,
        }


@lru_cache(maxsize=1)
def get_shared_telemetry_store() -> JsonTelemetryStore:
    from training.pipelines.manifest import registry
    from training.pipelines.manifest.models import register_annotation_outputs

    store = JsonTelemetryStore()
    for pipeline_id in registry.list_pipelines():
        pipeline = registry.load(pipeline_id)
        if pipeline is not None:
            register_annotation_outputs(pipeline, store)
    return store
