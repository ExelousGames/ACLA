from __future__ import annotations

import pytest

from training.pipelines.manifest.models import AnnotationNode
from training.pipelines.manifest.source_copy import (
    CHUNK_ID_PATH,
    DICTIONARY_KEY_PATH,
    mark_source_edit,
    sync_source_copy,
)
from training.pipelines.manifest.source_row_policy import TELEMETRY_SAMPLE_ROWS
from training.storage import JsonTelemetryStore


PROTECTION_REF = {
    "label": "source_row_id -> row_id",
    "output_path": "source_row_id",
    "input_path": "row_id",
}

DICTIONARY_KEY_PROTECTION_REF = {
    "label": "Dictionary key -> Dictionary key",
    "output_path": DICTIONARY_KEY_PATH,
    "input_path": DICTIONARY_KEY_PATH,
}


class MemoryStore:
    def __init__(self) -> None:
        self.data: dict[str, dict[str, object]] = {}

    def has_cached_data(self, cache_key: str) -> bool:
        return bool(self.data.get(cache_key))

    def list_document_ids(self, cache_key: str) -> list[str]:
        return sorted(self.data.get(cache_key, {}).keys())

    def get_document(self, cache_key: str, chunk_id: str):
        return self.data.get(cache_key, {}).get(chunk_id)

    def save_document(self, cache_key: str, chunk_id: str, payload) -> bool:
        self.data.setdefault(cache_key, {})[chunk_id] = payload
        return True


def test_folder_copy_does_not_require_a_protection_reference() -> None:
    store = MemoryStore()
    payload = [{"row_id": 1, "v": "new"}]
    store.save_document("source", "chunk-1", payload)

    summary = sync_source_copy(
        store, source_key="source", copy_key="copy", output_key="output",
    )

    assert summary.chunks_copied == 1
    assert store.get_document("copy", "chunk-1") == payload


@pytest.mark.parametrize("file_key", ["source", "copy"])
def test_copy_between_file_and_folder_preserves_destination_edits(tmp_path, file_key) -> None:
    store = JsonTelemetryStore(tmp_path)
    store.register_path(file_key, tmp_path / f"{file_key}.json")
    rows = [{"speed": 100}, {"speed": 110}]
    updated = [{"speed": 120}, {"speed": 130}]
    for session in ("edited", "untouched"):
        store.save_document("source", session, rows)

    summary = sync_source_copy(store, source_key="source", copy_key="copy")
    assert summary.chunks_copied == 2
    assert store.list_document_ids("copy") == ["edited", "untouched"]
    assert sync_source_copy(store, source_key="source", copy_key="copy").chunks_skipped_unchanged == 2

    mark_source_edit(
        store, "copy", "edited", before=[], after=[{"start_index": 0, "end_index": 1}],
        row_policy=TELEMETRY_SAMPLE_ROWS,
    )
    for session in ("edited", "untouched"):
        store.save_document("source", session, updated)
    summary = sync_source_copy(store, source_key="source", copy_key="copy")
    assert summary.rows_preserved == 1
    assert store.get_document("copy", "untouched") == updated
    expected = [rows[0], updated[1]] if file_key == "copy" else rows
    assert store.get_document("copy", "edited") == expected


def test_copy_to_renamed_file_keeps_plain_json_document_id(tmp_path) -> None:
    store = JsonTelemetryStore(tmp_path)
    source = tmp_path / "drive.json"
    source.write_text('[{"speed":100}]')
    store.register_path("copy", tmp_path / "practice.json")

    sync_source_copy(store, source_key=str(source), copy_key="copy")

    assert store.list_document_ids("copy") == ["drive"]
    assert store.get_document("copy", "drive") == [{"speed": 100}]


def test_source_copy_copies_missing_chunks_with_configured_protection() -> None:
    store = MemoryStore()
    store.save_document("source", "chunk-1", [{"row_id": 1, "v": "new"}])

    summary = sync_source_copy(
        store,
        source_key="source",
        copy_key="copy",
        output_key="output",
        protection_reference=PROTECTION_REF,
    )

    assert summary.chunks_copied == 1
    assert store.get_document("copy", "chunk-1") == [{"row_id": 1, "v": "new"}]


def test_source_copy_updates_unreferenced_rows_from_source() -> None:
    store = MemoryStore()
    store.save_document("source", "chunk-1", [{"row_id": 1, "v": "new"}])
    store.save_document("copy", "chunk-1", [{"row_id": 1, "v": "old"}])

    summary = sync_source_copy(
        store,
        source_key="source",
        copy_key="copy",
        output_key="output",
        protection_reference=PROTECTION_REF,
    )

    assert summary.chunks_updated == 1
    assert summary.rows_preserved == 0
    assert store.get_document("copy", "chunk-1") == [{"row_id": 1, "v": "new"}]


def test_source_copy_preserves_referenced_input_rows() -> None:
    store = MemoryStore()
    store.save_document(
        "source",
        "chunk-1",
        [{"row_id": 1, "v": "new"}, {"row_id": 2, "v": "new"}],
    )
    store.save_document(
        "copy",
        "chunk-1",
        [{"row_id": 1, "v": "old"}, {"row_id": 2, "v": "old"}],
    )
    store.save_document(
        "output",
        "output-chunk",
        [
            {
                "source_row_id": 1,
            }
        ],
    )

    summary = sync_source_copy(
        store,
        source_key="source",
        copy_key="copy",
        output_key="output",
        protection_reference=PROTECTION_REF,
    )

    assert summary.chunks_updated == 1
    assert summary.rows_preserved == 1
    assert store.get_document("copy", "chunk-1") == [
        {"row_id": 1, "v": "old"},
        {"row_id": 2, "v": "new"},
    ]


def test_many_output_rows_can_reference_one_protected_input_row() -> None:
    store = MemoryStore()
    store.save_document(
        "source",
        "chunk-1",
        [{"row_id": 1, "v": "new"}, {"row_id": 2, "v": "new"}],
    )
    store.save_document(
        "copy",
        "chunk-1",
        [{"row_id": 1, "v": "old"}, {"row_id": 2, "v": "old"}],
    )
    store.save_document(
        "output",
        "output-chunk",
        [
            {
                "source_row_id": 1,
            },
            {
                "source_row_id": 1,
            },
        ],
    )

    summary = sync_source_copy(
        store,
        source_key="source",
        copy_key="copy",
        output_key="output",
        protection_reference=PROTECTION_REF,
    )

    assert summary.rows_preserved == 1
    assert store.get_document("copy", "chunk-1") == [
        {"row_id": 1, "v": "old"},
        {"row_id": 2, "v": "new"},
    ]


def test_source_copy_preserves_referenced_input_chunk() -> None:
    store = MemoryStore()
    store.save_document("source", "session-1", [{"row_id": 1, "v": "new"}])
    store.save_document("copy", "session-1", [{"row_id": 1, "v": "old"}])
    store.save_document("output", "session-1", [{"chunk_index": "session-1"}])

    summary = sync_source_copy(
        store,
        source_key="source",
        copy_key="copy",
        output_key="output",
        protection_reference={
            "output_path": "chunk_index",
            "input_path": CHUNK_ID_PATH,
        },
    )

    assert summary.chunks_skipped_unchanged == 1
    assert summary.rows_preserved == 1
    assert store.get_document("copy", "session-1") == [{"row_id": 1, "v": "old"}]


def test_source_copy_can_match_output_chunk_to_input_chunk() -> None:
    store = MemoryStore()
    store.save_document("source", "session-1", [{"row_id": 1, "v": "new"}])
    store.save_document("copy", "session-1", [{"row_id": 1, "v": "old"}])
    store.save_document("output", "session-1", [{"id": "annotation"}])

    summary = sync_source_copy(
        store,
        source_key="source",
        copy_key="copy",
        output_key="output",
        protection_reference={
            "output_path": CHUNK_ID_PATH,
            "input_path": CHUNK_ID_PATH,
        },
    )

    assert summary.rows_preserved == 1
    assert store.get_document("copy", "session-1") == [{"row_id": 1, "v": "old"}]


def test_source_copy_preserves_dictionary_entry_by_key() -> None:
    store = MemoryStore()
    store.save_document(
        "source",
        "chunk-1",
        {
            "row-1": {"v": "new"},
            "row-2": {"v": "new"},
        },
    )
    store.save_document(
        "copy",
        "chunk-1",
        {
            "row-1": {"v": "old"},
            "row-2": {"v": "old"},
        },
    )
    store.save_document(
        "output",
        "output-chunk",
        {"row-1": {"label": "protected"}},
    )

    summary = sync_source_copy(
        store,
        source_key="source",
        copy_key="copy",
        output_key="output",
        protection_reference=DICTIONARY_KEY_PROTECTION_REF,
    )

    assert summary.chunks_updated == 1
    assert summary.rows_preserved == 1
    assert store.get_document("copy", "chunk-1") == {
        "row-1": {"v": "old"},
        "row-2": {"v": "new"},
    }


def test_dictionary_input_rejects_value_field_identity() -> None:
    store = MemoryStore()
    store.save_document("source", "chunk-1", {"row-1": {"row_id": 1, "v": "new"}})
    store.save_document("copy", "chunk-1", {"row-1": {"row_id": 1, "v": "old"}})
    store.save_document("output", "output-chunk", [{"source_row_id": 1}])

    with pytest.raises(ValueError, match="dictionary key"):
        sync_source_copy(
            store,
            source_key="source",
            copy_key="copy",
            output_key="output",
            protection_reference=PROTECTION_REF,
        )


def test_dictionary_output_value_field_can_reference_input_key() -> None:
    store = MemoryStore()
    store.save_document(
        "source",
        "chunk-1",
        {
            "row-1": {"v": "new"},
            "row-2": {"v": "new"},
        },
    )
    store.save_document(
        "copy",
        "chunk-1",
        {
            "row-1": {"v": "old"},
            "row-2": {"v": "old"},
        },
    )
    store.save_document("output", "output-chunk", {"row-1": {"source_row_id": "row-1"}})

    summary = sync_source_copy(
        store,
        source_key="source",
        copy_key="copy",
        output_key="output",
        protection_reference={
            "output_path": "source_row_id",
            "input_path": DICTIONARY_KEY_PATH,
        },
    )

    assert summary.rows_preserved == 1
    assert store.get_document("copy", "chunk-1") == {
        "row-1": {"v": "old"},
        "row-2": {"v": "new"},
    }


def test_annotation_node_serializes_protection_reference() -> None:
    node = AnnotationNode(
        id="ann",
        kind="lap",
        protection_reference=PROTECTION_REF,
    )

    restored = AnnotationNode.from_dict(node.to_dict())

    assert restored.protection_reference == PROTECTION_REF
