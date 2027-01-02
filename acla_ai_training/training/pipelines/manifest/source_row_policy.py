"""Component-defined row semantics for single-file annotation inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


def _rows(payload):
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        return payload["data"]
    if isinstance(payload, list):
        return payload
    return []


def _with_rows(payload, rows):
    if isinstance(payload, dict):
        return {**payload, "data": rows}
    return rows


@dataclass(frozen=True)
class SourceRowPolicy:
    rows: Callable[[Any], list]
    replace_rows: Callable[[Any, list], Any]
    identity: Callable[[Any, int], str]
    affected: Callable[[list, Any, Any], set[str]]
    uses_source_baseline: bool = False


def _position(_row, index):
    return f"index:{index}"


def _segment_id(row, index):
    if isinstance(row, dict) and row.get("id") is not None:
        return f"id:{row['id']}"
    return _position(row, index)


def _range(segment):
    start, end = segment.get("start_index"), segment.get("end_index")
    return range(start, end) if isinstance(start, int) and isinstance(end, int) else range(0)


def _changed_annotations(before, after):
    def by_id(rows):
        return {
            str(row.get("id") or index): row
            for index, row in enumerate(rows)
            if isinstance(row, dict)
        }

    old, new = by_id(before), by_id(after)
    return [
        row
        for identity in old.keys() | new.keys()
        if old.get(identity) != new.get(identity)
        for row in (old.get(identity), new.get(identity))
        if row is not None
    ]


def _sample_effects(source_rows, before, after):
    segments = _changed_annotations(before, after)
    return {
        _position(source_rows[index], index)
        for segment in segments
        for index in _range(segment)
        if 0 <= index < len(source_rows)
    }


def _segment_effects(source_rows, before, after):
    segments = _changed_annotations(before, after)
    identities = {
        f"id:{identity}"
        for segment in segments
        for identity in (segment.get("id"), segment.get("parent_id"))
        if identity is not None
    }
    keys = {_segment_id(row, index) for index, row in enumerate(source_rows)}
    changed = keys & identities
    for segment in segments:
        if any(f"id:{segment.get(field)}" in keys for field in ("id", "parent_id")):
            continue
        span = _range(segment)
        changed.update(
            _segment_id(row, index)
            for index, row in enumerate(source_rows)
            if isinstance(row, dict)
            and span.start < _range(row).stop
            and _range(row).start < span.stop
        )
    return changed


def _in_place_effects(_source_rows, before, after):
    # New and removed segments also need markers when the editor writes to the copy itself.
    old = {_segment_id(row, i): row for i, row in enumerate(before)}
    new = {_segment_id(row, i): row for i, row in enumerate(after)}
    return {key for key in old.keys() | new.keys() if old.get(key) != new.get(key)}


TELEMETRY_SAMPLE_ROWS = SourceRowPolicy(_rows, _with_rows, _position, _sample_effects)
ANNOTATED_SEGMENT_ROWS = SourceRowPolicy(_rows, _with_rows, _segment_id, _segment_effects, True)
IN_PLACE_SEGMENT_ROWS = SourceRowPolicy(_rows, _with_rows, _segment_id, _in_place_effects)
