"""Dataset-shape checks shared by pipeline UI and tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from training.pipelines.manifest.node_kinds import InputDatasetShape, NodeKindSpec


@dataclass(frozen=True)
class DatasetCompatibility:
    status: Literal["compatible", "incompatible", "unavailable"]
    documents_checked: int = 0
    issues: dict[str, str] = field(default_factory=dict)
    message: str = ""


def payload_records(payload: Any) -> tuple[str, list[Any]]:
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        return "dict.data", payload["data"]
    if isinstance(payload, list):
        return "list", payload
    if isinstance(payload, dict):
        return "dict", [payload]
    return type(payload).__name__, [payload]


def is_segment_record(record: Any) -> bool:
    return (
        isinstance(record, dict)
        and "start_index" in record
        and "end_index" in record
        and ("labels" in record or "telemetry_data" in record)
    )


def is_session_record(record: Any) -> bool:
    if not isinstance(record, dict):
        return False
    if not is_segment_record(record):
        return True
    telemetry = record.get("telemetry_data")
    return isinstance(telemetry, list) and bool(telemetry)


def has_cached_data(store: Any, key: Optional[str]) -> bool:
    if not key:
        return False
    try:
        return store.has_cached_data(key)
    except Exception:
        return False


def input_requirements(spec: NodeKindSpec) -> str:
    """Describe the input contract without depending on any annotation route."""
    if spec.input_dataset_shape == "segments":
        description = "Annotated segment objects (start_index, end_index, labels or telemetry_data)"
        if spec.requires_telemetry:
            description += " with nonempty telemetry_data rows"
    else:
        description = "Telemetry row objects or annotated segments"
        if spec.requires_telemetry:
            description += " with nonempty telemetry_data rows"
    description += " in a JSON list or a data list inside a JSON object."
    if spec.required_telemetry_fields:
        description += " Required telemetry columns: " + ", ".join(spec.required_telemetry_fields) + "."
    return description


def _segment_issue(segment: dict, requires_telemetry: bool) -> Optional[str]:
    if not is_segment_record(segment):
        return "expected a segment with start_index, end_index, and labels or telemetry_data"
    for name in ("start_index", "end_index"):
        value = segment[name]
        if not (type(value) is int or (value is None and not requires_telemetry)):
            return f"{name} must be an integer" + (" or null" if not requires_telemetry else "")
    labels = segment.get("labels", [])
    if not isinstance(labels, list) or any(type(label) not in (str, int) for label in labels):
        return "labels must be a list of label IDs"
    telemetry = segment.get("telemetry_data", [])
    if not isinstance(telemetry, list) or any(not isinstance(row, dict) or not row for row in telemetry):
        return "telemetry_data must be a list of telemetry row objects"
    if requires_telemetry and not telemetry:
        return "telemetry_data must contain telemetry rows"
    return None


def _document_issue(records: list[Any], spec: NodeKindSpec) -> Optional[str]:
    """Check rows using the same segment representation as the annotation loader."""
    for index, record in enumerate(records):
        if not isinstance(record, dict) or not record:
            return f"Row {index + 1}: expected a nonempty JSON object."

    segment_flags = [is_segment_record(record) for record in records]
    contains_segments = any(segment_flags)
    expects_segments = spec.input_dataset_shape == "segments"
    if contains_segments and not all(segment_flags):
        return "Mixed telemetry and annotated segment rows in the same document."
    if expects_segments or contains_segments:
        for index, record in enumerate(records):
            issue = _segment_issue(record, spec.requires_telemetry)
            if issue:
                return f"Row {index + 1}: {issue}."
        telemetry_rows = (row for segment in records for row in segment.get("telemetry_data", []))
    else:
        # Reject malformed segment objects rather than treating their annotation
        # fields as ordinary telemetry columns.
        for index, record in enumerate(records):
            if "telemetry_data" in record or (
                "start_index" in record and "end_index" in record
            ) or ("labels" in record and ("start_index" in record or "end_index" in record)):
                return f"Row {index + 1}: incomplete annotated segment structure."
        telemetry_rows = iter(records)

    missing = set(spec.required_telemetry_fields)
    if missing:
        for row in telemetry_rows:
            missing.difference_update(row)
            if not missing:
                break
    if missing:
        return "Missing required telemetry columns: " + ", ".join(sorted(missing)) + "."
    return None


def check_input_dataset(
    store: Any,
    key: Optional[str],
    spec: NodeKindSpec,
) -> DatasetCompatibility:
    """Validate every document in a dataset against a component's input contract."""
    if not key:
        return DatasetCompatibility("unavailable", message="No input dataset configured.")
    try:
        document_ids = list(store.list_document_ids(key))
    except Exception as exc:
        return DatasetCompatibility("unavailable", message=f"Could not list dataset documents: {exc}")
    if not document_ids:
        return DatasetCompatibility("unavailable", message="Input dataset has no documents.")

    issues: dict[str, str] = {}
    has_mismatch = False
    for document_id in document_ids:
        try:
            payload = store.get_document(key, document_id)
        except Exception as exc:
            issues[document_id] = f"Could not read document: {exc}"
            continue
        if payload is None:
            issues[document_id] = "No readable document data."
            continue

        container, records = payload_records(payload)
        if container not in ("list", "dict.data"):
            issues[document_id] = "Expected a JSON list or an object containing a data list."
            has_mismatch = True
            continue
        if not records:
            issues[document_id] = "Document has no records."
            continue
        issue = _document_issue(records, spec)
        if issue:
            issues[document_id] = issue
            has_mismatch = True

    status = "incompatible" if has_mismatch else "unavailable" if issues else "compatible"
    return DatasetCompatibility(status, len(document_ids), issues)


def cache_key_matches_dataset_structure(
    store: Any,
    key: Optional[str],
    *,
    required_structure: InputDatasetShape,
) -> bool:
    spec = NodeKindSpec(
        kind="dataset_structure",
        category="annotation",
        display="",
        description="",
        ui_route="",
        input_dataset_shape=required_structure,
        requires_telemetry=required_structure == "records",
    )
    return check_input_dataset(store, key, spec).status == "compatible"


__all__ = [
    "DatasetCompatibility",
    "cache_key_matches_dataset_structure",
    "check_input_dataset",
    "input_requirements",
    "has_cached_data",
    "is_segment_record",
    "is_session_record",
    "payload_records",
]
