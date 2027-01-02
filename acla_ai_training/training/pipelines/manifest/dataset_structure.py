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


def training_records(payload: Any) -> list[Any]:
    """Training loaders also accept single records and legacy payload wrappers."""
    container, records = payload_records(payload)
    if container == "dict" and isinstance(payload.get("payload"), dict):
        return [payload["payload"]]
    return records


def complete_session_data(document: Any) -> tuple[list[dict], list]:
    """Validate a complete session without copying the telemetry or loading the model."""
    if not isinstance(document, dict):
        raise ValueError("segment_cropper session document must be an object")
    telemetry = document.get("telemetry_data")
    annotations = document.get("annotations")
    if not isinstance(telemetry, list) or not all(isinstance(row, dict) for row in telemetry):
        raise ValueError("segment_cropper session telemetry_data must be a list of rows")
    if not telemetry:
        raise ValueError("segment_cropper session telemetry_data must not be empty")
    if not isinstance(annotations, list):
        raise ValueError("segment_cropper session annotations must be a list")
    return telemetry, annotations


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
    if spec.input_dataset_shape == "complete_session":
        return "One JSON object per session with nonempty telemetry_data rows and an annotations list."
    if spec.input_dataset_shape in ("labeled_telemetry", "forecast_telemetry"):
        description = "Objects with a labels list and nonempty telemetry_data"
        if spec.input_dataset_shape == "forecast_telemetry":
            description += " or forecast_telemetry_data"
    elif spec.input_dataset_shape == "segments":
        if spec.category == "training":
            description = "Segments with start_index, end_index, labels and parent segment telemetry_data"
        else:
            description = "Annotated segment objects (start_index, end_index, labels or telemetry_data)"
            if spec.requires_telemetry:
                description += " with nonempty telemetry_data rows"
    else:
        description = "Telemetry row objects or annotated segments"
        if spec.requires_telemetry:
            description += " with nonempty telemetry_data rows"
    description += " in a JSON list or a data list inside a JSON object."
    if spec.category == "training":
        description += " A single record per document is also supported."
    if spec.required_telemetry_fields:
        description += " Required telemetry columns: " + ", ".join(spec.required_telemetry_fields) + "."
    return description


def _segment_issue(segment: dict, spec: NodeKindSpec) -> Optional[str]:
    if spec.input_dataset_shape not in ("labeled_telemetry", "forecast_telemetry"):
        if not is_segment_record(segment):
            return "expected a segment with start_index, end_index, and labels or telemetry_data"
        for name in ("start_index", "end_index"):
            value = segment[name]
            if not (type(value) is int or (value is None and not spec.requires_telemetry)):
                return f"{name} must be an integer" + (" or null" if not spec.requires_telemetry else "")
    labels = segment.get("labels", None if spec.category == "training" else [])
    if not isinstance(labels, list) or any(type(label) not in (str, int) for label in labels):
        return "labels must be a list of label IDs"
    telemetry = segment.get("telemetry_data", [])
    if spec.input_dataset_shape == "forecast_telemetry":
        telemetry = segment.get("forecast_telemetry_data") or telemetry
    if not isinstance(telemetry, list) or any(not isinstance(row, dict) or not row for row in telemetry):
        return "telemetry_data must be a list of telemetry row objects"
    # The classifier takes a child's rows from the corresponding parent.
    child_range = spec.category == "training" and spec.input_dataset_shape == "segments" and segment.get("parent_id")
    if spec.requires_telemetry and not telemetry and not child_range:
        return "telemetry_data must contain telemetry rows"
    return None


def _document_issue(records: list[Any], spec: NodeKindSpec) -> Optional[str]:
    """Check rows using the same segment representation as the annotation loader."""
    for index, record in enumerate(records):
        if not isinstance(record, dict) or not record:
            return f"Row {index + 1}: expected a nonempty JSON object."

    segment_flags = [is_segment_record(record) for record in records]
    contains_segments = any(segment_flags)
    expects_segments = spec.input_dataset_shape != "records"
    if not expects_segments and contains_segments and not all(segment_flags):
        return "Mixed telemetry and annotated segment rows in the same document."
    if expects_segments or contains_segments:
        for index, record in enumerate(records):
            issue = _segment_issue(record, spec)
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

        if spec.input_dataset_shape == "complete_session":
            try:
                complete_session_data(payload)
            except ValueError as exc:
                issues[document_id] = str(exc)
                has_mismatch = True
            continue
        if spec.category == "training":
            records = training_records(payload)
        else:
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
        category="annotation" if required_structure in ("records", "segments") else "training",
        display="",
        description="",
        ui_route="",
        input_dataset_shape=required_structure,
        requires_telemetry=required_structure != "segments",
    )
    return check_input_dataset(store, key, spec).status == "compatible"


__all__ = [
    "DatasetCompatibility",
    "cache_key_matches_dataset_structure",
    "check_input_dataset",
    "complete_session_data",
    "input_requirements",
    "has_cached_data",
    "is_segment_record",
    "is_session_record",
    "payload_records",
    "training_records",
]
