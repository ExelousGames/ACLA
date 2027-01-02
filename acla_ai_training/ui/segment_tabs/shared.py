"""
Shared utilities for Segment Annotation App.
"""
from training.pipelines.manifest.source_copy import mark_source_edit
from training.pipelines.manifest.source_row_policy import SourceRowPolicy
from training.storage import _json_value

import torch
torch.classes.__path__ = []
import streamlit as st
import pandas as pd
import numpy as np
import asyncio
import json
import re
import sys
import os
import time
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict
import importlib

# Ensure app module is on path
def _ensure_app_module_on_path() -> None:
    candidate = Path(__file__).resolve().parent
    for _ in range(4): # adjusting for depth in ui/segment_tabs/
        if (candidate / "training").exists():
            path_str = candidate.as_posix()
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
            return
        candidate = candidate.parent

_ensure_app_module_on_path()

try:
    from training.storage import get_shared_telemetry_store
    from training.pipelines.training.config import TrainingPipelineConfig
    import app.shared.labels
    import app.shared.segment
    # Force reload to pick up model changes (e.g. new fields)
    importlib.reload(app.shared.labels)
    importlib.reload(app.shared.segment)
    from training.shared.labels import (
        LABEL_MAPPING, LABEL_NAME_TO_ID, LABEL_CATEGORIES, classifier_label_ids,
    )
    from app.shared.segment import AnnotatedSegment, SegmentFeatureCatalog
    from training.pipelines.inference.segment_updater import SegmentUpdater

except ImportError:
    # Fallback or error handling if needed, though mostly we expect this to work if running from root or with pythonpath setup
    pass



@dataclass
class GraphConfig:
    """Configuration for a single telemetry graph analysis."""
    description: str
    features: List[str] = field(default_factory=list)
    reference_lines: List[Dict[str, Any]] = field(default_factory=list)

GRAPH_CONFIGS = [
    GraphConfig(
        description="Difference in speed between driver and expert (Expert - Driver). Positive values indicate the driver is slower than the expert, negative values indicate faster.",
        features=[
            "speed_difference"
        ]
    ),
    GraphConfig(
        description="Comparison of throttle input (0-1) between Driver (Physics_gas) and Expert (expert_optimal_throttle).",
        features=["expert_optimal_throttle", "Physics_gas"]
    ),
    GraphConfig(
        description="Comparison of brake input (0-1) between Driver (Physics_brake) and Expert (expert_optimal_brake).",
        features=["expert_optimal_brake", "Physics_brake"]
    )
]



def get_display_labels(labels):
    """Convert label IDs or strings to display strings."""
    if not isinstance(labels, list):
        labels = [labels]
    
    display_labels = []
    for l in labels:
        key = str(l)
        if key in LABEL_MAPPING:
            display_labels.append(LABEL_MAPPING[key])
        else:
            display_labels.append(key)
    return display_labels

def _run_async(func, *args, **kwargs):
    """Execute an async function from a synchronous context."""
    try:
        return asyncio.run(func(*args, **kwargs))
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            return loop.run_until_complete(func(*args, **kwargs))
        finally:
            asyncio.set_event_loop(None)
            loop.close()

@st.cache_resource
def get_store():
    return get_shared_telemetry_store()


@dataclass(frozen=True)
class SourceEditContext:
    output_key: str
    copy_key: str
    row_policy: Optional[SourceRowPolicy]


def get_available_sessions(cache_key: str) -> List[str]:
    """Get list of available session IDs from the store."""
    store = get_store()
    try:
        return store.list_document_ids(cache_key)
    except Exception:
        return []

def _is_segment_list(payload) -> bool:
    """Recognize segment dictionaries in a session payload.

    Segment dicts always carry ``start_index``/``end_index`` plus either
    ``labels`` or a nested ``telemetry_data`` list — telemetry rows don't.
    """
    if not isinstance(payload, list) or not payload:
        return False
    head = payload[0]
    if not isinstance(head, dict):
        return False
    return (
        "start_index" in head and "end_index" in head
        and ("labels" in head or "telemetry_data" in head)
    )


def _session_payload(document):
    if isinstance(document, dict) and isinstance(document.get("data"), list):
        return document["data"]
    return document


def load_session_segments(cache_key: str, session_id: str) -> List[AnnotatedSegment]:
    """Load one session's segments from an annotation dataset."""
    store = get_store()
    try:
        document = store.get_document(cache_key, session_id)
    except Exception:
        return []

    payload = _session_payload(document)
    if not _is_segment_list(payload):
        return []

    segments = [AnnotatedSegment.from_dict(d) for d in payload]
    for segment in segments:
        segment.labels = classifier_label_ids(segment.labels)
        if segment.chunk_index is None:
            segment.chunk_index = session_id
    return segments


def _segments_to_telemetry_df(segments: list) -> pd.DataFrame:
    """Rebuild telemetry rows from segment ``telemetry_data``.

    Segment ranges are stored as original iloc positions. Preserve those
    positions in the dataframe shape so downstream tools can slice with
    ``start_index``/``end_index`` the same way they do on raw sessions.
    """
    ordered = sorted(
        segments,
        key=lambda s: (
            s.get("start_index") if isinstance(s.get("start_index"), int) else 0
        ),
    )
    frames = []
    max_position = 0
    for seg in ordered:
        rows = seg.get("telemetry_data") or []
        start = seg.get("start_index")
        end = seg.get("end_index")
        if end is not None:
            max_position = max(max_position, int(end))
        if not rows or start is None:
            continue
        frame = pd.DataFrame(rows)
        if frame.empty:
            continue
        frame.index = range(int(start), int(start) + len(frame))
        frames.append(frame)
        max_position = max(max_position, int(start) + len(frame))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return df.reindex(range(max_position + 1))


@st.cache_data(max_entries=1, show_spinner=False)
def load_session_data(cache_key: str, session_id: str) -> pd.DataFrame:
    """Load a specific session of data from the telemetry store.

    Handles both shapes a session payload can take:
      * raw telemetry — ``list[row_dict]``;
      * annotation output — ``list[segment_dict]`` with per-segment
        ``telemetry_data``. The latter is unrolled into a flat telemetry
        frame so views that expect telemetry rows (Detailed Annotation,
        rule-based, etc.) work uniformly regardless of whether they read
        from a telemetry dataset or from another annotation's output.
    """
    store = get_store()
    try:
        document = store.get_document(cache_key, session_id)
    except Exception as e:
        print(f"Error loading session {session_id}: {e}")
        return pd.DataFrame()

    if document is None:
        return pd.DataFrame()

    payload = _session_payload(document)
    if isinstance(payload, list):
        if _is_segment_list(payload):
            return _segments_to_telemetry_df(payload)
        return pd.DataFrame(payload)
    if isinstance(payload, dict):
        try:
            return pd.DataFrame(payload)
        except ValueError:
            return pd.DataFrame([payload])
    return pd.DataFrame()

def load_annotations(session_id: str, annotation_key: str) -> List[AnnotatedSegment]:
    """Load annotations for a specific session."""
    store = get_store()
    payload = _session_payload(store.get_document(annotation_key, session_id))
    raw_data = payload if isinstance(payload, list) else []

    segments = [AnnotatedSegment.from_dict(d) for d in raw_data]
    # Ensure chunk_index is set for loaded segments
    for s in segments:
        s.labels = classifier_label_ids(s.labels)
        if s.chunk_index is None:
            s.chunk_index = session_id
    return segments

def build_segment(
    df,
    *,
    start: int,
    end: int,
    label_ids: List[str],
    notes: Optional[str] = None,
    parent_id: Optional[str] = None,
    chunk_index: Optional[Any] = None,
    id: Optional[str] = None,
    opponent_interaction: Optional[Dict[str, Any]] = None,
) -> AnnotatedSegment:
    """Single construction point for ``AnnotatedSegment``.

    Slices ``df.iloc[start:end]`` into ``telemetry_data`` so every save
    path embeds the rows the segment refers to — downstream nodes that
    consume an annotation's output (children flow, training datasets)
    can recover the underlying telemetry without re-resolving the
    parent's input.

    ``end`` is exclusive (matches ``df.iloc`` semantics).
    """
    s = max(0, int(start))
    e = min(len(df), int(end)) if df is not None else int(end)
    rows: List[Dict[str, Any]] = []
    if df is not None and not getattr(df, "empty", False) and s < e:
        segment_df = df.iloc[s:e]
        rows = segment_df.to_dict(orient="records")
    return AnnotatedSegment(
        id=id or str(uuid.uuid4()),
        labels=classifier_label_ids(label_ids),
        segment_length=len(rows) if rows else max(0, int(end) - int(start)),
        start_index=int(start),
        end_index=int(end),
        notes=notes,
        parent_id=parent_id,
        chunk_index=chunk_index,
        telemetry_data=rows,
        opponent_interaction=opponent_interaction,
    )


def save_annotations(session_id: str, annotations: List[AnnotatedSegment], annotation_key: str, silent: bool = False):
    """Save annotations to the telemetry store and mark edited source rows."""
    store = get_store()
    data_to_save = [a.to_dict() for a in annotations]
    for segment in data_to_save:
        segment["labels"] = classifier_label_ids(segment["labels"])

    context = st.session_state.get("annotation_source_edit")
    if isinstance(context, SourceEditContext) and context.output_key == annotation_key:
        with store.annotation_lock:
            previous = store.get_document(annotation_key, session_id)
            if previous is None and context.row_policy and context.row_policy.uses_source_baseline:
                before = [segment.to_dict() for segment in load_session_segments(context.copy_key, session_id)]
            else:
                before = _session_payload(previous) if previous is not None else []
            mark_source_edit(
                store, context.copy_key, session_id, before=before, after=_json_value(data_to_save),
                row_policy=context.row_policy,
            )
            # An empty in-place edit must remain distinguishable from a copy that hasn't run.
            _write_annotations(store, annotation_key, session_id, data_to_save,
                               keep_empty=annotation_key == context.copy_key)
    else:
        _write_annotations(store, annotation_key, session_id, data_to_save)

    if not silent:
        if data_to_save:
            st.success(f"Saved {len(annotations)} annotations to {annotation_key} (session {session_id})")
        else:
            st.success(f"All annotations deleted for session {session_id}.")


def _write_annotations(store, annotation_key, session_id, data, *, keep_empty=False) -> None:
    if data or keep_empty:
        if not store.save_document(annotation_key, session_id, data):
            raise OSError(f"Could not save annotations for {session_id!r}")
    elif not store.delete_document(annotation_key, session_id):
        if store.get_document(annotation_key, session_id) is not None:
            raise OSError(f"Could not delete annotations for {session_id!r}")
    load_session_data.clear(annotation_key, session_id)
