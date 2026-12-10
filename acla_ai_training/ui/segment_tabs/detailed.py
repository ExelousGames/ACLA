from typing import Iterable

import pandas as pd
import streamlit as st

from .shared import (
    AnnotatedSegment,
    load_session_segments,
)
from .components.detailed_annotation_manager import (
    clear_annotation_manager_state,
    render_annotation_manager,
)


def _root_segment_indices(annotations: list[AnnotatedSegment]) -> list[int]:
    return [
        index
        for index, annotation in enumerate(annotations)
        if not getattr(annotation, "parent_id", None)
    ]


def _annotation_signature(annotation: AnnotatedSegment) -> tuple:
    return (
        getattr(annotation, "id", None),
        getattr(annotation, "parent_id", None),
        getattr(annotation, "start_index", None),
        getattr(annotation, "end_index", None),
        getattr(annotation, "segment_length", None),
        getattr(annotation, "chunk_index", None),
        tuple(getattr(annotation, "labels", []) or []),
        getattr(annotation, "notes", None),
        getattr(annotation, "opponent_interaction", None),
        len(getattr(annotation, "telemetry_data", None) or []),
    )


def _annotations_signature(annotations: list[AnnotatedSegment]) -> tuple:
    return tuple(_annotation_signature(annotation) for annotation in annotations)


def _resolve_loaded_annotation_selection(
    annotations: list[AnnotatedSegment],
    requested_selection: int | str | None,
) -> int | None:
    root_indices = _root_segment_indices(annotations)
    if not root_indices:
        return None

    if not isinstance(requested_selection, int):
        return root_indices[0]

    for root_index in root_indices:
        if root_index >= requested_selection:
            return root_index

    return root_indices[-1]


def _segments_to_positioned_dataframe(
    segments: Iterable[AnnotatedSegment],
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    max_position = -1

    for segment in segments:
        rows = getattr(segment, "telemetry_data", None) or []
        start = getattr(segment, "start_index", None)
        if not rows or start is None:
            continue

        frame = pd.DataFrame(rows)
        if frame.empty:
            continue
        frame.index = range(int(start), int(start) + len(frame))
        frames.append(frame)
        max_position = max(max_position, int(frame.index[-1]))

    if not frames:
        return pd.DataFrame()

    # Keep the first segment's values where segment ranges overlap.
    df = pd.concat(frames).sort_index(kind="stable")
    df = df[~df.index.duplicated(keep="first")]
    return df.reindex(range(max_position + 1))


def _annotation_index_limits(row_count: int) -> tuple[int, int]:
    """Return the start and exclusive-end limits for annotation ranges."""
    return 0, max(0, row_count)


def render_detailed_labeling(
    _annotation_key,
    dataset_key,
    available_sessions,
):
    """Refine saved parent segments in the selected input dataset."""
    st.subheader("Detailed Segment Annotation")
    st.caption(
        "Create and refine child sub-segments using telemetry saved with their parent segments."
    )
    if not available_sessions:
        st.warning("The input dataset is empty. Select a dataset with saved parent segments.")
        return

    top_cols = st.columns([1.5, 1, 1, 1, 1, 1])
    with top_cols[0]:
        if st.session_state.get("detailed_session_selector") not in available_sessions:
            st.session_state.detailed_session_selector = available_sessions[0]

        session_id = st.selectbox(
            "Session",
            options=available_sessions,
            key="detailed_session_selector",
        )

    current_annotations = load_session_segments(dataset_key, session_id)
    st.session_state.current_annotations = current_annotations
    root_indices = _root_segment_indices(current_annotations)
    if not root_indices:
        st.warning("This session has no parent segments.")
        return

    loaded_signature = (
        dataset_key,
        session_id,
        _annotations_signature(current_annotations),
    )
    data_reloaded = st.session_state.get("detailed_loaded_signature") != loaded_signature
    loaded_session = (dataset_key, session_id)
    session_changed = (
        st.session_state.get("detailed_loaded_session") != loaded_session
    )
    pending_selection = st.session_state.pop("pending_detailed_selection", None)
    if pending_selection is not None:
        requested_selection = pending_selection
    elif session_changed:
        requested_selection = None
    else:
        requested_selection = st.session_state.get("detailed_annotation_selector")
    resolved_selection = _resolve_loaded_annotation_selection(
        current_annotations,
        requested_selection,
    )
    if data_reloaded:
        clear_annotation_manager_state()
    if resolved_selection is not None:
        selection_changed = (
            st.session_state.get("detailed_annotation_selector") != resolved_selection
        )
        st.session_state.detailed_annotation_selector = resolved_selection
        if selection_changed and not data_reloaded:
            clear_annotation_manager_state()
    else:
        st.session_state.pop("detailed_annotation_selector", None)

    st.session_state.detailed_loaded_signature = loaded_signature
    st.session_state.detailed_loaded_session = loaded_session
    st.session_state.last_session_id = session_id
    st.session_state.last_annotation_key = dataset_key
    if data_reloaded:
        st.session_state.pop("detailed_last_focus_segment", None)
        st.session_state.pop("detailed_focus_segment_selector", None)

    # The selected parent's telemetry takes priority where parent ranges overlap.
    ordered_roots = [resolved_selection] + [i for i in root_indices if i != resolved_selection]
    df = _segments_to_positioned_dataframe(current_annotations[i] for i in ordered_roots)
    if df.empty:
        st.warning("Selected session has no saved parent telemetry to display.")
        return

    start_limit, end_limit = _annotation_index_limits(len(df))
    root_count = len(root_indices)
    child_count = max(0, len(current_annotations) - root_count)
    with top_cols[1]:
        st.metric("Parent segments", root_count)
    with top_cols[2]:
        st.metric("Sub-segments", child_count)
    with top_cols[3]:
        st.metric("Sessions", len(available_sessions))
    with top_cols[4]:
        st.metric("Start limit", start_limit)
    with top_cols[5]:
        st.metric("End limit", end_limit)

    st.write(
        f"Loaded {len(df)} telemetry positions from `{session_id}` "
        f"({root_count} root segments, {child_count} child segments)."
    )

    if "Static_track" in df.columns:
        track_names = df["Static_track"].dropna()
        if not track_names.empty:
            st.markdown(f"**Track:** {track_names.iloc[0]}")

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    default_cols = ["speed_kmh", "gas", "brake", "steer_angle"]

    viz_col, manager_col = st.columns([3, 1])

    with manager_col:
        annotation_range = render_annotation_manager(
            df,
            session_id,
            dataset_key,
            numeric_cols,
            root_indices,
        )

        from .components.detailed_subsegment_manager import render_subsegment_manager

        if annotation_range is not None:
            render_subsegment_manager(df, session_id, dataset_key)

    if annotation_range is None:
        viz_start_idx, viz_end_idx = start_limit, end_limit
    else:
        viz_start_idx, viz_end_idx = annotation_range

    with viz_col:
        viz_scroll = st.container(height=1200)

    with viz_scroll:
        from .components.detailed_feature_visualization import render_feature_visualization

        render_feature_visualization(
            df,
            viz_start_idx,
            viz_end_idx,
            session_id,
            numeric_cols,
            default_cols,
        )

        from .components.detailed_track_map import render_track_map

        render_track_map(df, viz_start_idx, viz_end_idx, session_id)

        from .components.detailed_list_view import render_list_view

        render_list_view(session_id, dataset_key)
