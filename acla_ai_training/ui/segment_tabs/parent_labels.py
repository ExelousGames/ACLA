import time

import streamlit as st

from .shared import (
    get_display_labels,
    load_session_segments,
    save_annotations,
)


def _parents_by_id(annotations):
    return {segment.id: segment for segment in annotations if segment.id}


def _missing_parent_labels(child, parents):
    parent = parents.get(getattr(child, "parent_id", None))
    if parent is None:
        return []

    child_labels = list(getattr(child, "labels", []) or [])
    child_label_set = set(child_labels)
    missing_labels = []
    for label in getattr(parent, "labels", []) or []:
        if label in child_label_set:
            continue
        missing_labels.append(label)
        child_label_set.add(label)
    return missing_labels


def _propagate_parent_labels(annotations):
    parents = _parents_by_id(annotations)
    children = [
        segment for segment in annotations
        if getattr(segment, "parent_id", None)
    ]
    missing_parent_refs = 0
    children_updated = 0
    labels_added = 0

    for child in children:
        if getattr(child, "parent_id", None) not in parents:
            missing_parent_refs += 1
            continue

        missing = _missing_parent_labels(child, parents)
        if not missing:
            continue

        child.labels = list(getattr(child, "labels", []) or []) + missing
        children_updated += 1
        labels_added += len(missing)

    return {
        "children": len(children),
        "missing_parent_refs": missing_parent_refs,
        "children_updated": children_updated,
        "labels_added": labels_added,
    }


def parent_label_summaries(dataset_key, available_sessions):
    summaries = {}
    for session_id in available_sessions:
        # Preview on a fresh load without saving changes.
        annotations = load_session_segments(dataset_key, session_id)
        if annotations:
            summaries[session_id] = {
                "session_id": session_id,
                "segments": len(annotations),
                **_propagate_parent_labels(annotations),
            }
    return summaries


def format_parent_session(summary):
    status = "OK" if summary["children_updated"] == 0 else "Needs update"
    return (
        f"{status} {summary['session_id']} | {summary['children_updated']} child "
        f"segment(s) need labels | {summary['segments']} segment(s)"
    )


def _format_labels(labels):
    display_labels = get_display_labels(list(labels or []))
    return ", ".join(display_labels) if display_labels else "(none)"


def _render_missing_label_examples(annotations):
    parents = _parents_by_id(annotations)
    rows = []
    for child in annotations:
        if not getattr(child, "parent_id", None):
            continue
        parent = parents.get(getattr(child, "parent_id", None))
        if parent is None:
            continue
        missing = _missing_parent_labels(child, parents)
        if not missing:
            continue
        rows.append({
            "child_id": getattr(child, "id", ""),
            "parent_id": getattr(child, "parent_id", ""),
            "range": f"{getattr(child, 'start_index', '')}-{getattr(child, 'end_index', '')}",
            "child_labels": _format_labels(getattr(child, "labels", [])),
            "parent_labels": _format_labels(getattr(parent, "labels", [])),
            "missing_labels": _format_labels(missing),
        })
        if len(rows) >= 25:
            break

    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")


def _apply_chunk(dataset_key, session_id):
    annotations = load_session_segments(dataset_key, session_id)
    summary = _propagate_parent_labels(annotations)
    if summary["children_updated"]:
        save_annotations(session_id, annotations, dataset_key, silent=True)
    return summary


def render_parent_label_propagation(dataset_key, session_id, annotations, summaries):
    st.caption("Append missing parent labels to direct child segments matched by parent_id.")

    needs_update = [
        summary for summary in summaries.values()
        if summary["children_updated"]
    ]
    missing_parent_refs = sum(
        summary["missing_parent_refs"] for summary in summaries.values()
    )

    metric_cols = st.columns(4)
    metric_cols[0].metric("Sessions", len(summaries))
    metric_cols[1].metric("Sessions needing updates", len(needs_update))
    metric_cols[2].metric(
        "Child segments needing labels",
        sum(summary["children_updated"] for summary in needs_update),
    )
    metric_cols[3].metric(
        "Parent labels to add",
        sum(summary["labels_added"] for summary in needs_update),
    )
    if missing_parent_refs:
        st.warning(
            f"{missing_parent_refs} child segment(s) reference a parent id "
            "that was not found in their session."
        )

    apply_all = st.button(
        "Apply to all sessions",
        key="parent_labels_apply_all",
        disabled=not needs_update,
    )

    selected_summary = summaries[session_id]
    st.caption(
        f"{session_id} has {selected_summary['children']} child segment(s), "
        f"{selected_summary['children_updated']} need parent labels."
    )
    _render_missing_label_examples(annotations)

    apply_selected = st.button(
        "Add parent labels to selected session",
        key="parent_labels_apply_selected",
        type="primary",
        disabled=selected_summary["children_updated"] == 0,
    )

    if apply_selected:
        summary = _apply_chunk(dataset_key, session_id)
        st.success(
            f"Added {summary['labels_added']} parent label(s) to "
            f"{summary['children_updated']} child segment(s)."
        )
        time.sleep(1)
        st.rerun()

    if apply_all:
        chunks_updated = 0
        children_updated = 0
        labels_added = 0
        for update_summary in needs_update:
            summary = _apply_chunk(dataset_key, update_summary["session_id"])
            if summary["children_updated"]:
                chunks_updated += 1
                children_updated += summary["children_updated"]
                labels_added += summary["labels_added"]

        st.success(
            f"Updated {chunks_updated} session(s): added {labels_added} parent "
            f"label(s) to {children_updated} child segment(s)."
        )
        time.sleep(1)
        st.rerun()
