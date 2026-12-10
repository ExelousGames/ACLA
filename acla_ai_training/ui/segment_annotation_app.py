"""Streamlit shell for the segment annotation + training pipeline.

The top-level navigation lives entirely in the Pipeline graph view: each
annotation node card has a *kind* dropdown and one Open button that
routes to the tab whose ``ui_route`` matches that kind. There is no
top-level view radio — opened pages render in place with a "← Back to
Pipeline" button to return.
"""

import torch

# Hack to fix Streamlit's file watcher crashing on torch.classes
try:
    if not hasattr(torch.classes, '__path__'):
        torch.classes.__path__ = []
except Exception:
    pass

import streamlit as st
st.set_page_config(page_title="Segment Annotation Pipeline", layout="wide")
import os
import sys
import time
from pathlib import Path


# ── Path bootstrap ────────────────────────────────────────────────────────
def _ensure_app_module_on_path() -> None:
    candidate = Path(__file__).resolve().parent
    for _ in range(3):
        if (candidate / "training").exists():
            path_str = candidate.as_posix()
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
            scripts_path = (candidate / "scripts")
            if scripts_path.exists():
                scripts_path_str = scripts_path.as_posix()
                if scripts_path_str not in sys.path:
                    sys.path.insert(0, scripts_path_str)
            return
        candidate = candidate.parent


_ensure_app_module_on_path()


# ── Imports (after path bootstrap) ────────────────────────────────────────
from segment_tabs.shared import (
    SourceEditContext, get_store, get_available_sessions,
)
from segment_tabs.manual import render_manual_annotation
from segment_tabs.detailed import render_detailed_labeling
from segment_tabs.batch import (
    render_batch_bulk_label, render_batch_rule_based, render_batch_classifier,
)
from segment_tabs.batch_subsegment import render_batch_subseg
from segment_tabs.batch_lap import render_batch_lap
from segment_tabs.parent_labels import render_parent_label_propagation
from segment_tabs.training_components import (
    TRAINING_ROUTES,
    TrainingComponentContext,
    get_training_component,
)
from segment_tabs.pipeline_view import render_pipeline_view
from segment_tabs.pipeline_sidebar import render_pipeline_sidebar
from training.pipelines.manifest import node_kinds
from training.pipelines.manifest.models import (
    annotation_paths_overlap,
    register_annotation_copies,
    register_annotation_outputs,
)
from training.pipelines.manifest.registry import list_pipelines, load as load_pipeline
from training.storage.backup import (
    create_telemetry_backup,
    list_telemetry_backups,
    restore_telemetry_backup,
)


# ── Route → renderer map ──────────────────────────────────────────────────
# Each annotation tab takes (annotation_key, session_key, available_sessions).
_SESSION_GATED_ROUTES = {
    "lap":                render_manual_annotation,
    "detailed":           render_detailed_labeling,
    "batch_bulk_label":   render_batch_bulk_label,
    "batch_rule_based":   render_batch_rule_based,
    "batch_classifier":   render_batch_classifier,
    "batch_subseg":       render_batch_subseg,
    "batch_lap":          render_batch_lap,
    "parent_labels":      render_parent_label_propagation,
}
_TRAINING_ROUTES = set(TRAINING_ROUTES)

_ALL_ROUTES = set(_SESSION_GATED_ROUTES) | _TRAINING_ROUTES
_ROUTE_QUERY_KEYS = ("view", "node")


def _query_param(name: str) -> str | None:
    value = st.query_params.get(name)
    if isinstance(value, list):
        return value[0] if value else None
    return value


def _clear_route_query() -> None:
    for key in _ROUTE_QUERY_KEYS:
        if key in st.query_params:
            del st.query_params[key]


def _go_back_to_pipeline() -> None:
    for k in (
        "active_view",
        "pipeline_routed_view",
        "pipeline_active_node_id",
        "pipeline_training_node",
    ):
        st.session_state.pop(k, None)
    _clear_route_query()


def _restore_route_from_query(pipeline) -> None:
    view = _query_param("view")
    if view not in _ALL_ROUTES:
        return

    node_id = _query_param("node")
    st.session_state["active_view"] = view

    if not node_id:
        if view in _TRAINING_ROUTES:
            st.session_state.pop("pipeline_training_node", None)
        return

    if view in _TRAINING_ROUTES:
        try:
            node = pipeline.training(node_id)
        except KeyError:
            _go_back_to_pipeline()
            st.warning("The linked training component no longer exists.")
            return
        st.session_state["pipeline_active_node_id"] = None
        st.session_state["pipeline_training_node"] = node.id
        st.session_state["pipeline_annotation_key"] = (
            pipeline.resolve_source_key(node.input_ref) or ""
        )
        return

    try:
        node = pipeline.annotation(node_id)
    except KeyError:
        _go_back_to_pipeline()
        st.warning("The linked annotation component no longer exists.")
        return

    node_view = node_kinds.get(node.kind).ui_route
    if node_view != view:
        view = node_view
        st.session_state["active_view"] = view
        st.query_params["view"] = view
    st.session_state["pipeline_active_node_id"] = node.id
    st.session_state["pipeline_annotation_key"] = (
        pipeline.effective_output_key(node) or ""
    )
    st.session_state["pipeline_session_key"] = (
        pipeline.effective_input_key(node) or ""
    )


def _open_training_component(pipeline, route: str) -> None:
    node_id = st.session_state.pop("pipeline_training_node", None)
    node = None
    input_key = None
    if node_id:
        try:
            node = pipeline.training(node_id)
        except KeyError:
            st.warning("The selected training component no longer exists.")
        else:
            input_key = pipeline.resolve_source_key(node.input_ref) or None

    component = get_training_component(route)
    component.open(TrainingComponentContext(node=node, input_key=input_key))


def _sync_pipeline_locations(store) -> None:
    pipelines = [load_pipeline(pipeline_id) for pipeline_id in list_pipelines()]
    with store.annotation_lock:
        for pipeline in pipelines:
            if pipeline is not None:
                register_annotation_outputs(pipeline, store)
        for pipeline in pipelines:
            if pipeline is not None:
                register_annotation_copies(pipeline, store)


def _format_backup_label(item: dict) -> str:
    size = item.get("size_mb")
    size_label = f"{size} MB" if size is not None else "unknown size"
    return f"{item.get('filename', 'unknown backup')} | {size_label}"


def _backup_preview_rows(store_info: dict) -> list[dict]:
    return [
        {
            "dataset": entry.get("cache_key"),
            "files": entry.get("document_count", 0),
            "size_mb": entry.get("size_mb", 0),
            "directory": entry.get("directory"),
            "updated_at": entry.get("updated_at"),
        }
        for entry in store_info.get("entries", [])
    ]


def _render_dataset_backup_section(store) -> None:
    with st.expander("Dataset backups", expanded=False):
        notice = st.session_state.pop("dataset_backup_notice", None)
        if notice:
            st.success(notice)

        try:
            store_info = store.get_cache_info()
            backup_info = list_telemetry_backups(store)
        except Exception as exc:
            st.error(f"Could not load backup status: {exc}")
            return

        st.caption(
            f"{store_info.get('entry_count', 0)} datasets | "
            f"{store_info.get('total_size_mb', 0)} MB"
        )
        st.caption(f"Source directory: `{store_info['store_directory']}`")
        st.caption(f"Backup directory: `{backup_info['backup_directory']}`")

        st.markdown("**This backup will save**")
        preview_rows = _backup_preview_rows(store_info)
        if preview_rows:
            st.dataframe(
                preview_rows,
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("No datasets found in the telemetry store.")

        if st.button("Create full dataset backup", width="stretch"):
            try:
                result = create_telemetry_backup(store)
                backup = result["backup"]
                manifest = result["manifest"]
                st.session_state["dataset_backup_notice"] = (
                    f"Created `{backup['filename']}` "
                    f"with {manifest['entry_count']} datasets."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Backup failed: {exc}")

        backups = backup_info["backups"]
        if not backups:
            st.info("No backups found yet.")
            return

        st.markdown("**Available backups**")
        st.dataframe(
            [
                {
                    "filename": backup["filename"],
                    "size_mb": backup["size_mb"],
                    "created_at": backup["created_at"],
                }
                for backup in backups[:10]
            ],
            hide_index=True,
            width="stretch",
        )

        selected = st.selectbox(
            "Restore backup",
            backups,
            format_func=_format_backup_label,
            key="dataset_backup_restore_choice",
        )
        confirmed = st.checkbox(
            "I understand restore replaces the current dataset store",
            key="dataset_backup_restore_confirmed",
        )
        if st.button(
            "Restore selected backup",
            type="secondary",
            width="stretch",
            disabled=not confirmed,
        ):
            try:
                result = restore_telemetry_backup(selected["filename"], store)
                notice = f"Restored `{result['restored_backup']['filename']}`."
                if result.get("safety_backup"):
                    notice += (
                        " Current data was saved first as "
                        f"`{result['safety_backup']['filename']}`."
                    )
                st.session_state["dataset_backup_notice"] = notice
                st.cache_data.clear()
                st.rerun()
            except Exception as exc:
                st.error(f"Restore failed: {exc}")


def main() -> None:
    store = get_store()

    # ── Sidebar: pipeline picker + git-style snapshot view ────────────
    with st.sidebar:
        if st.button("Finish & Exit", type="primary",
                     help="Close the app"):
            st.success("Exiting...")
            time.sleep(0.5)
            os._exit(0)
        st.markdown("---")
        pipeline = render_pipeline_sidebar(store)
        _sync_pipeline_locations(store)
        st.markdown("---")
        _render_dataset_backup_section(store)

    st.title("Telemetry Annotation Pipeline")

    if pipeline is None:
        st.info("👈 Create a pipeline in the sidebar to begin. "
                "Then add annotation/training components in the graph view.")
        return

    _restore_route_from_query(pipeline)
    st.session_state.pop("annotation_source_edit", None)

    # ── Resolve routing: a node may have asked us to switch tab ─────────
    routed = st.session_state.pop("pipeline_routed_view", None)
    if routed and routed in _ALL_ROUTES:
        st.session_state["active_view"] = routed

    active_view = st.session_state.get("active_view")
    if active_view not in _ALL_ROUTES:
        active_view = None

    # ── Default: pipeline graph view ────────────────────────────────────
    if active_view is None:
        render_pipeline_view(pipeline, store)
        return

    # ── Back navigation in place of the old top radio ───────────────────
    if st.button("← Back to Pipeline", key="back_to_pipeline"):
        _go_back_to_pipeline()
        st.rerun()

    # ── Resolve cache_keys to feed downstream tabs ──────────────────────
    annotation_key = st.session_state.get("pipeline_annotation_key")
    session_key = st.session_state.get("pipeline_session_key")
    active_node_id = st.session_state.get("pipeline_active_node_id")

    active_node = None
    if active_node_id:
        try:
            active_node = pipeline.annotation(active_node_id)
        except KeyError:
            active_node = None
    # ── Training components ─────────────────────────────────────────────
    if active_view in _TRAINING_ROUTES:
        _open_training_component(pipeline, active_view)
        return

    edits_input = active_node is not None and active_node.dataset_workflow == "in_place"
    # Resolve annotation keys from the current pipeline settings.
    if active_node is not None:
        annotation_key = pipeline.effective_output_key(active_node)
        session_key = pipeline.effective_input_key(active_node)
        st.session_state["pipeline_annotation_key"] = annotation_key
        st.session_state["pipeline_session_key"] = session_key

    if not annotation_key:
        if edits_input:
            st.warning("Choose an available input dataset on the pipeline card before opening this component.")
        else:
            st.warning("Configure the output dataset on the pipeline card before opening this component.")
        return

    if edits_input:
        if Path(annotation_key).is_absolute():
            st.warning("Choose a writable input dataset on the pipeline card. Direct source paths are read-only.")
            return
        st.info(f"Editing input dataset: **{annotation_key}**")
    else:
        st.info(f"Writing annotations to: **{annotation_key}**")

    # ── Session-data-gated tabs ─────────────────────────────────────────
    if not session_key:
        st.error("Pipeline node has no input dataset — pick a source from the Pipeline view.")
        return
    if not store.has_cached_data(session_key):
        if active_node is not None and active_node.dataset_workflow == "copy":
            st.warning(
                "This annotation reads from a private source copy, but that "
                "copy has not been created yet."
            )
            st.caption("Return to the Pipeline view and create the source copy there.")
            return
        st.error(f"Input dataset `{session_key}` not found in the store. "
                 "It may have been deleted — re-pick the source.")
        return

    copy_owner = pipeline.source_copy_owner(active_node) if active_node else None
    original_key = pipeline.resolve_source_key(copy_owner.source_ref) if copy_owner else None
    if not edits_input:
        output_path = store.dataset_path(annotation_key)
        if any(
            annotation_paths_overlap(output_path, store.dataset_path(key))
            for key in (session_key, original_key) if key
        ):
            st.error("Choose a different output location on the pipeline card. It overlaps the input dataset.")
            return
    if copy_owner is not None:
        st.session_state["annotation_source_edit"] = SourceEditContext(
            output_key=annotation_key,
            copy_key=session_key,
            row_policy=node_kinds.get(copy_owner.kind).source_row_policy,
        )

    if not edits_input:
        st.info(f"Reading input data from: `{session_key}`")

    available_sessions = get_available_sessions(session_key)
    if not available_sessions:
        st.warning("Input dataset has no sessions yet.")
        return

    renderer = _SESSION_GATED_ROUTES[active_view]
    renderer(annotation_key, session_key, available_sessions)


if __name__ == "__main__":
    main()
