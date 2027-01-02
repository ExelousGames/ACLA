"""Streamlit shell for the visual pipeline editor and its linked component pages."""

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
from segment_tabs.batch import render_batch_label_change, render_batch_classifier
from segment_tabs.batch_subsegment import render_batch_subseg
from segment_tabs.batch_lap import render_batch_lap
from segment_tabs.training_components import (
    TRAINING_ROUTES,
    TrainingComponentContext,
    get_training_component,
)
from segment_tabs.pipeline_view import close_panel, render_pipeline_view
from segment_tabs.components.workflow_connections import check_compatibility
from ui.custom_components.workflow import SHELL_CSS
from segment_tabs.pipeline_sidebar import render_pipeline_sidebar
from training.pipelines.manifest import node_kinds
from training.pipelines.manifest.models import annotation_paths_overlap
from training.pipelines.manifest.registry import list_pipelines, register_pipeline_locations
from training.pipelines.manifest.source_row_policy import IN_PLACE_SEGMENT_ROWS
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
    "batch_label_change": render_batch_label_change,
    "batch_classifier":   render_batch_classifier,
    "batch_subseg":       render_batch_subseg,
    "batch_lap":          render_batch_lap,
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
    requested_view = _query_param("view") or ""
    view = node_kinds.canonicalize(requested_view)
    if view not in _ALL_ROUTES:
        return
    if view != requested_view:
        if view == "batch_label_change":
            st.session_state["batch_label_action"] = requested_view
        st.query_params["view"] = view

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


def _check_input_on_open(store, node, key: str) -> bool:
    # A connection may predate its data. Scan once on entry, not on every widget change.
    signature = (node.id, node.kind, key)
    if st.session_state.get("checked_pipeline_input") == signature:
        return True
    try:
        check_compatibility(store, key, node)
    except ValueError as exc:
        st.error(str(exc))
        return False
    st.session_state["checked_pipeline_input"] = signature
    return True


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
            if input_key and not _check_input_on_open(get_store(), node, input_key):
                return

    component = get_training_component(route)
    component.open(TrainingComponentContext(node=node, input_key=input_key))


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

    # The editor opens these controls from its pipeline menu. Component
    # pages retain the regular Streamlit sidebar.
    route = _query_param("view") or st.session_state.get("active_view") or ""
    in_editor = node_kinds.canonicalize(route) not in _ALL_ROUTES
    manager = st.container(key="flow_manager") if in_editor else st.sidebar
    with manager:
        if in_editor and list_pipelines():
            st.button("Close", key="close_manager", on_click=close_panel, icon=":material/close:")
        pipeline = render_pipeline_sidebar(store)
        register_pipeline_locations(store)
        if not in_editor or not pipeline or st.session_state.get("workflow_panel") == "manager":
            st.divider()
            _render_dataset_backup_section(store)
            if st.button("Finish & Exit", help="Close the app"):
                st.success("Exiting...")
                time.sleep(0.5)
                os._exit(0)

    if pipeline is None:
        if in_editor:
            st.html(SHELL_CSS)
            st.html("<style>.st-key-flow_manager { max-width:440px; left:50%; transform:translateX(-50%) }</style>")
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
        st.session_state.pop("checked_pipeline_input", None)
        render_pipeline_view(pipeline, store)
        return

    # ── Back navigation in place of the old top radio ───────────────────
    st.title("Telemetry Annotation Pipeline")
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

    if active_node is not None and not active_node.source_ref:
        st.warning("Connect an input dataset on the canvas before opening this component.")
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
    copy = pipeline.input_copy(active_node) if active_node else None
    if not store.has_cached_data(session_key):
        if copy:
            st.warning(f"Run **Copy from source** on the Dataset Copy node **{copy.name or copy.id}** first.")
            return
        st.error(f"Input dataset `{session_key}` not found in the store. "
                 "It may have been deleted — re-pick the source.")
        return

    if active_node and not _check_input_on_open(store, active_node, session_key):
        return
    original_key = pipeline.effective_input_key(copy) if copy else None
    if not edits_input:
        output_path = store.dataset_path(annotation_key)
        if any(
            annotation_paths_overlap(output_path, store.dataset_path(key))
            for key in (session_key, original_key) if key
        ):
            st.error("Choose a different output location on the pipeline card. It overlaps the input dataset.")
            return
    if copy:
        st.session_state["annotation_source_edit"] = SourceEditContext(
            output_key=annotation_key,
            copy_key=session_key,
            row_policy=IN_PLACE_SEGMENT_ROWS if edits_input else node_kinds.get(active_node.kind).source_row_policy,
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
