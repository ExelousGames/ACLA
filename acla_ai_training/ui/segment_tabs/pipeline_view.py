"""Visual workflow editor and native settings for the selected pipeline step."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Optional

import streamlit as st

from training.pipelines.manifest import node_kinds
from training.pipelines.manifest.annotation_safety import AnnotationCreationSafetyCheck
from training.pipelines.manifest.models import (
    AnnotationNode,
    DatasetCopyNode,
    DatasetNode,
    Pipeline,
    TrainingNode,
    annotation_paths_overlap,
)
from training.pipelines.manifest.dataset_structure import (
    has_cached_data,
    is_segment_record,
    payload_records,
)
from training.pipelines.manifest.registry import save as save_pipeline, slugify
from training.pipelines.manifest.migrate_labels import migrate_dataset_labels
from training.pipelines.manifest.protection import collect_protected_session_ids
from training.pipelines.manifest.segment_refresh import refresh_node_segments
from training.pipelines.manifest.source_copy import (
    CHUNK_ID_PATH,
    DICTIONARY_KEY_PATH,
    SOURCE_COPY_SUFFIX,
    count_source_edits,
    source_copy_key,
    sync_source_copy,
)
from training.pipelines.manifest.source_row_policy import TELEMETRY_SAMPLE_ROWS
from training.pipelines.training.config import TrainingPipelineConfig
from segment_tabs._training_runner import pid_alive, read_marker, render_card, spawn
from segment_tabs.components.data_preparation import preparation_steps
from segment_tabs.components.input_compatibility import render_input_compatibility
from segment_tabs.components.workflow_connections import check_writer_location, set_input, set_output_dataset
from segment_tabs.components.workflow_graph import build_graph, connect
from ui.custom_components.workflow import SHELL_CSS, canvas
from segment_tabs.output_picker import render_output_picker
from segment_tabs.shared import load_session_data


def close_panel() -> None:
    st.session_state.pop("workflow_panel", None)


def _save_input(
    pipeline: Pipeline, store: Any, node: AnnotationNode | DatasetCopyNode | TrainingNode,
    ref: str | None, widget_key: str,
) -> None:
    try:
        set_input(pipeline, store, node, ref)
        save_pipeline(pipeline)
    except (ValueError, OSError) as exc:
        st.toast(str(exc), icon="⚠️")
        st.session_state.pop(widget_key, None)
    st.rerun()


def _section(label: str):
    # Single-node settings open directly. Only the list needs accordions.
    if st.session_state.get("workflow_panel") == "list":
        return st.expander(label)
    return st.container()


def _card(html: str, kind_class: str = "") -> None:
    klass = f"pipe-card {kind_class}".strip()
    st.markdown(f'<div class="{klass}">{html}</div>', unsafe_allow_html=True)


def _route(view: str, *, annotation_key: Optional[str] = None,
           session_key: Optional[str] = None, training_node: Optional[str] = None,
           node_id: Optional[str] = None,
           pipeline_id: Optional[str] = None) -> None:
    st.session_state["pipeline_routed_view"] = view
    # Clear the active annotation node when routing to another view.
    st.session_state["pipeline_active_node_id"] = node_id
    st.session_state["pipeline_annotation_key"] = annotation_key or ""
    if session_key is not None:
        st.session_state["pipeline_session_key"] = session_key
    if training_node is not None:
        st.session_state["pipeline_training_node"] = training_node
    if pipeline_id:
        st.query_params["pipeline"] = pipeline_id
    st.query_params["view"] = view
    route_node = node_id or training_node
    if route_node:
        st.query_params["node"] = route_node
    elif "node" in st.query_params:
        del st.query_params["node"]
    st.rerun()


def _source_options(
    pipeline: Pipeline, store: Any, self_id: str,
    workspace_sources: list[str],
) -> list[str]:
    sibling_refs = [n.id for n in pipeline.dataset_nodes if n.id != self_id]
    shared = {dataset.output_key for dataset in pipeline.datasets}
    keys = [key for key in _output_dataset_options(store) if key not in shared]
    candidates = sibling_refs + workspace_sources + keys
    return list(dict.fromkeys(candidates))


def _output_dataset_options(store: Any) -> list[str]:
    try:
        return sorted(
            key for key in store.list_cache_keys()
            if not key.endswith((
                SOURCE_COPY_SUFFIX, f"{SOURCE_COPY_SUFFIX}__edits", f"{SOURCE_COPY_SUFFIX}__file_edits",
            ))
        )
    except Exception:
        return []


def _with_current_option(options: list[str], current: Optional[str]) -> list[str]:
    if current and current not in options:
        return [current] + options
    return options


def _select_index(options: list[str], current: Optional[str]) -> int:
    if current in options:
        return options.index(current)
    return 0


def _input_status(
    node: AnnotationNode | DatasetCopyNode, store: Any, source_key: Optional[str],
) -> tuple[str, str, str]:
    """Return (chip_html, detail_html, kind_class) for the input."""
    if not node.source_ref:
        return ('<span class="pipe-chip grey">no source</span>',
                "Pick a source below.", "empty")

    label = "Source" if isinstance(node, DatasetCopyNode) else "Input"
    source_line = f"{label}: <code>{node.source_ref}</code>"
    if source_key and source_key != node.source_ref:
        source_line += f" → <code>{source_key}</code>"
    if not source_key:
        return ('<span class="pipe-chip amber">source missing</span>',
                f"{source_line}<br/>"
                "The input dataset could not be resolved.",
                "behind")

    try:
        exists = store.has_cached_data(source_key)
        meta = store.get_cache_metadata(source_key) if exists else None
        n = meta.document_count if meta else 0
    except Exception:
        exists, n = False, 0

    if not exists:
        return ('<span class="pipe-chip amber">source empty</span>',
                f"{source_line}<br/>"
                "The input dataset is empty.",
                "empty")
    detail = f"{source_line} · {n:,} files"
    return '<span class="pipe-chip green">input ready</span>', detail, "has-data"


def _output_status(store: Any, output_key: str) -> tuple[str, int, str]:
    # The store resolves both default and custom dataset directories.
    try:
        if not store.has_cached_data(output_key):
            return ("⚪ empty", 0, "")
        meta = store.get_cache_metadata(output_key)
        n = meta.document_count if meta else 0
        ts = meta.updated_at[:19] if meta and meta.updated_at else ""
        return ("🟢 has data", n, ts)
    except Exception:
        return ("⚠️ unknown", 0, "")


def _type_label(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int) and not isinstance(value, bool):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, dict):
        return "dict"
    if isinstance(value, list):
        if not value:
            return "list[empty]"
        return f"list[{_type_label(value[0])}]"
    return type(value).__name__


def _structure_rows_from_record(record: Any, *, limit: int = 12) -> list[dict[str, str]]:
    if not isinstance(record, dict):
        return [{"field": "value", "type": _type_label(record)}]

    rows = [
        {"field": str(field), "type": _type_label(value)}
        for field, value in list(record.items())[:limit]
    ]
    extra = len(record) - limit
    if extra > 0:
        rows.append({"field": f"... {extra} more", "type": ""})

    telemetry = record.get("telemetry_data")
    if isinstance(telemetry, list) and telemetry and isinstance(telemetry[0], dict):
        sample = telemetry[0]
        for field, value in list(sample.items())[:limit]:
            rows.append({
                "field": f"telemetry_data[].{field}",
                "type": _type_label(value),
            })
        extra = len(sample) - limit
        if extra > 0:
            rows.append({"field": f"telemetry_data[] ... {extra} more", "type": ""})

    return rows


def _structure_rows_from_dictionary_payload(
    payload: dict[Any, Any],
    *,
    include_value_fields: bool = False,
    limit: int = 12,
) -> list[dict[str, str]]:
    rows = [{
        "field": "Dictionary key",
        "type": "unknown" if not payload else _type_label(next(iter(payload.keys()))),
        "path": DICTIONARY_KEY_PATH,
    }]
    if not include_value_fields or not payload:
        return rows

    first_value = next(iter(payload.values()))
    if isinstance(first_value, dict):
        rows.extend(_structure_rows_from_record(first_value, limit=limit))
    return rows


def _dataset_structure(
    store: Any,
    key: Optional[str],
    *,
    declared_rows: Optional[list[dict[str, str]]] = None,
    include_dictionary_value_fields: bool = False,
) -> dict[str, Any]:
    if not key:
        return {"status": "not configured", "summary": "", "rows": declared_rows or []}

    try:
        exists = store.has_cached_data(key)
    except Exception as exc:
        return {"status": f"unavailable: {exc}", "summary": "", "rows": []}

    if not exists:
        rows = declared_rows or []
        summary = "declared schema" if declared_rows else ""
        return {"status": "empty", "summary": summary, "rows": rows}

    try:
        document_ids = store.list_document_ids(key)
    except Exception as exc:
        return {"status": f"could not list files: {exc}", "summary": "", "rows": []}
    if not document_ids:
        return {"status": "empty", "summary": "", "rows": declared_rows or []}

    sample_id = document_ids[0]
    try:
        payload = store.get_document(key, sample_id)
    except Exception as exc:
        return {"status": f"could not read sample: {exc}", "summary": "", "rows": []}

    document_row = {
        "field": "Session / document ID",
        "type": "str",
        "path": CHUNK_ID_PATH,
    }
    if isinstance(payload, dict) and not isinstance(payload.get("data"), list):
        return {
            "status": "ready",
            "summary": f"dict[value] from `{sample_id}`",
            "rows": [document_row] + _structure_rows_from_dictionary_payload(
                payload,
                include_value_fields=include_dictionary_value_fields,
            ),
        }

    container, records = payload_records(payload)
    sample = next((record for record in records if record is not None), None)
    record_label = "segment" if is_segment_record(sample) else "row"
    summary = f"{container}[{record_label}] from `{sample_id}`"
    return {
        "status": "ready",
        "summary": summary,
        "rows": [document_row] + _structure_rows_from_record(sample),
    }


def _render_dataset_structure_panel(
    store: Any,
    label: str,
    key: Optional[str],
    *,
    declared_rows: Optional[list[dict[str, str]]] = None,
) -> None:
    st.markdown(f"**{label}**")
    if key:
        st.caption(f"`{key}`")
    info = _dataset_structure(store, key, declared_rows=declared_rows)
    status = info["status"]
    summary = info["summary"]
    st.caption(f"{status}" + (f" · {summary}" if summary else ""))
    rows = info["rows"]
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.info("No structure available yet.")


def _declared_output_rows(spec: node_kinds.NodeKindSpec) -> list[dict[str, str]]:
    return [
        {
            "field": field.field,
            "type": field.type,
        }
        for field in spec.output_fields
    ]


def _source_copy_summary(summary) -> str:
    return (
        f"Copied {summary.chunks_copied} file(s), "
        f"updated {summary.chunks_updated} file(s), "
        f"left {summary.chunks_skipped_unchanged} unchanged, "
        f"preserved {summary.rows_preserved} edited row(s)"
    )


def _render_maintenance_dropdown(
    pipeline: Pipeline,
    node: AnnotationNode,
    store: Any,
    *,
    refresh_disabled: bool,
    migrate_disabled: bool,
) -> None:
    with st.popover("Maintenance", width="stretch"):
        st.caption("Dataset maintenance")

        if st.button(
            "Refresh segments",
            key=f"refresh_segs_{node.id}",
            width="stretch",
            disabled=refresh_disabled,
            help=(
                "Re-slice telemetry_data on every saved segment from the "
                "current input. Run after data preparation refreshes existing "
                "source data to propagate new columns into saved segments."
            ),
        ):
            try:
                protected_session_ids = collect_protected_session_ids(store)
                input_key = pipeline.effective_input_key(node)
                summary = refresh_node_segments(
                    store,
                    node,
                    input_key=input_key,
                    protected_session_ids=protected_session_ids,
                )
            except ValueError as exc:
                st.error(f"Refresh failed: {exc}")
            else:
                st.toast(
                    f"Refreshed {summary.segments_refreshed} segment(s) "
                    f"across {summary.chunks_written} files and "
                    f"skipped {summary.chunks_skipped_protected} protected files.",
                    icon="✅",
                )
                if summary.missing_input_sessions:
                    st.warning(
                        "No input session for: "
                        + ", ".join(summary.missing_input_sessions)
                    )
            st.rerun()

        if st.button(
            "Migrate legacy labels",
            key=f"migrate_labels_{node.id}",
            width="stretch",
            disabled=migrate_disabled,
            help=(
                "Replace old annotation labels in this node's output "
                "dataset, including integer labels, MS→MSP/MSR, and "
                "defensive O sub-labels→OD."
            ),
        ):
            dataset_key = pipeline.effective_output_key(node)
            try:
                summary = migrate_dataset_labels(store, dataset_key or "")
            except ValueError as exc:
                st.error(f"Migration failed: {exc}")
            else:
                if summary.labels_replaced:
                    st.toast(
                        f"Migrated {summary.labels_replaced} label(s) "
                        f"across {summary.segments_updated} segment(s).",
                        icon="✅",
                    )
                else:
                    st.info("No legacy labels found in this output dataset.")
            st.rerun()


# ── Data preparation card ───────────────────────────────────────────────────
def _render_prepare_cache_status(
    store: Any, cfg: TrainingPipelineConfig, workspace: Path,
) -> dict[str, str]:
    datasets = (
        ("Raw sessions", cfg.session_data_cache_key),
        ("Cleaned sessions", cfg.processed_session_data_cache_key),
        ("Top laps", cfg.top_laps_cache_key),
        ("Enriched sessions", cfg.enriched_sessions_cache_key),
    )
    available = {}
    st.markdown("**Preparation datasets**")
    for label, key in datasets:
        source = str(workspace / key)
        try:
            meta = store.get_cache_metadata(source)
            if meta and meta.document_count:
                available[key] = source
                status = f"ready · {meta.document_count:,} files · updated {meta.updated_at[:19]}"
            else:
                status = "not populated"
        except (OSError, ValueError) as exc:
            status = f"unknown ({exc})"
        st.caption(f"{label}: `{key}` · {status}")
    return available


def _render_data_preparation_card(
    store: Any, cfg: TrainingPipelineConfig, *, workspace_key: str = "data_preparation_workspace",
    panel: str = "list",
) -> list[str]:
    steps = preparation_steps(cfg)
    running = any(
        marker and pid_alive(int(marker["pid"]))
        for marker in (read_marker(step.job) for step in steps)
    )
    default_workspace = store.store_dir.resolve()
    preference_key = f"{workspace_key}_path"
    value = st.text_input(
        "Workspace folder",
        value=st.session_state.get(preference_key, str(default_workspace)),
        key=workspace_key,
        disabled=running,
        help="Use a folder available to the training app. Under Docker, the training workspace is /app.",
    ).strip()

    workspace = None
    available = {}
    try:
        folder = Path(value).expanduser().resolve() if value else default_workspace
        if any(p.exists() and not p.is_dir() for p in (folder, *folder.parents)):
            raise ValueError("Choose a workspace folder.")
    except (OSError, RuntimeError, ValueError) as exc:
        st.warning(str(exc))
    else:
        workspace = folder
        st.session_state[preference_key] = str(workspace)
        available = _render_prepare_cache_status(store, cfg, workspace)

    available_cpus = os.cpu_count() or 1
    workers = st.number_input(
        "Workers",
        min_value=1,
        max_value=available_cpus,
        value=min(4, available_cpus),
        step=1,
        key="data_preparation_workers",
        disabled=running,
        help="Applies to Data Cleanup, Select Top Laps, and Add Expert Features. "
        "More workers process sessions in parallel and use more memory.",
    )
    for number, step in enumerate(steps, 1):
        if panel not in ("list", step.node_id):
            continue
        ready = workspace is not None and all(key in available for key in step.requires)

        def _start_form() -> None:
            if workspace is not None and not ready:
                st.caption("Complete the preceding steps first.")
            with st.form(f"{step.job}_form"):
                if st.form_submit_button(step.button, width="stretch", disabled=running or not ready):
                    cmd = [
                        sys.executable,
                        "-u",
                        "-m",
                        "training.pipelines.training.prepare_training_data",
                        "--stage", step.stage,
                        "--workers", str(workers),
                        "--workspace-directory", str(workspace),
                    ]
                    spawn(step.job, cmd)
                    st.rerun()

        title = step.name if step.stage == "all" else f"{number}. {step.name}"
        if panel != "list":
            title = "All 3 stages" if step.stage == "all" else f"Step {number} of 3"
        render_card(
            step.job,
            title=title,
            description=step.description,
            render_start_form=_start_form,
        )

    return list(available.values()) if workspace != default_workspace else []


def _render_input_picker(
    pipeline: Pipeline, node: AnnotationNode | DatasetCopyNode | TrainingNode, store: Any, workspace_sources: list[str],
) -> None:
    source_options = _source_options(pipeline, store, node.id, workspace_sources)
    source_placeholder = "— pick an input dataset —"
    custom_source = "Folder or JSON file on this machine"
    if isinstance(node, AnnotationNode) and node.shares_legacy_output:
        source_options = [n.id for n in pipeline.annotations if n.id != node.id]
    elif isinstance(node, AnnotationNode) and node.dataset_workflow == "in_place":
        source_options = [ref for ref in source_options if not Path(ref).is_absolute()]
    else:
        if not isinstance(node, TrainingNode):
            source_options = [key for key in source_options if key != node.output_key]
        source_options.append(custom_source)
    source_display_options = [source_placeholder] + _with_current_option(
        source_options, node.source_ref,
    )
    source_widget_key = f"tr_src_{node.id}" if isinstance(node, TrainingNode) else f"ann_src_{node.id}"
    if st.session_state.get(source_widget_key) not in {None, *source_display_options}:
        st.session_state.pop(source_widget_key, None)
    chosen_source = st.selectbox(
        "Input dataset",
        options=source_display_options,
        index=_select_index(source_display_options, node.source_ref),
        key=source_widget_key,
    )
    if chosen_source == custom_source:
        value = st.text_input("Input folder or JSON file path", key=f"ann_src_path_{node.id}").strip()
        new_source_ref = node.source_ref
        if st.button("Use input path", key=f"ann_save_source_path_{node.id}", disabled=not value):
            location = Path(value).expanduser().resolve()
            if location.is_dir() or (location.is_file() and location.suffix.lower() == ".json"):
                new_source_ref = str(location)
                st.session_state.pop(source_widget_key, None)
            else:
                st.error("Choose an existing folder or JSON file.")
    else:
        new_source_ref = None if chosen_source == source_placeholder else chosen_source
    if new_source_ref != node.source_ref:
        _save_input(pipeline, store, node, new_source_ref, source_widget_key)


def _delete_dataset_node(pipeline: Pipeline, node: AnnotationNode | DatasetCopyNode | DatasetNode, store: Any) -> None:
    for target in pipeline.nodes:
        if target.source_ref == node.id or (
            isinstance(node, (DatasetCopyNode, DatasetNode)) and target.source_ref == node.output_key
        ):
            set_input(pipeline, store, target, None)
    if isinstance(node, DatasetNode):
        for writer in pipeline.dataset_writers(node):
            set_output_dataset(pipeline, store, writer, None)
        pipeline.datasets.remove(node)
        store.register_path(node.output_key, None)
    elif isinstance(node, DatasetCopyNode):
        pipeline.copies.remove(node)
    else:
        pipeline.annotations.remove(node)
    save_pipeline(pipeline)
    close_panel()
    st.rerun()


def _render_dataset_card(pipeline: Pipeline, store: Any, node: DatasetNode | None = None) -> None:
    creating = node is None
    with _section("Add Dataset" if creating else node.name or node.id):
        if creating:
            name = st.text_input("Name", key="add_dataset_name", placeholder="e.g. Shared annotations").strip()
            node_id = slugify(name) if name else ""
            node = DatasetNode(id=node_id, name=name, output_key=f"dataset_{pipeline.id}__{node_id}")
        writers = pipeline.dataset_writers(node)
        st.caption("Connect annotation outputs to share this folder. Saving the same session updates the same file.")
        default = store.store_dir / node.output_key
        folder = st.text_input(
            "Dataset folder", value=node.directory or "", placeholder=str(default),
            key="add_dataset_folder" if creating else f"dataset_folder_{node.id}",
            help="Leave blank for the default folder. Changing folders does not move files.",
        ).strip()
        if st.button("Create Dataset node" if creating else "Save folder", type="primary", width="stretch",
                     key="create_dataset_node" if creating else f"save_dataset_{node.id}",
                     disabled=not node.id or (not creating and folder == (node.directory or ""))):
            if creating:
                if any(n.id == node.id for n in pipeline.nodes):
                    st.error(f"A node with id `{node.id}` already exists.")
                    return
                reserved = {node.id, f"{node.id}.output", node.output_key}
                if (node.id in _output_dataset_options(store)
                        or any(n.source_ref in reserved for n in pipeline.nodes)
                        or any(n.output_key in reserved for n in pipeline.dataset_nodes)):
                    st.error("Choose a different name. That node ID would hide an existing dataset.")
                    return
            try:
                location = Path(folder).expanduser().resolve() if folder else default.resolve()
                if not location.is_dir() and (location.exists() or location.suffix.lower() == ".json"):
                    raise ValueError("Choose a dataset folder.")
                if any(
                    other.output_key and other.output_key != node.output_key
                    and annotation_paths_overlap(location, store.dataset_path(other.output_key))
                    for other in pipeline.dataset_nodes
                ):
                    raise ValueError("Choose a folder separate from other datasets and private outputs.")
                for writer in writers:
                    check_writer_location(pipeline, store, writer, location)
                location.mkdir(parents=True, exist_ok=True)
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(str(exc))
                return
            node.directory = str(location) if folder else None
            if creating:
                pipeline.datasets.append(node)
            save_pipeline(pipeline)
            load_session_data.clear()
            st.session_state.pop("last_annotation_key", None)
            st.session_state.pop("batch_subseg_loaded_state_key", None)
            st.session_state.pop("last_rule_snapshot", None)
            st.session_state["workflow_panel"] = f"node:{node.id}"
            st.rerun()

        if creating:
            return
        status, files, _ = _output_status(store, node.output_key)
        st.caption(f"`{store.dataset_path(node.output_key)}` · {status} · {files:,} files")
        st.caption("Connected outputs: " + (", ".join(n.name or n.id for n in writers) or "None"))
        with st.expander("Dataset structure"):
            _render_dataset_structure_panel(store, "Dataset", node.output_key)
        if st.button("Remove Dataset node", key=f"del_dataset_{node.id}",
                     help="Disconnect all writers and readers. Keep the folder and its files."):
            _delete_dataset_node(pipeline, node, store)


def _render_copy_card(
    pipeline: Pipeline, node: DatasetCopyNode, store: Any, workspace_sources: list[str],
) -> None:
    source = pipeline.effective_input_key(node)
    key = node.output_key
    location = store.dataset_path(key)
    with _section(node.name or "Dataset Copy"):
        chip, detail, kind_class = _input_status(node, store, source)
        _card(f'<div class="sub">{chip}<br/>{detail}</div>', kind_class=kind_class)
        _render_input_picker(pipeline, node, store, workspace_sources)
        status, files, updated = _output_status(store, key)
        st.markdown("**Dataset copy**")
        st.caption(f"`{location}`")
        st.caption(f"{status} · {files:,} files" + (f" · updated {updated}" if updated else ""))
        count = count_source_edits(store, key)
        if count:
            st.caption(f"{count:,} edited source row(s)")
        with st.expander("Dataset structure"):
            _render_dataset_structure_panel(store, "Source", source)
            _render_dataset_structure_panel(store, "Copy", key)

        conflict = source and annotation_paths_overlap(location, store.dataset_path(source))
        if conflict:
            st.warning("Choose a source separate from the copy location.")
        run, delete = st.columns([4, 1])
        label = "Update from source" if files else "Copy from source"
        if run.button(label, key=f"source_copy_{node.id}", type="primary", width="stretch",
                      disabled=bool(conflict) or not has_cached_data(store, source)):
            try:
                summary = sync_source_copy(
                    store, source_key=source, copy_key=key,
                    output_key=node.legacy_output_key,
                    protection_reference=node.protection_reference,
                    row_policy=TELEMETRY_SAMPLE_ROWS if node.protection_reference else None,
                )
            except Exception as exc:
                st.error(f"Source copy failed: {exc}")
            else:
                load_session_data.clear()
                st.session_state.pop("last_annotation_key", None)
                st.session_state.pop("batch_subseg_loaded_state_key", None)
                st.toast(_source_copy_summary(summary), icon="✅")
                if summary.read_failures or summary.write_failures:
                    st.warning(
                        f"{len(summary.read_failures)} reads and "
                        f"{len(summary.write_failures)} writes failed."
                    )
                else:
                    st.rerun()
        if delete.button("🗑", key=f"del_copy_{node.id}", width="stretch",
                         help="Remove this copy node and its connections. Keep the saved dataset."):
            _delete_dataset_node(pipeline, node, store)


def _render_add_copy(pipeline: Pipeline, store: Any, workspace_sources: list[str]) -> None:
    with _section("Add Dataset Copy"):
        name = st.text_input("Name", key="add_copy_name", placeholder="e.g. Practice sessions").strip()
        placeholder = "Connect on canvas"
        options = _source_options(pipeline, store, "", workspace_sources)
        source = st.selectbox("Input dataset", [placeholder, *options], key="add_copy_source_select")
        if not st.button("Create Dataset Copy node", type="primary", key="create_copy_node",
                         width="stretch", disabled=not name):
            return
        node_id = slugify(name)
        if any(n.id == node_id for n in [*pipeline.dataset_nodes, *pipeline.trainings]):
            st.error(f"A node with id `{node_id}` already exists.")
            return
        if node_id in options or any(
            n.source_ref in (node_id, f"{node_id}.output") for n in pipeline.nodes
        ):
            st.error("Choose a different name. That node ID would hide an existing dataset.")
            return
        node = DatasetCopyNode(
            id=node_id, name=name, output_key=source_copy_key(f"{pipeline.id}__{node_id}"),
        )
        if source != placeholder:
            try:
                set_input(pipeline, store, node, source)
            except ValueError as exc:
                st.error(str(exc))
                return
        pipeline.copies.append(node)
        save_pipeline(pipeline)
        st.session_state["workflow_panel"] = f"node:{node.id}"
        st.rerun()


# ── Annotation card ──────────────────────────────────────────────────────────
def _render_annotation_card(
    pipeline: Pipeline, node: AnnotationNode, store: Any, workspace_sources: list[str],
) -> None:
    ann_specs = node_kinds.list_by_category("annotation")
    kind_choices = [s.kind for s in ann_specs]
    kind_labels = {s.kind: s.display for s in ann_specs}

    if node.kind not in kind_choices:
        st.warning(f"Annotation kind `{node.kind}` is no longer available.")
        return
    spec = node_kinds.get(node.kind)
    edits_input = spec.dataset_workflow == "in_place"
    copy = pipeline.input_copy(node)
    effective = pipeline.effective_input_key(node)
    effective_out = pipeline.effective_output_key(node)
    source_key = pipeline.effective_input_key(copy) if copy else effective
    structure_input_key = effective
    if copy and not has_cached_data(store, effective):
        structure_input_key = source_key

    chip, detail, kind_class = _input_status(node, store, effective)

    if edits_input:
        out_line = "<br/>Edits the input dataset in place."
    elif effective_out:
        out_label, out_n, out_ts = _output_status(store, effective_out)
        out_line = f'<br/>Writes output: <code>{effective_out}</code> · {out_label}'
        if node.output_path or node.output_dir or any(d.output_key == effective_out for d in pipeline.datasets):
            out_line += f'<br/><span class="meta">in <code>{store.dataset_path(effective_out)}</code></span>'
        if out_n:
            out_line += f' · {out_n:,} files'
        if out_ts:
            out_line += f' · updated {out_ts}'
    else:
        out_line = '<br/>Configure the output dataset on this card.'

    with _section(node.name or spec.display):
        _card(f'<div class="sub">{chip}<br/>{detail}{out_line}</div>', kind_class=kind_class)
        with st.expander("Dataset structure", expanded=False):
            render_input_compatibility(
                store, structure_input_key, spec, key_prefix=f"{pipeline.id}_{node.id}",
                source_key=source_key if copy else None,
            )
            struct_cols = st.columns(1 if edits_input else 2)
            with struct_cols[0]:
                _render_dataset_structure_panel(
                    store, "Input", structure_input_key,
                )
            if not edits_input:
                with struct_cols[1]:
                    _render_dataset_structure_panel(
                        store, "Output", effective_out, declared_rows=_declared_output_rows(spec),
                    )

        # ── Kind dropdown (no warning — change freely) ───────────────────
        new_kind = st.selectbox(
            "Kind", options=kind_choices, index=kind_choices.index(node.kind),
            format_func=lambda k: kind_labels[k],
            key=f"ann_kind_{node.id}",
        )
        if new_kind != node.kind:
            if (node.has_separate_output and node_kinds.get(new_kind).dataset_workflow == "in_place"
                    and any(d.output_key == node.output_key for d in pipeline.datasets)):
                set_output_dataset(pipeline, store, node, None)
            node.kind = new_kind
            save_pipeline(pipeline)
            st.rerun()

        _render_input_picker(pipeline, node, store, workspace_sources)
        if copy and not has_cached_data(store, effective):
            st.info(f"Run **Copy from source** on **{copy.name or copy.id}** to populate this input.")

        if node.has_separate_output:
            used_outputs = {n.output_key for n in pipeline.dataset_nodes if n.id != node.id}
            available_outputs = [
                key for key in _output_dataset_options(store) if key not in used_outputs and key != source_key
            ]
            render_output_picker(pipeline, node, store, available_outputs)

        # ── Action buttons ───────────────────────────────────────────────
        btn_cols = st.columns([1.5, 1, 0.5])

        conflict = not edits_input and bool(effective_out) and any(
            annotation_paths_overlap(store.dataset_path(key), store.dataset_path(effective_out))
            for key in (source_key, effective) if key
        )
        if conflict:
            st.warning("Choose an output location separate from the input dataset.")
        writable = not (edits_input and effective_out and Path(effective_out).is_absolute())
        if not writable:
            st.warning("Choose a writable input dataset. Direct source paths are read-only.")
        open_disabled = (
            not node.source_ref or conflict or not writable or not effective_out
            or not has_cached_data(store, effective)
        )

        with btn_cols[-3]:
            has_output_data = has_cached_data(store, effective_out)
            can_refresh = not edits_input and not node.shares_legacy_output and not conflict
            _render_maintenance_dropdown(
                pipeline,
                node,
                store,
                refresh_disabled=not (can_refresh and has_cached_data(store, effective) and has_output_data),
                migrate_disabled=not (writable and has_output_data),
            )
        with btn_cols[-2]:
            if st.button(f"Open", key=f"open_ann_{node.id}",
                         type="primary",
                         width="stretch", disabled=open_disabled):
                _route(spec.ui_route,
                       annotation_key=effective_out,
                       session_key=effective,
                       node_id=node.id,
                       pipeline_id=pipeline.id)
        with btn_cols[-1]:
            if st.button("🗑", key=f"del_ann_{node.id}",
                         width="stretch",
                         help="Delete this annotation node"):
                _delete_dataset_node(pipeline, node, store)


# ── Add annotation ───────────────────────────────────────────────────────────
def _render_add_annotation(pipeline: Pipeline, store: Any, workspace_sources: list[str]) -> None:
    with _section("Add annotation"):
        ann_specs = node_kinds.list_by_category("annotation")
        kind_choices = [s.kind for s in ann_specs]
        kind_labels = {s.kind: s.display for s in ann_specs}
        kind_placeholder = "— pick annotation component —"
        chosen_kind = st.selectbox(
            "Kind",
            options=[kind_placeholder] + kind_choices,
            format_func=lambda k: kind_labels.get(k, k),
            key="add_ann_kind",
        )
        if chosen_kind == kind_placeholder:
            chosen_kind = None
        name = st.text_input(
            "Name", value="", key="add_ann_name",
            placeholder="e.g. lap round 1",
            help="Display label for this node. Required, must be unique across "
                 "all nodes in this pipeline, and can't be changed after creation. "
                 "Also drives the node id (slugified).",
        )
        name_clean = name.strip()
        name_slug = slugify(name_clean) if name_clean else ""

        source_options = (
            _source_options(pipeline, store, "", workspace_sources) if chosen_kind else []
        )
        if chosen_kind and node_kinds.get(chosen_kind).dataset_workflow == "in_place":
            source_options = [ref for ref in source_options if not Path(ref).is_absolute()]
        placeholder = "Connect on canvas"
        display_options = [placeholder] + source_options
        if st.session_state.get("add_ann_source_select") not in {None, *display_options}:
            st.session_state.pop("add_ann_source_select", None)
        chosen_src = st.selectbox(
            "Input dataset", options=display_options,
            key="add_ann_source_select",
            help="Choose a dataset, a copy, or an annotation output.",
            disabled=not chosen_kind,
        )
        if chosen_kind and not source_options:
            st.caption("Select the Prepare data node or connect another annotation on the canvas.")

        source_ref = None if chosen_src == placeholder else chosen_src
        can_create = bool(name_clean and chosen_kind)
        if st.button("Create annotation node", type="primary",
                     key="create_annotation_node", width="stretch",
                     disabled=not can_create):
            if name_slug in _output_dataset_options(store):
                st.error("Choose a different name. That node ID would hide an existing dataset.")
                return
            node = AnnotationNode(
                id=name_slug,
                kind=chosen_kind,
                name=name_clean,
                source_ref=source_ref,
            )
            with st.status("Checking annotation node safety…", expanded=True) as status:
                result = AnnotationCreationSafetyCheck(pipeline, store).check(node, allow_disconnected=True)
                if not result.safe:
                    for error in result.errors:
                        st.error(error)
                    compatibility = result.input_compatibility
                    if compatibility is not None:
                        st.caption(f"Checked {compatibility.documents_checked:,} file(s).")
                        if compatibility.issues:
                            st.dataframe(
                                [{"Document": document, "Issue": issue}
                                 for document, issue in compatibility.issues.items()],
                                hide_index=True,
                                width="stretch",
                            )
                    status.update(label="Safety checks failed — node not created", state="error")
                    return
                status.update(label="Safety checks passed", state="complete")
            pipeline.annotations.append(node)
            save_pipeline(pipeline)
            close_panel()
            st.rerun()


# ── Training card / add ──────────────────────────────────────────────────────
def _delete_training_node(pipeline: Pipeline, node_id: str) -> None:
    pipeline.trainings = [n for n in pipeline.trainings if n.id != node_id]
    save_pipeline(pipeline)
    close_panel()
    st.rerun()


def _render_training_card(
    pipeline: Pipeline, node: TrainingNode, store: Any, workspace_sources: list[str] | None = None,
) -> None:
    try:
        spec = node_kinds.get(node.kind)
    except KeyError:
        display_name = node.name or node.id
        _card(
            f'<div class="title">⚠️ {display_name} '
            f'<span style="font-weight:400;color:#6e7781">· {node.id}</span></div>'
            f'<div class="sub">Saved kind: <code>{node.kind}</code></div>'
            f'<div class="meta">Input: <code>{node.input_ref or "—"}</code></div>',
            kind_class="behind",
        )
        st.warning(
            f"Training component kind `{node.kind}` is no longer registered, "
            "so this saved node cannot be configured. You can safely delete it."
        )
        if st.button(
            "🗑 Delete unsupported component",
            key=f"del_tr_{node.id}",
            width="stretch",
        ):
            _delete_training_node(pipeline, node.id)
        return

    input_key = pipeline.effective_input_key(node)
    st.caption(f"{spec.display} · {input_key or 'No input dataset'}")
    _render_input_picker(pipeline, node, store, workspace_sources or [])
    with st.expander("Dataset structure"):
        render_input_compatibility(store, input_key, spec, key_prefix=f"{pipeline.id}_{node.id}")
        _render_dataset_structure_panel(store, "Input", input_key)

    btn_cols = st.columns([3, 0.4])
    with btn_cols[0]:
        if st.button(f"Configure {spec.display}", key=f"open_tr_{node.id}",
                     width="stretch"):
            _route(spec.ui_route,
                   annotation_key=input_key or None,
                   training_node=node.id,
                   pipeline_id=pipeline.id)
    with btn_cols[1]:
        if st.button("🗑", key=f"del_tr_{node.id}",
                     width="stretch",
                     help="Delete this training node"):
            _delete_training_node(pipeline, node.id)


def _render_add_training(pipeline: Pipeline) -> None:
    with _section("Add training"):
        tr_specs = node_kinds.list_by_category("training")
        kind_choices = [s.kind for s in tr_specs]
        kind_labels = {s.kind: s.display for s in tr_specs}
        kind_placeholder = "— pick training component —"
        chosen_kind = st.selectbox(
            "Kind",
            options=[kind_placeholder] + kind_choices,
            format_func=lambda k: kind_labels.get(k, k),
            key="add_tr_kind",
        )
        if chosen_kind == kind_placeholder:
            chosen_kind = None
        name = st.text_input(
            "Name", value="", key="add_tr_name",
            placeholder="e.g. classifier round 1",
            help="Display label for this node. Required, must be unique across "
                 "all nodes in this pipeline, and can't be changed after creation. "
                 "Also drives the node id (slugified).",
        )
        name_clean = name.strip()
        name_slug = slugify(name_clean) if name_clean else ""

        if name_slug:
            st.caption(f"Node id will be: `{name_slug}`")

        if st.button("Create training node", type="primary",
                     width="stretch",
                     disabled=not (name_clean and chosen_kind)):
            existing = {n.id for n in pipeline.dataset_nodes} | {n.id for n in pipeline.trainings}
            if name_slug in existing:
                st.error(f"A node named `{name_clean}` (id `{name_slug}`) already exists.")
                return
            pipeline.trainings.append(TrainingNode(
                id=name_slug, kind=chosen_kind, name=name_clean, input_ref="",
            ))
            save_pipeline(pipeline)
            close_panel()
            st.rerun()


# ── Canvas and settings drawer ────────────────────────────────────────────────
def render_pipeline_view(pipeline: Pipeline, store: Any) -> None:
    state = st.session_state
    if state.get("workflow_id", pipeline.id) != pipeline.id:
        close_panel()
    state["workflow_id"] = pipeline.id

    workspace_key = f"data_preparation_workspace_{pipeline.id}"
    path_key = f"{workspace_key}_path"
    workspace = state.get(path_key, str(store.store_dir.resolve()))
    sources_key = f"{workspace_key}_sources"
    workspace_sources = state.get(sources_key, [])
    # Keep external sources available for rewiring after their last wire is removed.
    external = state.setdefault(f"workflow_paths_{pipeline.id}", set())
    external.update(
        n.source_ref for n in pipeline.nodes
        if n.source_ref and Path(n.source_ref).is_absolute()
    )
    sources = workspace_sources + _output_dataset_options(store) + sorted(external)
    graph = build_graph(pipeline, store, sources, workspace=Path(workspace))
    items = {item["id"]: item for item in graph}
    panel = state.get("workflow_panel")
    result = canvas(
        data={"id": pipeline.id, "created": pipeline.created_at, "nodes": graph, "panel": panel},
        key=f"flow_{pipeline.id}",
        on_action_change=lambda: None,
    )
    action = result.action
    if action and action["type"] == "connect":
        try:
            target = action["target"]
            connect(pipeline, store, graph, target, action["source"], writer=action.get("writer"))
            save_pipeline(pipeline)
        except (ValueError, OSError) as exc:
            st.toast(str(exc), icon="⚠️")
        else:
            # Unmount any input picker still showing the old connection.
            close_panel()
            st.rerun()
    elif action and action["type"] == "panel":
        state["workflow_panel"] = action["id"]
        st.rerun()

    st.html(SHELL_CSS)
    if panel != "manager":
        st.html("<style>.st-key-flow_manager { display:none }</style>")
    if not panel or panel == "manager":
        return

    # The node list also provides keyboard access to each setting and connection.
    with st.container(key="flow_tools"):
        heading, close = st.columns([4, 1])
        titles = {
            "dataset": "Add Dataset",
            "copy": "Add Dataset Copy",
            "annotation": "Add annotation", "training": "Add training",
        }
        heading.subheader(items[panel]["name"] if panel in items else titles.get(panel, "Node list"))
        close.button("Close", on_click=close_panel, key="close_tools")
        show_list = panel == "list"
        if show_list or items.get(panel, {}).get("kind") in ("preparation", "prepare"):
            with _section("Data preparation"):
                sources = _render_data_preparation_card(
                    store, TrainingPipelineConfig(), workspace_key=workspace_key, panel=panel,
                )
                if sources != workspace_sources or state.get(path_key, workspace) != workspace:
                    state[sources_key] = sources
                    st.rerun()
        if panel in items and panel.startswith("data:"):
            _render_dataset_structure_panel(store, "Source dataset", panel.removeprefix("data:"))
        for node in pipeline.datasets:
            if show_list or panel == f"node:{node.id}":
                _render_dataset_card(pipeline, store, node)
        for node in pipeline.copies:
            if show_list or panel == f"node:{node.id}":
                _render_copy_card(pipeline, node, store, workspace_sources)
        for node in pipeline.annotations:
            if show_list or panel == f"node:{node.id}":
                _render_annotation_card(pipeline, node, store, workspace_sources)
        for node in pipeline.trainings:
            key = f"node:{node.id}"
            if show_list or panel == key:
                with _section(items[key]["name"]):
                    _render_training_card(pipeline, node, store, workspace_sources)
        if show_list or panel == "dataset":
            _render_dataset_card(pipeline, store)
        if show_list or panel == "copy":
            _render_add_copy(pipeline, store, workspace_sources)
        if show_list or panel == "annotation":
            _render_add_annotation(pipeline, store, workspace_sources)
        if show_list or panel == "training":
            _render_add_training(pipeline)
