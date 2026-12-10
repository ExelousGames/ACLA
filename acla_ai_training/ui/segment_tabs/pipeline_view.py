"""Pipeline graph view.

Four columns:

    Data Preparation → Annotation Components → Output Datasets → Model Components

Each annotation card owns:
- a **kind** dropdown (lap / detailed / batch_* / llm / …) that decides
  which tab the single Open button routes to;
- an input picker for a dataset or another annotation's output;
- the output dataset status;
- one Open button that routes to the tab whose ``ui_route`` matches the
  selected kind.

Plus "+ Add annotation" / "+ Add training" buttons at the bottom of
each column so the user can grow the pipeline incrementally.
"""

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
from training.pipelines.training.config import TrainingPipelineConfig
from segment_tabs._training_runner import pid_alive, read_marker, render_card, spawn
from segment_tabs.components.input_compatibility import render_input_compatibility
from segment_tabs.output_picker import render_output_picker
from segment_tabs.shared import load_session_data

_CARD_CSS = """
<style>
.pipe-col-header { font-weight: 600; font-size: 0.9rem;
  text-transform: uppercase; letter-spacing: 0.05em;
  color: #666; margin-bottom: 0.5rem; }
.pipe-card { border: 1px solid #d0d7de; border-radius: 8px;
  padding: 0.6rem 0.7rem; margin-bottom: 0.5rem; background: #fafbfc; }
.pipe-card.has-data  { border-left: 3px solid #2da44e; }
.pipe-card.empty     { border-left: 3px solid #d0d7de; }
.pipe-card.training  { border-left: 3px solid #0969da; }
.pipe-card.behind    { border-left: 3px solid #d29922; }
.pipe-card .title    { font-weight: 600; margin-bottom: 0.15rem; }
.pipe-card .sub      { font-size: 0.78rem; color: #57606a; word-break: break-all; }
.pipe-card .meta     { font-size: 0.72rem; color: #6e7781; margin-top: 0.2rem; }
.pipe-chip { display: inline-block; padding: 0.05rem 0.45rem;
  border-radius: 10px; font-size: 0.7rem; font-weight: 600; }
.pipe-chip.green  { background: #dafbe1; color: #1a7f37; }
.pipe-chip.grey   { background: #eaeef2; color: #57606a; }
.pipe-chip.amber  { background: #fff3d4; color: #9a6700; }
</style>
"""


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
    sibling_refs = [n.id for n in pipeline.annotations if n.id != self_id]
    candidates = sibling_refs + workspace_sources + _output_dataset_options(store)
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


def _annotation_input_status(
    node: AnnotationNode, store: Any, source_key: Optional[str], copy_key: Optional[str],
) -> tuple[str, str, str]:
    """Return (chip_html, detail_html, kind_class) for the input."""
    if not node.source_ref:
        return ('<span class="pipe-chip grey">no source</span>',
                "Pick a source below.", "empty")

    copies_source = node.dataset_workflow == "copy"
    label = "Source" if copies_source else "Input"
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
    if copies_source and copy_key:
        copy_status = "ready" if has_cached_data(store, copy_key) else "not copied yet"
        detail += f"<br/>Private input copy: <code>{copy_key}</code> · {copy_status}"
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


def _run_source_copy_update(
    pipeline: Pipeline,
    node: AnnotationNode,
    store: Any,
    row_policy,
) -> None:
    source_key = pipeline.resolve_source_key(node.source_ref)
    copy_key = source_copy_key(node.output_key) if node.output_key else None
    if not source_key or not copy_key:
        st.error("Source copy is not configured yet.")
        return
    try:
        summary = sync_source_copy(
            store,
            source_key=source_key,
            copy_key=copy_key,
            output_key=pipeline.effective_output_key(node),
            protection_reference=node.protection_reference,
            row_policy=row_policy,
        )
        load_session_data.clear()
    except Exception as exc:
        st.error(f"Source copy failed: {exc}")
        return
    st.toast(_source_copy_summary(summary), icon="✅")
    if summary.rows_preserved:
        st.info(f"Preserved {summary.rows_preserved} edited row(s).")
    if summary.read_failures or summary.write_failures:
        st.warning(
            "Some files could not be copied. "
            f"{len(summary.read_failures)} reads and {len(summary.write_failures)} writes failed."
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
) -> list[str]:
    steps = (
        (
            "prepare_data", "cleanup", "1. Data Cleanup",
            "Clean the workspace’s raw telemetry. Download it if needed.",
            "Start data cleanup", (),
        ),
        (
            "select_top_laps", "top_laps", "2. Select Top Laps",
            "Select the fastest valid lap for each game, track, car, and grip from the cleaned sessions.",
            "Select top laps", (cfg.processed_session_data_cache_key,),
        ),
        (
            "add_expert_features", "enrich", "3. Add Expert Features",
            "Use the selected top laps to add expert features to the cleaned telemetry for annotation.",
            "Add expert features", (cfg.processed_session_data_cache_key, cfg.top_laps_cache_key),
        ),
    )
    running = any(
        marker and pid_alive(int(marker["pid"]))
        for marker in (read_marker(step[0]) for step in steps)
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
    for job, stage, title, description, button, required_keys in steps:
        ready = workspace is not None and all(key in available for key in required_keys)

        def _start_form() -> None:
            if workspace is not None and not ready:
                st.caption("Complete the preceding steps first.")
            with st.form(f"{job}_form"):
                if st.form_submit_button(button, width="stretch", disabled=running or not ready):
                    cmd = [
                        sys.executable,
                        "-u",
                        "-m",
                        "training.pipelines.training.prepare_training_data",
                        "--stage", stage,
                        "--workers", str(workers),
                        "--workspace-directory", str(workspace),
                    ]
                    spawn(job, cmd)
                    st.rerun()

        render_card(
            job,
            title=title,
            description=description,
            render_start_form=_start_form,
        )

    return list(available.values()) if workspace != default_workspace else []


# ── Annotation card ──────────────────────────────────────────────────────────
def _render_annotation_card(
    pipeline: Pipeline, node: AnnotationNode, store: Any, workspace_sources: list[str],
) -> None:
    ann_specs = node_kinds.list_by_category("annotation")
    kind_choices = [s.kind for s in ann_specs]
    kind_labels = {s.kind: s.display for s in ann_specs}

    spec = node_kinds.get(node.kind)
    edits_input = spec.dataset_workflow == "in_place"
    copy_owner = pipeline.source_copy_owner(node)
    manages_copy = spec.dataset_workflow == "copy" and copy_owner is node
    copy_key = source_copy_key(copy_owner.output_key) if copy_owner and copy_owner.output_key else None
    effective = pipeline.effective_input_key(node)
    effective_out = pipeline.effective_output_key(node)
    source_key = pipeline.resolve_source_key((copy_owner or node).source_ref)
    structure_input_key = effective
    if copy_owner is node and not has_cached_data(store, effective):
        structure_input_key = source_key

    chip, detail, kind_class = _annotation_input_status(
        node, store, source_key if copy_owner else effective, copy_key,
    )

    if edits_input:
        out_line = "<br/>Edits the input dataset in place."
    elif effective_out:
        out_label, out_n, out_ts = _output_status(store, effective_out)
        out_line = f'<br/>Writes output: <code>{effective_out}</code> · {out_label}'
        if node.output_path or node.output_dir:
            out_line += f'<br/><span class="meta">in <code>{store.dataset_path(effective_out)}</code></span>'
        if out_n:
            out_line += f' · {out_n:,} files'
        if out_ts:
            out_line += f' · updated {out_ts}'
    else:
        out_line = '<br/>Configure the output dataset on this card.'

    display_name = node.name or spec.display

    with st.container(border=True):
        _card(
            f'<div class="title">✏️ {display_name} '
            f'<span style="font-weight:400;color:#6e7781">· {node.id}</span></div>'
            f'<div class="sub">{chip}<br/>{detail}{out_line}</div>',
            kind_class=kind_class,
        )

        with st.expander("Dataset structure", expanded=False):
            render_input_compatibility(
                store, structure_input_key, spec, key_prefix=f"{pipeline.id}_{node.id}",
                source_key=source_key if copy_owner is node else None,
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
        try:
            kind_idx = kind_choices.index(node.kind)
        except ValueError:
            kind_idx = 0
        new_kind = st.selectbox(
            "Kind", options=kind_choices, index=kind_idx,
            format_func=lambda k: kind_labels[k],
            key=f"ann_kind_{node.id}",
        )
        if new_kind != node.kind:
            node.kind = new_kind
            save_pipeline(pipeline)
            st.rerun()

        source_options = _source_options(pipeline, store, node.id, workspace_sources)
        source_placeholder = "— pick an input dataset —"
        custom_source = "Folder or JSON file on this machine"
        if node.shares_legacy_output:
            source_options = [n.id for n in pipeline.annotations if n.id != node.id]
        elif edits_input:
            source_options = [ref for ref in source_options if not Path(ref).is_absolute()]
        else:
            source_options = [key for key in source_options if key != node.output_key]
            source_options.append(custom_source)
        source_display_options = [source_placeholder] + _with_current_option(
            source_options, node.source_ref,
        )
        source_widget_key = f"ann_src_{node.id}"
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
            node.source_ref = new_source_ref
            node.protection_reference = None
            save_pipeline(pipeline)
            st.rerun()

        if not edits_input and not node.shares_legacy_output:
            used_outputs = {n.output_key for n in pipeline.annotations if n.id != node.id}
            available_outputs = [
                key for key in _output_dataset_options(store) if key not in used_outputs and key != source_key
            ]
            render_output_picker(pipeline, node, store, available_outputs)
        if manages_copy and copy_key:
            count = count_source_edits(store, copy_key)
            if count:
                st.caption(f"{count:,} edited source row(s)")

        # ── Action buttons ───────────────────────────────────────────────
        btn_cols = st.columns([1.2, 1, 1, 0.4] if manages_copy else [1, 1, 0.4])

        conflict = not edits_input and bool(effective_out) and any(
            annotation_paths_overlap(store.dataset_path(key), store.dataset_path(effective_out))
            for key in (source_key, effective) if key
        )
        if conflict:
            st.warning("Choose an output location separate from the input dataset.")
        writable = not (edits_input and effective_out and Path(effective_out).is_absolute())
        if not writable:
            st.warning("Choose a writable input dataset. Direct source paths are read-only.")
        open_disabled = conflict or not writable or not effective_out or not has_cached_data(store, effective)

        if manages_copy:
            with btn_cols[0]:
                source_ready = has_cached_data(store, source_key)
                copy_ready = has_cached_data(store, copy_key)
                label = "Update from source" if copy_ready else "Copy from source"
                if st.button(
                    label,
                    key=f"source_copy_{node.id}",
                    width="stretch",
                    disabled=conflict or not (node.output_key and source_ready),
                ):
                    _run_source_copy_update(
                        pipeline,
                        node,
                        store,
                        spec.source_row_policy,
                    )
                    st.rerun()
        with btn_cols[-3]:
            has_output_data = has_cached_data(store, effective_out)
            can_refresh = (manages_copy or spec.dataset_workflow == "separate") and not conflict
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
                pipeline.annotations = [n for n in pipeline.annotations if n.id != node.id]
                save_pipeline(pipeline)
                st.rerun()


# ── Add-annotation form (inline expander at the bottom of the column) ────────
def _render_add_annotation(pipeline: Pipeline, store: Any, workspace_sources: list[str]) -> None:
    with st.expander("➕ Add annotation component", expanded=False):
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
        placeholder = "— pick an input dataset —"
        display_options = [placeholder] + source_options
        if st.session_state.get("add_ann_source_select") not in {None, *display_options}:
            st.session_state.pop("add_ann_source_select", None)
        chosen_src = st.selectbox(
            "Input dataset", options=display_options,
            key="add_ann_source_select",
            help="Choose a dataset or another annotation's output.",
            disabled=not chosen_kind,
        )
        if chosen_kind and not source_options:
            st.caption(":warning: No datasets are available yet.")

        source_ref = None if chosen_src == placeholder else chosen_src
        can_create = bool(name_clean and chosen_kind and source_ref)
        if st.button("Create annotation node", type="primary",
                     key="create_annotation_node", width="stretch",
                     disabled=not can_create):
            node = AnnotationNode(
                id=name_slug,
                kind=chosen_kind,
                name=name_clean,
                source_ref=source_ref,
            )
            with st.status("Checking annotation node safety…", expanded=True) as status:
                result = AnnotationCreationSafetyCheck(pipeline, store).check(node)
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
            st.toast("Safety checks passed. Annotation node created.", icon="✅")
            st.rerun()


# ── Training card / add ──────────────────────────────────────────────────────
def _delete_training_node(pipeline: Pipeline, node_id: str) -> None:
    pipeline.trainings = [n for n in pipeline.trainings if n.id != node_id]
    save_pipeline(pipeline)
    st.rerun()


def _render_training_card(pipeline: Pipeline, node: TrainingNode, store: Any) -> None:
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

    input_key = pipeline.resolve_source_key(node.input_ref)
    display_name = node.name or spec.display
    _card(
        f'<div class="title">🏋️ {display_name} '
        f'<span style="font-weight:400;color:#6e7781">· {node.id}</span></div>'
        f'<div class="sub">in: <code>{node.input_ref}</code></div>'
        f'<div class="meta">resolves to: <code>{input_key or "—"}</code></div>',
        kind_class="training",
    )

    # Input picker — every annotation's output is a candidate.
    ann_refs = [n.id for n in pipeline.annotations]
    placeholder = "— pick an annotation —"
    display_options = [placeholder] + ann_refs
    try:
        default_idx = display_options.index(node.input_ref) if node.input_ref else 0
    except ValueError:
        display_options = [node.input_ref] + display_options
        default_idx = 0
    training_widget_key = f"tr_src_{node.id}"
    if st.session_state.get(training_widget_key) not in {None, *display_options}:
        st.session_state.pop(training_widget_key, None)
    new_ref = st.selectbox(
        "Input", options=display_options, index=default_idx,
        key=training_widget_key, label_visibility="collapsed",
    )
    if new_ref != placeholder and new_ref != node.input_ref:
        node.input_ref = new_ref
        save_pipeline(pipeline)
        st.rerun()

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
    with st.expander("➕ Add training component", expanded=False):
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
            existing = {n.id for n in pipeline.annotations} | {n.id for n in pipeline.trainings}
            if name_slug in existing:
                st.error(f"A node named `{name_clean}` (id `{name_slug}`) already exists.")
                return
            pipeline.trainings.append(TrainingNode(
                id=name_slug, kind=chosen_kind, name=name_clean, input_ref="",
            ))
            save_pipeline(pipeline)
            st.rerun()


# ── Top-level entrypoint ────────────────────────────────────────────────────
def render_pipeline_view(pipeline: Pipeline, store: Any) -> None:
    st.markdown(_CARD_CSS, unsafe_allow_html=True)
    st.subheader(f"Pipeline: `{pipeline.id}` · v{pipeline.version}")
    st.caption(
        f"Created {pipeline.created_at[:19]} · "
        f"{len(pipeline.annotations)} annotation · "
        f"{len(pipeline.trainings)} training nodes"
    )

    cfg = TrainingPipelineConfig()

    col_prepare, col_ann, col_out, col_tr = st.columns([1.2, 1.5, 1.2, 1.2])

    # ── Data preparation ────────────────────────────────────────────────
    with col_prepare:
        st.markdown('<div class="pipe-col-header">Data Preparation</div>',
                    unsafe_allow_html=True)
        workspace_sources = _render_data_preparation_card(
            store, cfg, workspace_key=f"data_preparation_workspace_{pipeline.id}",
        )

    # ── Annotation nodes ────────────────────────────────────────────────
    with col_ann:
        st.markdown('<div class="pipe-col-header">Annotation Components</div>',
                    unsafe_allow_html=True)
        for node in pipeline.annotations:
            _render_annotation_card(pipeline, node, store, workspace_sources)
        _render_add_annotation(pipeline, store, workspace_sources)

    # ── Output datasets (derived from annotation nodes) ─────────────────
    with col_out:
        st.markdown('<div class="pipe-col-header">Output Datasets</div>',
                    unsafe_allow_html=True)
        seen: dict[str, list[str]] = {}
        for node in pipeline.annotations:
            key = pipeline.effective_output_key(node)
            if not key:
                continue
            seen.setdefault(key, []).append(node.id)
        if not seen:
            st.caption("No annotation outputs yet.")
        for key, producers in seen.items():
            try:
                exists = store.has_cached_data(key)
                meta = store.get_cache_metadata(key) if exists else None
                n = meta.document_count if meta else 0
                ts = meta.updated_at[:19] if meta and meta.updated_at else "—"
            except Exception:
                exists, n, ts = False, 0, "—"
            chip = ('<span class="pipe-chip green">live</span>' if exists
                    else '<span class="pipe-chip grey">not written</span>')
            _card(
                f'<div class="title">📋 {chip}</div>'
                f'<div class="sub">{key}</div>'
                f'<div class="meta">written by: {", ".join(producers)}'
                + (f' · {n:,} files · updated {ts}' if exists else '')
                + '</div>',
                kind_class="has-data" if exists else "empty",
            )

    # ── Training nodes ──────────────────────────────────────────────────
    with col_tr:
        st.markdown('<div class="pipe-col-header">Model Components</div>',
                    unsafe_allow_html=True)
        for node in pipeline.trainings:
            _render_training_card(pipeline, node, store)
        _render_add_training(pipeline)
