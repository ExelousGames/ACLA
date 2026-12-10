"""Annotation output configuration for the pipeline page."""

from pathlib import Path
from urllib.parse import quote

import streamlit as st

from training.pipelines.manifest.models import annotation_paths_overlap
from training.pipelines.manifest.registry import save as save_pipeline


def render_output_picker(pipeline, node, store, existing_keys):
    key = f"output_{pipeline.id}_{node.id}"
    suggested_key = f"manual_segment_annotations_{pipeline.id}__{node.id}"

    with st.popover("Configure output", width="stretch"):
        choices = ["Default folder", "Custom folder", "JSON file"]
        if existing_keys:
            choices.append("Existing dataset")
        output_key = node.output_key or suggested_key
        default_location = store.store_dir / quote(output_key, safe="")
        current_location = store.dataset_path(output_key)
        initial_choice = "Default folder"
        if store.is_file_dataset(output_key):
            initial_choice = "JSON file"
        elif node.output_path or node.output_dir:
            initial_choice = "Custom folder"
        selected = st.radio(
            "Output location", choices, index=choices.index(initial_choice), key=f"{key}_type",
        )
        output_path = None
        output_dir = None
        if selected == "Existing dataset":
            output_key = st.selectbox("Dataset", existing_keys, key=f"{key}_existing")
            location = store.dataset_path(output_key)
            output_path = str(location) if location != store.store_dir / quote(output_key, safe="") else None
        elif selected in {"Custom folder", "JSON file"}:
            value = st.text_input(
                "Folder path" if selected == "Custom folder" else "JSON file path",
                value=str(current_location) if (node.output_path or node.output_dir) else "",
                key=f"{key}_path",
                help="Use a path available to the training process.",
            ).strip()
            if not value:
                return
            location = Path(value).expanduser().resolve()
            if selected == "JSON file" and (location.suffix.lower() != ".json" or location.is_dir()):
                st.warning("Enter a path to a JSON file.")
                return
            if selected == "Custom folder" and (location.is_file() or (
                not location.is_dir() and location.suffix.lower() == ".json"
            )):
                st.warning("Enter a folder path.")
                return
            output_path = str(location)
        else:
            location = default_location

        if output_key == node.output_key and location == current_location:
            output_path, output_dir = node.output_path, node.output_dir
        source_key = (
            pipeline.resolve_source_key(node.source_ref)
            if pipeline.source_copy_owner(node) is node else pipeline.effective_input_key(node)
        )
        if source_key and annotation_paths_overlap(location, store.dataset_path(source_key)):
            st.warning("Choose an output location separate from the input dataset.")
            return

        if any(
            other.id != node.id and other.output_key
            and annotation_paths_overlap(location, store.dataset_path(other.output_key))
            for other in pipeline.annotations
        ):
            st.warning("Choose a distinct output location for this component.")
            return

        st.caption(f"Output location: `{location}`")
        if st.button("Save output", type="primary", key=f"{key}_save"):
            try:
                is_file = selected == "JSON file" or (
                    selected == "Existing dataset" and store.is_file_dataset(output_key)
                )
                directory = location.parent if is_file else location
                directory.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                st.error(f"Could not create the output location: {exc}")
                return
            if node.output_key != output_key:
                node.protection_reference = None
            node.output_key = output_key
            node.output_dir = output_dir
            node.output_path = output_path
            save_pipeline(pipeline)
            st.rerun()
