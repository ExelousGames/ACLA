"""Reusable annotation input structure check for the pipeline cards."""

from __future__ import annotations

from typing import Any

import streamlit as st

from training.pipelines.manifest.dataset_structure import check_input_dataset, input_requirements
from training.pipelines.manifest.node_kinds import NodeKindSpec


def render_input_compatibility(
    store: Any,
    key: str | None,
    spec: NodeKindSpec,
    *,
    key_prefix: str,
    source_key: str | None = None,
) -> None:
    st.markdown("**Input compatibility**")
    st.caption(f"Required structure for {spec.display}: {input_requirements(spec)}")

    if key and source_key and source_key != key:
        key = st.selectbox(
            "Dataset to check",
            [key, source_key],
            format_func=lambda dataset: (
                f"Private input: {dataset}" if dataset != source_key else f"Original source: {dataset}"
            ),
            key=f"input_compatibility_dataset_{key_prefix}",
        )
    else:
        st.caption(f"Dataset to check: `{key}`" if key else "Select an input dataset to check.")
    if not st.button(
        "Check input structure",
        key=f"input_compatibility_check_{key_prefix}",
        width="stretch",
        disabled=not key,
    ):
        return

    with st.spinner("Checking input dataset structure…"):
        result = check_input_dataset(store, key, spec)

    if result.status == "compatible":
        st.success(f"Input structure is compatible with {spec.display}.")
    elif result.status == "incompatible":
        st.error(f"Input structure is incompatible with {spec.display}.")
    else:
        st.warning("Input structure could not be checked.")
    st.caption(f"Checked {result.documents_checked:,} file(s).")
    if result.message:
        st.caption(result.message)
    if result.issues:
        st.dataframe(
            [{"Document": document, "Issue": issue} for document, issue in result.issues.items()],
            hide_index=True,
            width="stretch",
        )
