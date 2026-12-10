import streamlit as st

from ._agent_annotation_shared import clear_agent_annotation_review_state
from .opponent_interaction import format_opponent_interaction_summary
from ..shared import get_display_labels


_MANAGER_STATE_PREFIXES = (
    "detailed_form_",
    "detailed_calc_feat_",
    "detailed_roc_smooth_",
    "sub_start_",
    "sub_end_",
    "sub_labels_",
    "sub_notes_",
)

_MANAGER_STATE_KEYS = (
    "manage_subsegment_selector",
    "detailed_interaction_focus_car",
    "detailed_opponent_interaction_target",
)


def clear_annotation_manager_state():
    """Clear session-specific controls owned by Manage Annotations."""
    for key in list(st.session_state.keys()):
        if key in _MANAGER_STATE_KEYS or key.startswith(_MANAGER_STATE_PREFIXES):
            st.session_state.pop(key, None)
    clear_agent_annotation_review_state()


def render_annotation_manager(
    df,
    session_id,
    selected_annotation_key,
    numeric_cols,
    root_indices,
):
    """Select a saved parent segment for sub-segment annotation."""
    st.markdown("---")
    st.subheader("Parent Segment")
    annotations = st.session_state.current_annotations
    if not root_indices:
        st.warning("No parent segments found. Use Lap Annotation to create segments first.")
        return None

    def format_func(index):
        ann = annotations[index]
        labels = ", ".join(get_display_labels(ann.labels))
        interaction = format_opponent_interaction_summary(
            getattr(ann, "opponent_interaction", None)
        )
        target_suffix = f" | Target: {interaction}" if interaction else ""
        return (
            f"#{index}: {labels} "
            f"(Start: {ann.start_index}, End: {ann.end_index})"
            f"{target_suffix}"
        )

    selected_option = st.selectbox(
        "Parent segment",
        options=root_indices,
        format_func=format_func,
        key="detailed_annotation_selector",
        on_change=clear_annotation_manager_state,
    )
    ann = annotations[selected_option]
    st.caption("Parent ranges and labels are edited in Lap Annotation.")
    position = root_indices.index(selected_option)
    if st.button("Next Parent ⏭️", disabled=position == len(root_indices) - 1):
        st.session_state.pending_detailed_selection = root_indices[position + 1]
        clear_annotation_manager_state()
        st.rerun()

    start, end = ann.start_index, ann.end_index
    if (
        start is None or end is None or start < 0 or start >= end
        or end > len(df) or len(ann.telemetry_data or []) != end - start
    ):
        st.warning("This parent segment has no complete telemetry range to annotate.")
        return None

    from .detailed_agent_annotation import render_agent_annotation
    render_agent_annotation(
        df, start, end, get_display_labels(ann.labels), session_id, selected_annotation_key,
    )

    from .detailed_feature_calculator import render_feature_calculator
    render_feature_calculator(df, start, end, numeric_cols, selected_option)

    return int(start), int(end)
