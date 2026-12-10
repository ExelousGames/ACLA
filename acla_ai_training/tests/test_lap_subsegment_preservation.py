from contextlib import nullcontext
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd

from ui.segment_tabs import manual, shared
from ui.segment_tabs.components import manual_annotation_manager as manager


class _SessionState(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


def _segment(identity, start, end, parent_id=None):
    return shared.AnnotatedSegment(
        id=identity, labels=["MSP"], segment_length=end - start,
        start_index=start, end_index=end, parent_id=parent_id,
    )


def test_lap_reloads_annotations_with_detailed_children(monkeypatch):
    root = _segment("parent", 0, 4)
    child = _segment("child", 1, 2, root.id)
    streamlit = MagicMock()
    streamlit.session_state = _SessionState(
        current_annotations=[root],
        last_session_id="session",
        last_annotation_key="output",
    )
    streamlit.columns.return_value = [nullcontext(), nullcontext()]
    streamlit.spinner.return_value = nullcontext()
    streamlit.selectbox.return_value = "session"
    streamlit.slider.return_value = (0, 5)
    monkeypatch.setattr(manual, "st", streamlit)
    monkeypatch.setattr(manual, "get_available_sessions", lambda _key: ["session"])
    monkeypatch.setattr(manual, "load_session_data", lambda *_args: pd.DataFrame({"speed": [100] * 5}))
    monkeypatch.setattr(manual, "load_annotations", lambda *_args: [root, child])
    monkeypatch.setattr(shared, "get_store", lambda: MagicMock())
    monkeypatch.setattr(manual, "render_feature_visualization", lambda *_args: None)
    monkeypatch.setattr(manual, "render_manual_track_map", lambda *_args: None)
    monkeypatch.setattr(manual, "render_manual_annotation_manager", lambda *_args: None)
    monkeypatch.setattr(manual, "render_manual_lap_agent", lambda *_args: None)

    manual.render_manual_annotation("output", "input", ["session"])

    assert streamlit.session_state.current_annotations == [root, child]


def test_lap_editor_selects_roots_and_saves_existing_children(monkeypatch):
    root = _segment("parent", 0, 4)
    child = _segment("child", 1, 2, root.id)
    other_root = _segment("other", 4, 5)
    streamlit = MagicMock()
    streamlit.session_state = _SessionState(current_annotations=[root, child, other_root])
    streamlit.columns.side_effect = lambda spec: [nullcontext()] * (len(spec) if isinstance(spec, list) else spec)
    streamlit.selectbox.return_value = 0
    streamlit.number_input.side_effect = lambda _label, **kwargs: kwargs["value"]
    streamlit.multiselect.side_effect = lambda *_args, **kwargs: kwargs["default"]
    streamlit.button.side_effect = lambda *_args, **kwargs: kwargs.get("key") == "manual_submit_0"
    streamlit.toggle.return_value = False
    save = MagicMock()
    monkeypatch.setattr(manager, "st", streamlit)
    monkeypatch.setattr(manager, "save_annotations", save)
    monkeypatch.setattr(manager, "render_feature_calculator", lambda *_args: None)
    monkeypatch.setattr(manager, "render_classifier_probability_check", lambda *_args: None)
    monkeypatch.setattr(manager, "get_selected_opponent_interaction", lambda *_args, **_kwargs: None)

    manager.render_manual_annotation_manager(
        pd.DataFrame({"speed": [100] * 6}), ["speed"], "session", "output",
    )

    assert streamlit.selectbox.call_args.kwargs["options"] == ["Create New", 0, 2]
    saved_annotations = save.call_args.args[1]
    assert [ann.id for ann in saved_annotations] == ["parent", "child", "other"]
    assert saved_annotations[1] == child


def test_lap_auto_detect_creates_only_roots(monkeypatch):
    replaced = _segment("left", 0, 3)
    replaced_child = _segment("left-child", 1, 2, replaced.id)
    kept = _segment("right", 3, 6)
    kept_child = _segment("right-child", 4, 5, kept.id)
    df = pd.DataFrame({"speed": [100] * 7})
    child_detection = SimpleNamespace(label="MSP1")
    detection = SimpleNamespace(
        label="MSP", score=0.9, start_index=0, end_index=3,
        telemetry_data=df.iloc[:3].to_dict(orient="records"),
        subsegments=[child_detection],
    )
    monkeypatch.setitem(
        sys.modules, "app.ml.segment_classifier.service",
        SimpleNamespace(segment_classifier=SimpleNamespace(detect_segments=lambda _df: [detection])),
    )

    streamlit = MagicMock()
    streamlit.session_state = _SessionState(
        current_annotations=[replaced, replaced_child, kept, kept_child],
        run_auto_detect=True,
    )
    streamlit.columns.side_effect = lambda spec: [nullcontext()] * (len(spec) if isinstance(spec, list) else spec)
    streamlit.selectbox.return_value = "Create New"
    streamlit.number_input.side_effect = lambda label, **_kwargs: 0 if label == "Start Index" else 3
    streamlit.multiselect.return_value = []
    streamlit.button.return_value = False
    streamlit.toggle.return_value = False
    streamlit.spinner.return_value = nullcontext()
    save = MagicMock()
    monkeypatch.setattr(manager, "st", streamlit)
    monkeypatch.setattr(manager, "save_annotations", save)
    monkeypatch.setattr(manager, "render_feature_calculator", lambda *_args: None)
    monkeypatch.setattr(manager, "render_classifier_probability_check", lambda *_args: None)

    manager.render_manual_annotation_manager(df, ["speed"], "session", "output")

    saved_annotations = save.call_args.args[1]
    assert saved_annotations[:2] == [kept, kept_child]
    assert len(saved_annotations) == 3
    assert saved_annotations[2].parent_id is None
    assert saved_annotations[2].labels == ["MSP"]


def test_removing_replaced_root_keeps_other_roots_and_their_children():
    left = _segment("left", 0, 4)
    left_child = _segment("left-child", 1, 2, left.id)
    right = _segment("right", 4, 8)
    right_child = _segment("right-child", 5, 7, right.id)

    assert manager._remove_roots([left, left_child, right, right_child], {left.id}) == [
        right, right_child,
    ]
