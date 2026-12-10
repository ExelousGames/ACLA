from streamlit.testing.v1 import AppTest

from training.storage import JsonTelemetryStore
from ui.segment_tabs import shared
from ui.segment_tabs.components import (
    detailed_agent_annotation,
    detailed_feature_calculator,
    detailed_feature_visualization,
    detailed_track_map,
)


def _open_detailed(monkeypatch, store):
    monkeypatch.setattr(shared, "get_store", lambda: store)
    # Isolate the annotation controls from unrelated visualization/discovery UI.
    monkeypatch.setattr(detailed_agent_annotation, "render_agent_annotation", lambda *_args: None)
    monkeypatch.setattr(detailed_feature_calculator, "render_feature_calculator", lambda *_args: None)
    monkeypatch.setattr(detailed_feature_visualization, "render_feature_visualization", lambda *_args: None)
    monkeypatch.setattr(detailed_track_map, "render_track_map", lambda *_args: None)
    sessions = store.list_document_ids("selected-input")
    return AppTest.from_string(
        'from ui.segment_tabs.detailed import render_detailed_labeling\n'
        f'render_detailed_labeling("old-output", "selected-input", {sessions!r})',
        default_timeout=20,
    ).run()


def test_detailed_reads_saved_parents_and_writes_children_to_the_selected_input(monkeypatch, tmp_path):
    store = JsonTelemetryStore(tmp_path / "store")
    parent = shared.AnnotatedSegment(
        id="parent", labels=["RM"], start_index=4, end_index=8,
        segment_length=4, chunk_index="saved-session",
        telemetry_data=[{"speed_kmh": i} for i in range(4, 8)],
    )
    child = shared.AnnotatedSegment(
        id="previous-child", parent_id=parent.id, labels=["RM7"],
        start_index=5, end_index=7, segment_length=2, chunk_index="saved-session",
        telemetry_data=[{"speed_kmh": 999}, {"speed_kmh": 999}],
    )
    # The earlier child has stale telemetry; the parent must supply new ranges.
    store.save_document("selected-input", "saved-session", [child.to_dict(), parent.to_dict()])
    store.save_document("old-output", "saved-session", [parent.to_dict()])

    app = _open_detailed(monkeypatch, store)
    assert not app.exception
    assert app.selectbox(key="detailed_session_selector").options == ["saved-session"]
    assert app.selectbox(key="detailed_annotation_selector").value == 1
    assert not any(button.label in {"Update Annotation", "Delete", "🗑️ Delete"} for button in app.button)

    app.number_input(key="sub_start_new").set_value(5).run()
    app.number_input(key="sub_end_new").set_value(7).run()
    app.multiselect(key="sub_labels_new").set_value(["RM7"]).run()
    next(button for button in app.button if button.label == "Save Sub-Segment").click().run()
    assert not app.exception

    existing_child, saved_parent, new_child = store.get_document("selected-input", "saved-session")
    assert existing_child == child.to_dict()
    assert saved_parent == parent.to_dict()
    assert new_child["parent_id"] == parent.id
    assert new_child["telemetry_data"] == parent.telemetry_data[1:3]
    assert store.get_document("old-output", "saved-session") == [parent.to_dict()]


def test_detailed_requires_sessions_in_the_selected_input(monkeypatch, tmp_path):
    store = JsonTelemetryStore(tmp_path / "store")
    store.save_document("old-output", "old-session", [{"speed_kmh": 200}])

    app = _open_detailed(monkeypatch, store)
    assert not app.exception
    assert any("input dataset is empty" in warning.value for warning in app.warning)
    assert not app.selectbox
    assert not store.has_cached_data("selected-input")


def test_detailed_does_not_offer_standalone_annotations_for_raw_telemetry(monkeypatch, tmp_path):
    store = JsonTelemetryStore(tmp_path / "store")
    store.save_document("selected-input", "saved-session", [{"speed_kmh": 200}])

    app = _open_detailed(monkeypatch, store)
    assert not app.exception
    assert any("no parent segments" in warning.value for warning in app.warning)
    assert not app.button
    assert store.get_document("selected-input", "saved-session") == [{"speed_kmh": 200}]
