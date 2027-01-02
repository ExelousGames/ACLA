import json
from importlib import import_module
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from training.pipelines.manifest import registry
from training.pipelines.manifest.annotation_safety import AnnotationCreationSafetyCheck
from training.pipelines.manifest.models import (
    MODE_COWORKER,
    MODE_SECONDARY_WORKER,
    MODE_SOURCE,
    AnnotationNode,
    Pipeline,
)
from training.pipelines.manifest.source_copy import source_copy_key
from training.shared.labels import LABEL_MAPPING
from training.storage import JsonTelemetryStore


def _segment():
    return {
        "id": "parent",
        "labels": ["MSP"],
        "start_index": 0,
        "end_index": 1,
        "segment_length": 1,
        "telemetry_data": [{"speed": 100}],
    }


@pytest.fixture
def annotation_app(monkeypatch, tmp_path):
    ui = Path(__file__).resolve().parents[1] / "ui"
    monkeypatch.syspath_prepend(str(ui))
    from segment_tabs import detailed, manual, shared

    store = JsonTelemetryStore(tmp_path / "store")
    monkeypatch.setattr(registry, "_STORAGE_ROOT", tmp_path / "pipelines")
    monkeypatch.setattr(shared, "get_store", lambda: store)
    shared.load_session_data.clear()
    calls = []

    def capture_route(annotation_key, session_key, available_sessions):
        calls.append((
            annotation_key,
            session_key,
            list(available_sessions),
            st.session_state.get("annotation_source_edit"),
        ))

    monkeypatch.setattr(detailed, "render_detailed_labeling", capture_route)
    monkeypatch.setattr(manual, "render_manual_annotation", capture_route)

    def make_app(pipeline):
        registry.save(pipeline)
        app = AppTest.from_file(str(ui / "segment_annotation_app.py"), default_timeout=20)
        app.session_state["workflow_panel"] = "list"
        app.query_params["pipeline"] = pipeline.id
        return app

    return store, calls, make_app


@pytest.mark.parametrize("mode", [MODE_SOURCE, MODE_COWORKER, MODE_SECONDARY_WORKER])
@pytest.mark.parametrize("direct_link", [False, True])
def test_detailed_opens_its_selected_input(annotation_app, mode, direct_link):
    store, calls, make_app = annotation_app
    lap = AnnotationNode(id="lap", kind="lap", source_ref="missing", output_key="laps")
    detail = AnnotationNode(
        id="detail", kind="detailed", mode=mode,
        source_ref="segments" if mode == MODE_SOURCE else "lap",
        output_key="details",
    )
    pipeline = Pipeline(id="selected_input", annotations=[lap, detail])
    input_key = "segments" if mode == MODE_SOURCE else "laps"
    store.save_document(input_key, "input-session", [_segment()])
    store.save_document("details", "former-output-session", [_segment()])
    store.save_document(source_copy_key("details"), "copy-session", [_segment()])

    app = make_app(pipeline)
    manifest = pipeline.to_dict()
    manifest["annotations"][1]["mode"] = mode
    registry._path(pipeline.id).write_text(json.dumps(manifest))
    if direct_link:
        app.query_params.update(view="detailed", node="detail")
        app.run()
    else:
        app.run()
        assert not app.exception
        assert not app.button(key="open_ann_detail").disabled
        assert all(not (widget.key or "").endswith("_detail_type") for widget in app.radio)
        assert all(button.key != "source_copy_detail" for button in app.button)
        app.button(key="open_ann_detail").click().run()

    assert not app.exception
    assert not app.error
    assert calls
    assert calls[-1] == (input_key, input_key, ["input-session"], None)
    assert app.session_state["pipeline_annotation_key"] == input_key
    assert app.session_state["pipeline_session_key"] == input_key
    assert registry.load(pipeline.id).to_dict() == pipeline.to_dict()


def test_detailed_requires_input_even_with_populated_former_output(annotation_app):
    store, calls, make_app = annotation_app
    lap = AnnotationNode(id="lap", kind="lap", source_ref="raw", output_key="laps")
    detail = AnnotationNode(id="detail", kind="detailed", source_ref="empty", output_key="details")
    pipeline = Pipeline(id="empty_input", annotations=[lap, detail])
    store.save_document("raw", "input-session", [{"speed": 100}])
    store.save_document(source_copy_key("laps"), "input-session", [{"speed": 100}])
    store.save_document("details", "former-output-session", [_segment()])

    app = make_app(pipeline).run()
    assert not app.exception
    assert app.button(key="open_ann_detail").disabled
    assert not app.button(key="open_ann_lap").disabled

    app.query_params.update(view="detailed", node="detail")
    app.run()
    assert not app.exception
    assert not calls


def test_legacy_lap_still_requires_its_input_copy_even_when_output_exists(annotation_app):
    store, calls, make_app = annotation_app
    lap = AnnotationNode(id="lap", kind="lap", source_ref="raw", output_key="laps")
    pipeline = Pipeline(id="lap_input", version=1, annotations=[lap])
    store.save_document("raw", "original-session", [{"speed": 100}])
    store.save_document("laps", "output-session", [_segment()])

    app = make_app(pipeline).run()
    assert not app.exception
    assert app.button(key="open_ann_lap").disabled

    copy_key = source_copy_key("laps")
    store.save_document(copy_key, "input-session", [{"speed": 100}])
    app.run()
    assert not app.exception
    assert not app.button(key="open_ann_lap").disabled
    app.button(key="open_ann_lap").click().run()

    assert not app.exception
    assert not app.error
    assert calls
    output_key, session_key, sessions, context = calls[-1]
    assert (output_key, session_key, sessions) == ("laps", copy_key, ["input-session"])
    assert context.output_key == "laps"
    assert context.copy_key == copy_key


def test_new_lap_can_read_a_direct_input_without_creating_a_copy(annotation_app):
    store, calls, make_app = annotation_app
    lap = AnnotationNode(id="lap", kind="lap", source_ref="raw", output_key="laps")
    store.save_document("raw", "session", [{"speed": 100}])
    app = make_app(Pipeline(id="direct", annotations=[lap])).run()
    app.button(key="open_ann_lap").click().run()
    assert not app.exception
    assert calls[-1] == ("laps", "raw", ["session"], None)
    assert not registry.load("direct").copies


def test_detailed_can_use_lap_annotations_when_raw_telemetry_is_unavailable(annotation_app):
    store, _, _ = annotation_app
    lap = AnnotationNode(id="lap", kind="lap", source_ref="missing", output_key="laps")
    pipeline = Pipeline(id="shared_output", annotations=[lap])
    detail = AnnotationNode(
        id="detail", name="Detail", kind="detailed", mode=MODE_COWORKER, source_ref="lap",
    )
    store.save_document("laps", "output-session", [_segment()])

    result = AnnotationCreationSafetyCheck(pipeline, store).check(detail)

    assert result.safe
    assert result.input_compatibility.status == "compatible"


def test_switching_from_lap_to_detailed_uses_the_selected_input(annotation_app):
    store, calls, make_app = annotation_app
    lap = AnnotationNode(id="lap", kind="lap", source_ref="selected", output_key="laps")
    pipeline = Pipeline(id="switch_kind", annotations=[lap])
    store.save_document("laps", "saved-session", [_segment()])

    app = make_app(pipeline).run()
    assert not app.exception
    assert app.button(key="open_ann_lap").disabled

    app.selectbox(key="ann_kind_lap").select("detailed").run()
    assert not app.exception
    assert app.button(key="open_ann_lap").disabled

    store.save_document("selected", "input-session", [_segment()])
    app.run()
    assert not app.button(key="open_ann_lap").disabled
    app.button(key="open_ann_lap").click().run()
    assert not app.exception
    assert calls[-1] == ("selected", "selected", ["input-session"], None)

    configured = registry.load(pipeline.id).annotation("lap")
    assert configured.source_ref == lap.source_ref
    assert configured.output_key == lap.output_key
    assert configured.kind == "detailed"


@pytest.mark.parametrize(("kind", "module", "renderer"), [
    ("batch_label_change", "batch", "render_batch_label_change"),
    ("batch_classifier", "batch", "render_batch_classifier"),
    ("batch_subseg", "batch_subsegment", "render_batch_subseg"),
    ("batch_lap", "batch_lap", "render_batch_lap"),
])
@pytest.mark.parametrize("direct_link", [False, True])
def test_batch_component_dataset_routing(annotation_app, monkeypatch, kind, module, renderer, direct_link):
    store, calls, make_app = annotation_app
    edits_input = kind != "batch_lap"
    lap = AnnotationNode(id="lap", kind="lap", source_ref="raw", output_key="laps")
    component = AnnotationNode(
        id="batch_work", kind=kind, source_ref="lap" if edits_input else "raw",
        output_key="batch_results", mode=MODE_COWORKER if edits_input else MODE_SOURCE,
    )
    store.save_document("raw", "raw-session", [{
        "speed": 100, "Static_track": "silverstone", "Graphics_normalized_car_position": 0.5,
    }])
    store.save_document(source_copy_key("laps"), "copy-session", [{"speed": 100}])
    store.save_document("laps", "lap-session", [_segment()])

    def capture(output_key, input_key, sessions):
        calls.append((output_key, input_key, sessions))

    monkeypatch.setattr(import_module(f"segment_tabs.{module}"), renderer, capture)
    app = make_app(Pipeline(id="batch_routing", annotations=[lap, component]))
    if direct_link:
        app.query_params.update(view=kind, node=component.id)
        app.run()
    else:
        app.run()
        assert not app.exception
        assert all(widget.label != "Mode" for widget in app.selectbox)
        assert all(button.key != "source_copy_batch_work" for button in app.button)
        assert any(radio.label == "Output location" and "batch_work" in radio.key for radio in app.radio) is not edits_input
        app.button(key="open_ann_batch_work").click().run()

    assert not app.exception
    assert not app.error
    expected = ("laps", "laps", ["lap-session"]) if edits_input else ("batch_results", "raw", ["raw-session"])
    assert calls[-1] == expected


@pytest.mark.parametrize("legacy_kind", ["batch_bulk_label", "batch_rule_based", "parent_labels"])
def test_legacy_label_nodes_and_links_open_the_merged_component(annotation_app, legacy_kind):
    store, _, make_app = annotation_app
    store.save_document("segments", "session", [_segment()])
    node = AnnotationNode(id="labels", kind=legacy_kind, source_ref="segments")
    app = make_app(Pipeline(id="legacy", annotations=[node]))
    app.query_params.update(view=legacy_kind, node=node.id)
    app.run()

    assert not app.exception
    assert registry.load("legacy").annotation("labels").kind == "batch_label_change"
    assert app.session_state["active_view"] == "batch_label_change"
    assert app.radio(key="batch_label_action").value == legacy_kind


def test_batch_label_change_without_telemetry_edits_only_selected_dataset(annotation_app):
    store, _, make_app = annotation_app
    parent = {**_segment(), "telemetry_data": []}
    child = {**parent, "id": "child", "parent_id": "parent", "labels": ["MSP1"]}
    store.save_document("segments", "session", [parent, child])
    store.save_document("former_output", "session", [parent, child])
    node = AnnotationNode(id="propagate", kind="batch_label_change", source_ref="segments", output_key="former_output")
    app = make_app(Pipeline(id="propagate", annotations=[node])).run()
    for key in ("add_ann_kind", "ann_kind_propagate"):
        options = app.selectbox(key=key).options
        assert options.count("Batch Label Change") == 1
        assert not {"Batch — Bulk Label Mgmt", "Batch — Rule-Based", "Parent Label Propagation"}.intersection(options)
    app.button(key="open_ann_propagate").click().run()
    app.radio(key="batch_label_action").set_value("batch_rule_based").run()
    assert any("telemetry" in warning.value for warning in app.warning)
    app.radio(key="batch_label_action").set_value("parent_labels").run()
    app.button(key="parent_labels_apply_selected").click().run()
    app.radio(key="batch_label_action").set_value("batch_bulk_label").run()
    app.selectbox(key="bulk_remove_label_select").select(LABEL_MAPPING["MSP1"]).run()
    app.button(key="bulk_remove_label_btn").click().run()

    assert not app.exception
    assert store.get_document("segments", "session")[1]["labels"] == ["MSP"]
    assert store.get_document("former_output", "session") == [parent, child]


def test_batch_label_change_switches_operations_on_the_same_session(annotation_app):
    store, _, make_app = annotation_app
    parent = _segment()
    child = {**parent, "id": "child", "parent_id": "parent", "labels": []}
    unpositioned = {**parent, "id": "other", "start_index": None, "end_index": None, "telemetry_data": []}
    for session in ("one", "two"):
        store.save_document("segments", session, [parent, child, unpositioned])
    node = AnnotationNode(id="labels", kind="batch_label_change", source_ref="segments")
    app = make_app(Pipeline(id="changes", annotations=[node])).run()
    app.button(key="open_ann_labels").click().run()
    app.selectbox(key="batch_label_session").select("two").run()
    app.radio(key="batch_label_action").set_value("batch_rule_based").run()
    app.selectbox(key="rule_value_select").select_index(0).run()
    app.selectbox(key="rule_label_select").select(LABEL_MAPPING["MSP1"]).run()
    app.button(key="rule_apply_btn").click().run()
    assert store.get_document("segments", "two")[1]["labels"] == ["MSP1"]
    assert store.get_document("segments", "two")[2]["labels"] == ["MSP"]
    app.button(key="rule_undo_btn").click().run()
    assert store.get_document("segments", "two")[1]["labels"] == []
    app.button(key="rule_apply_btn").click().run()

    app.radio(key="batch_label_action").set_value("parent_labels").run()
    assert app.selectbox(key="batch_label_session").value == "two"
    app.button(key="parent_labels_apply_all").click().run()
    app.radio(key="batch_label_action").set_value("batch_rule_based").run()
    assert not app.exception
    assert all(button.key != "rule_undo_btn" for button in app.button)
    assert store.get_document("segments", "one")[1]["labels"] == ["MSP"]
    assert set(store.get_document("segments", "two")[1]["labels"]) == {"MSP", "MSP1"}
