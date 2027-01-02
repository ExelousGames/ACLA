from __future__ import annotations

import pytest

from training.pipelines.manifest.dataset_structure import (
    check_input_dataset,
    input_requirements,
)
from training.pipelines.manifest.node_kinds import get, list_by_category
from training.storage import JsonTelemetryStore


def segment(**changes):
    return {
        "id": "parent",
        "start_index": 0,
        "end_index": 1,
        "labels": ["MSP"],
        "telemetry_data": [{"speed": 100}],
        **changes,
    }


@pytest.fixture
def store(tmp_path):
    return JsonTelemetryStore(tmp_path / "store")


@pytest.mark.parametrize("spec", list_by_category("annotation"), ids=lambda spec: spec.kind)
def test_each_component_accepts_its_declared_input(store, spec):
    sample = {
        "speed": 100,
        "Static_track": "silverstone",
        "Graphics_normalized_car_position": 0.5,
    }
    rows = [segment(telemetry_data=[sample])] if spec.input_dataset_shape == "segments" else [sample]
    assert store.save_document("input", "one", rows)
    assert store.save_document("input", "two", {"data": rows, "metadata": {"custom": True}})

    result = check_input_dataset(store, "input", spec)
    assert result.status == "compatible"
    assert result.documents_checked == 2
    assert result.issues == {}


def test_detailed_annotation_uses_saved_segments():
    lap = get("lap")
    detailed = get("detailed")
    assert lap.input_dataset_shape == "records"
    assert detailed.input_dataset_shape == "segments"
    assert lap.output_fields == detailed.output_fields


@pytest.mark.parametrize("kind", ["classifier", "transformer", "opportunity_forecaster"])
def test_training_checks_each_document_for_annotated_telemetry(store, kind):
    for i, payload in enumerate(([segment()], {"data": [segment()]}, segment(), {"payload": segment()})):
        store.save_document("any_name", str(i), payload)
    spec = get(kind)
    assert check_input_dataset(store, "any_name", spec).status == "compatible"
    store.save_document("any_name", "raw", [{"speed": 100}])
    result = check_input_dataset(store, "any_name", spec)
    assert result.status == "incompatible"
    assert list(result.issues) == ["raw"]


def test_trainers_only_require_the_fields_they_read(store):
    store.save_document("input", "one", [{"labels": ["EA"], "telemetry_data": [{"speed": 100}]}])
    assert check_input_dataset(store, "input", get("transformer")).status == "compatible"
    assert check_input_dataset(store, "input", get("classifier")).status == "incompatible"
    store.save_document("input", "one", [{"labels": ["O"], "forecast_telemetry_data": [{"speed": 100}]}])
    assert check_input_dataset(store, "input", get("opportunity_forecaster")).status == "compatible"
    assert check_input_dataset(store, "input", get("transformer")).status == "incompatible"


def test_classifier_uses_parent_telemetry_for_child_ranges(store):
    child = segment(id="child", parent_id="parent", telemetry_data=[])
    store.save_document("input", "one", [segment(), child])
    assert check_input_dataset(store, "input", get("classifier")).status == "compatible"
    store.save_document("input", "one", [segment(telemetry_data=[]), child])
    assert check_input_dataset(store, "input", get("classifier")).status == "incompatible"


def test_cropper_expects_a_complete_session_in_each_document(store):
    spec = get("segment_cropper")
    store.save_document("input", "one", {"telemetry_data": [{"speed": 100}], "annotations": []})
    assert check_input_dataset(store, "input", spec).status == "compatible"
    store.save_document("input", "two", [segment()])
    store.save_document("input", "three", {"telemetry_data": []})
    result = check_input_dataset(store, "input", spec)
    assert result.status == "incompatible"
    assert set(result.issues) == {"two", "three"}


@pytest.mark.parametrize("kind", ["detailed", "batch_subseg", "batch_label_change"])
def test_segment_components_reject_raw_telemetry(store, kind):
    store.save_document("input", "raw", [{"speed": 100}])
    result = check_input_dataset(store, "input", get(kind))
    assert result.status == "incompatible"
    assert "expected a segment" in result.issues["raw"]


@pytest.mark.parametrize("kind", ["lap", "detailed", "batch_label_change", "batch_classifier"])
def test_telemetry_components_accept_segment_backed_telemetry(store, kind):
    store.save_document("input", "annotated", [segment()])
    assert check_input_dataset(store, "input", get(kind)).status == "compatible"


def test_nested_telemetry_is_required_only_for_components_that_use_it(store):
    store.save_document("input", "labels", [
        segment(telemetry_data=[]),
        segment(id="child", parent_id="parent", telemetry_data=[]),
    ])
    assert check_input_dataset(store, "input", get("batch_label_change")).status == "compatible"
    for kind in ("lap", "detailed", "batch_subseg"):
        result = check_input_dataset(store, "input", get(kind))
        assert result.status == "incompatible"
        assert "telemetry_data" in result.issues["labels"]


def test_required_telemetry_columns_are_component_specific(store):
    store.save_document("input", "raw", [{"speed": 100, "Static_track": "silverstone"}])
    assert check_input_dataset(store, "input", get("lap")).status == "compatible"
    spec = get("batch_lap")
    result = check_input_dataset(store, "input", spec)
    assert result.status == "incompatible"
    assert "Graphics_normalized_car_position" in result.issues["raw"]
    assert "Graphics_normalized_car_position" in input_requirements(spec)


@pytest.mark.parametrize("bad_rows", [
    [{"speed": 100}, 5],
    [{"speed": 100}, segment()],
    [segment(), segment(labels="MSP")],
    [segment(), segment(start_index="0")],
    [segment(), segment(telemetry_data=[42])],
    [{"start_index": 0, "end_index": 1}],
    {"data": "not a row list"},
])
def test_valid_first_document_does_not_hide_bad_documents_or_rows(store, bad_rows):
    store.save_document("input", "01-valid", [segment()])
    store.save_document("input", "02-invalid", bad_rows)
    result = check_input_dataset(store, "input", get("lap"))
    assert result.status == "incompatible"
    assert result.documents_checked == 2
    assert list(result.issues) == ["02-invalid"]


def test_empty_or_missing_input_is_not_compatible(store):
    assert check_input_dataset(store, None, get("lap")).status == "unavailable"
    assert check_input_dataset(store, "missing", get("lap")).status == "unavailable"
    store.save_document("input", "empty", [])
    result = check_input_dataset(store, "input", get("lap"))
    assert result.status == "unavailable"
    assert "empty" in result.issues


def test_unreadable_document_is_not_silently_ignored(store):
    store.save_document("input", "01-valid", [{"speed": 100}])
    broken = store.document_path("input", "02-broken")
    broken.write_text("not JSON", encoding="utf-8")
    result = check_input_dataset(store, "input", get("lap"))
    assert result.status == "unavailable"
    assert result.documents_checked == 2
    assert "Could not read" in result.issues["02-broken"]
    assert broken.read_text(encoding="utf-8") == "not JSON"


def test_annotation_card_checks_selected_component_and_dataset(monkeypatch, tmp_path, store):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest
    from training.pipelines.manifest import registry
    from training.pipelines.manifest.models import AnnotationNode, Pipeline

    ui = Path(__file__).resolve().parents[1] / "ui"
    monkeypatch.syspath_prepend(str(ui))
    from segment_tabs import shared

    monkeypatch.setattr(registry, "_STORAGE_ROOT", tmp_path / "pipelines")
    monkeypatch.setattr(shared, "get_store", lambda: store)
    store.save_document("source", "session", [{"speed": 100}])
    node = AnnotationNode(id="annotator", kind="lap", source_ref="source", output_key="annotations")
    pipeline = Pipeline(id="compatibility", annotations=[node])
    registry.save(pipeline)
    app = AppTest.from_file(str(ui / "segment_annotation_app.py"), default_timeout=20)
    app.session_state["workflow_panel"] = "list"
    app.query_params["pipeline"] = pipeline.id
    app.run()
    check_key = "input_compatibility_check_compatibility_annotator"
    assert not app.exception
    assert not app.button(key=check_key).disabled
    app.button(key=check_key).click().run()
    assert not app.exception
    assert any("compatible with Lap Annotation" in item.value for item in app.success)

    assert all(button.label != "Copy from source" for button in app.button)
    store.save_document("source", "session", [segment()])
    app.run()

    app.selectbox(key="ann_kind_annotator").select("detailed").run()
    assert not app.exception
    assert not any("Input structure is compatible" in item.value for item in app.success)
    app.button(key=check_key).click().run()
    assert not app.exception
    assert any("compatible with Detailed Annotation" in item.value for item in app.success)

    app.selectbox(key="ann_kind_annotator").select("batch_subseg").run()
    assert not app.exception
    assert not any("Input structure is compatible" in item.value for item in app.success)
    app.button(key=check_key).click().run()
    assert not app.exception
    assert any("compatible with Batch — Sub-Segment Discovery" in item.value for item in app.success)
    assert all(button.key != "source_copy_annotator" for button in app.button)


def test_detailed_card_checks_the_referenced_annotation_dataset(monkeypatch, tmp_path, store):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest
    from training.pipelines.manifest import registry
    from training.pipelines.manifest.models import AnnotationNode, Pipeline
    from training.pipelines.manifest.source_copy import source_copy_key

    ui = Path(__file__).resolve().parents[1] / "ui"
    monkeypatch.syspath_prepend(str(ui))
    from segment_tabs import shared

    monkeypatch.setattr(registry, "_STORAGE_ROOT", tmp_path / "pipelines")
    monkeypatch.setattr(shared, "get_store", lambda: store)
    store.save_document("source", "session", [{"speed": 100}])
    store.save_document(source_copy_key("laps"), "session", [{"speed": 100}])
    store.save_document("laps", "session", [segment()])
    store.save_document("former-output", "session", [segment()])
    pipeline = Pipeline(id="referenced_input", annotations=[
        AnnotationNode(id="lap", kind="lap", source_ref="source", output_key="laps"),
        AnnotationNode(id="detail", kind="detailed", source_ref="lap", output_key="former-output"),
    ])
    registry.save(pipeline)
    app = AppTest.from_file(str(ui / "segment_annotation_app.py"), default_timeout=20)
    app.session_state["workflow_panel"] = "list"
    app.query_params["pipeline"] = pipeline.id
    app.run()
    assert not app.exception

    check_key = "input_compatibility_check_referenced_input_detail"
    app.button(key=check_key).click().run()
    assert not app.exception
    assert any("compatible with Detailed Annotation" in item.value for item in app.success)

    store.save_document("laps", "session", [{"speed": 100}])
    app.button(key=check_key).click().run()
    assert not app.exception
    assert any("incompatible with Detailed Annotation" in item.value for item in app.error)
