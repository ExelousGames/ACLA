from __future__ import annotations

from pathlib import Path

import pytest

from training.pipelines.manifest.annotation_safety import AnnotationCreationSafetyCheck
from training.pipelines.manifest.models import (
    MODE_COWORKER,
    MODE_SECONDARY_WORKER,
    MODE_SOURCE,
    AnnotationNode,
    Pipeline,
    TrainingNode,
)
from training.pipelines.manifest.source_copy import source_copy_key
from training.storage import JsonTelemetryStore


@pytest.fixture
def prepared_pipeline(tmp_path):
    store = JsonTelemetryStore(tmp_path / "store")
    store.save_document("raw", "session", [{"speed": 100}])
    store.save_document(source_copy_key("laps"), "session", [{"speed": 100}])
    store.save_document("laps", "session", [{
        "id": "parent",
        "start_index": 0,
        "end_index": 1,
        "labels": ["MSP"],
        "telemetry_data": [{"speed": 100}],
    }])
    pipeline = Pipeline.from_dict({"id": "safety", "version": 1, "annotations": [
        {"id": "lap", "name": "Lap", "kind": "lap", "source_ref": "raw", "output_key": "laps"},
    ]})
    return pipeline, store


@pytest.mark.parametrize(("mode", "source", "kind", "safe"), [
    (MODE_SOURCE, "raw", "lap", True),
    (MODE_SOURCE, "raw", "detailed", False),
    (MODE_SOURCE, "raw", "batch_subseg", False),
    (MODE_SOURCE, "raw", "batch_lap", False),
    (MODE_SECONDARY_WORKER, "lap", "detailed", True),
    (MODE_COWORKER, "lap", "lap", True),
    (MODE_COWORKER, "lap", "detailed", True),
    (MODE_COWORKER, "lap", "batch_subseg", True),
])
def test_creation_checks_selected_kind_against_resolved_input(prepared_pipeline, mode, source, kind, safe):
    pipeline, store = prepared_pipeline
    node = AnnotationNode(id="new", name="New", kind=kind, source_ref=source, mode=mode)
    original = pipeline.to_dict()

    result = AnnotationCreationSafetyCheck(pipeline, store).check(node)

    assert result.safe is safe
    assert bool(result.errors) is not safe
    assert result.input_compatibility.status == ("compatible" if safe else "incompatible")
    assert result.input_compatibility.documents_checked == 1
    assert pipeline.to_dict() == original


def test_existing_invalid_documents_are_not_hidden_by_valid_first_document(prepared_pipeline):
    pipeline, store = prepared_pipeline
    store.save_document(source_copy_key("laps"), "z-invalid", [10])
    node = AnnotationNode(id="new", name="New", kind="lap", mode=MODE_COWORKER, source_ref="lap")

    result = AnnotationCreationSafetyCheck(pipeline, store).check(node)

    assert not result.safe
    assert result.input_compatibility.documents_checked == 2
    assert "z-invalid" in result.input_compatibility.issues


@pytest.mark.parametrize(("mode", "source"), [
    (MODE_SOURCE, "missing"),
    (MODE_SECONDARY_WORKER, "missing"),
    (MODE_COWORKER, "missing"),
])
def test_missing_input_or_worker_target_is_not_safe(prepared_pipeline, mode, source):
    pipeline, store = prepared_pipeline
    node = AnnotationNode(id="new", name="New", kind="lap", mode=mode, source_ref=source)

    result = AnnotationCreationSafetyCheck(pipeline, store).check(node)

    assert not result.safe
    assert result.errors


def test_in_place_creation_rejects_a_read_only_input_path(prepared_pipeline):
    pipeline, store = prepared_pipeline
    node = AnnotationNode(
        id="new", name="New", kind="batch_subseg", source_ref=str(store.dataset_path("laps")),
    )

    result = AnnotationCreationSafetyCheck(pipeline, store).check(node)

    assert not result.safe
    assert any("read-only" in error for error in result.errors)


def test_secondary_worker_requires_data_in_target_output(prepared_pipeline):
    pipeline, store = prepared_pipeline
    pipeline.annotation("lap").output_key = "empty"
    node = AnnotationNode(id="new", name="New", kind="detailed", mode=MODE_SECONDARY_WORKER, source_ref="lap")

    result = AnnotationCreationSafetyCheck(pipeline, store).check(node)

    assert not result.safe
    assert result.input_compatibility.status == "unavailable"


def test_secondary_worker_checks_target_output_instead_of_target_input(prepared_pipeline):
    pipeline, store = prepared_pipeline
    store.save_document("laps", "session", [{"speed": 100}])
    node = AnnotationNode(id="new", name="New", kind="batch_subseg", mode=MODE_SECONDARY_WORKER, source_ref="lap")

    result = AnnotationCreationSafetyCheck(pipeline, store).check(node)

    assert not result.safe
    assert result.input_compatibility.status == "incompatible"


def test_coworker_can_share_configured_empty_output(prepared_pipeline):
    pipeline, store = prepared_pipeline
    pipeline.annotation("lap").output_key = "empty"
    store.save_document(source_copy_key("empty"), "session", [{"speed": 100}])
    node = AnnotationNode(id="new", name="New", kind="lap", mode=MODE_COWORKER, source_ref="lap")

    assert AnnotationCreationSafetyCheck(pipeline, store).check(node).safe


@pytest.mark.parametrize("changes", [
    {"id": "lap"},
    {"id": "training"},
    {"name": ""},
    {"id": ""},
    {"kind": "unknown"},
    {"kind": "classifier"},
    {"mode": "invalid"},
    {"source_ref": None},
    {"id": "raw", "name": "Raw"},
])
def test_invalid_creation_configuration_is_not_safe(prepared_pipeline, changes):
    pipeline, store = prepared_pipeline
    pipeline.trainings.append(TrainingNode(id="training", kind="classifier", input_ref="lap"))
    node = AnnotationNode(**{
        "id": "new", "name": "New", "kind": "lap", "source_ref": "raw", **changes,
    })

    result = AnnotationCreationSafetyCheck(pipeline, store).check(node)

    assert not result.safe
    assert result.errors


def test_coworker_requires_configured_output(prepared_pipeline):
    pipeline, store = prepared_pipeline
    pipeline.annotation("lap").output_key = ""
    node = AnnotationNode(id="new", name="New", kind="lap", mode=MODE_COWORKER, source_ref="lap")

    result = AnnotationCreationSafetyCheck(pipeline, store).check(node)

    assert not result.safe
    assert result.errors


def test_coworker_rejects_shared_output_overlapping_input(prepared_pipeline):
    pipeline, store = prepared_pipeline
    store.register_path("laps", store.dataset_path(source_copy_key("laps")))
    node = AnnotationNode(id="new", name="New", kind="lap", mode=MODE_COWORKER, source_ref="lap")

    result = AnnotationCreationSafetyCheck(pipeline, store).check(node)

    assert not result.safe
    assert result.errors


def test_coworker_rejects_shared_output_overlapping_original_source(prepared_pipeline):
    pipeline, store = prepared_pipeline
    store.register_path("laps", store.dataset_path("raw"))
    node = AnnotationNode(id="new", name="New", kind="lap", mode=MODE_COWORKER, source_ref="lap")

    result = AnnotationCreationSafetyCheck(pipeline, store).check(node)

    assert not result.safe
    assert any("overlaps" in error for error in result.errors)


def test_creation_does_not_redirect_existing_dataset_references(prepared_pipeline):
    pipeline, store = prepared_pipeline
    node = AnnotationNode(id="raw", name="Raw", kind="detailed", source_ref="lap")

    result = AnnotationCreationSafetyCheck(pipeline, store).check(node)

    assert not result.safe
    assert any("conflicts with an input dataset reference" in error for error in result.errors)


def test_coworker_can_target_another_coworker(prepared_pipeline):
    pipeline, store = prepared_pipeline
    pipeline.annotations.append(AnnotationNode(
        id="helper", name="Helper", kind="lap", mode=MODE_COWORKER, source_ref="lap",
    ))
    node = AnnotationNode(id="new", name="New", kind="lap", mode=MODE_COWORKER, source_ref="helper")

    result = AnnotationCreationSafetyCheck(pipeline, store).check(node)

    assert result.safe
    assert result.input_compatibility.documents_checked == 1


def test_create_annotation_checks_input_before_saving(monkeypatch, tmp_path, prepared_pipeline):
    from streamlit.testing.v1 import AppTest
    from training.pipelines.manifest import registry

    ui = Path(__file__).resolve().parents[1] / "ui"
    monkeypatch.syspath_prepend(str(ui))
    from segment_tabs import shared

    pipeline, store = prepared_pipeline
    monkeypatch.setattr(registry, "_STORAGE_ROOT", tmp_path / "pipelines")
    monkeypatch.setattr(shared, "get_store", lambda: store)
    registry.save(pipeline)
    app = AppTest.from_file(str(ui / "segment_annotation_app.py"), default_timeout=20)
    app.session_state["workflow_panel"] = "list"
    app.query_params["pipeline"] = pipeline.id
    app.run()
    assert not app.exception
    assert not any(widget.label == "Mode" for widget in app.selectbox)

    app.selectbox(key="add_ann_kind").select("batch_subseg").run()
    app.text_input(key="add_ann_name").set_value("Discover").run()
    app.selectbox(key="add_ann_source_select").select("raw").run()
    assert not app.exception
    assert not app.button(key="create_annotation_node").disabled
    assert not any("Input structure is incompatible" in item.value for item in app.error)

    app.button(key="create_annotation_node").click().run()
    assert not app.exception
    assert any("Input structure is incompatible with Batch — Sub-Segment Discovery" in item.value for item in app.error)
    assert registry.load(pipeline.id).to_dict() == pipeline.to_dict()

    app.selectbox(key="add_ann_source_select").select("lap").run()
    app.button(key="create_annotation_node").click().run()
    assert not app.exception
    saved = registry.load(pipeline.id)
    assert len(saved.annotations) == 2
    node = saved.annotation("discover")
    assert node.kind == "batch_subseg"
    assert "mode" not in node.to_dict()
    assert saved.effective_input_key(node) == saved.effective_output_key(node) == "laps"
