import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from training.pipelines.manifest import registry
from training.pipelines.manifest.models import AnnotationNode, Pipeline, TrainingNode
from training.pipelines.training.config import TrainingPipelineConfig
from training.storage import JsonTelemetryStore


@pytest.fixture
def editor(monkeypatch, tmp_path):
    ui = Path(__file__).resolve().parents[1] / "ui"
    monkeypatch.syspath_prepend(str(ui))
    from segment_tabs import pipeline_view, shared

    store = JsonTelemetryStore(tmp_path / "store")
    store.save_document("sessions", "session", [{"speed": 100}])
    monkeypatch.setattr(shared, "get_store", lambda: store)
    monkeypatch.setattr(registry, "_STORAGE_ROOT", tmp_path / "pipelines")
    registry.save(Pipeline(
        id="example",
        annotations=[
            AnnotationNode(id="lap", kind="lap", source_ref="sessions", output_key="laps"),
            AnnotationNode(id="detail", kind="detailed"),
        ],
        trainings=[TrainingNode(id="model", kind="classifier", input_ref="")],
    ))
    app = AppTest.from_file(str(ui / "segment_annotation_app.py"), default_timeout=20)
    app.query_params["pipeline"] = "example"
    actions = []
    monkeypatch.setattr(
        pipeline_view, "canvas",
        lambda **kwargs: SimpleNamespace(action=actions.pop() if actions else None),
    )

    def send(**action):
        actions.append(action)
        app.run()
        assert not app.exception
        return registry.load("example")

    return app, send


def test_preparation_nodes_open_separate_jobs_and_share_the_workspace(editor, monkeypatch, tmp_path):
    from segment_tabs import _training_runner, pipeline_view

    monkeypatch.setattr(pipeline_view, "read_marker", lambda job: None)
    monkeypatch.setattr(_training_runner, "read_marker", lambda job: None)
    app, send = editor
    workspace = tmp_path / "custom"
    cfg = TrainingPipelineConfig()
    send(type="panel", id="prepare:cleanup")
    app.text_input(key="data_preparation_workspace_example").set_value(str(workspace)).run()
    assert not app.exception
    for panel, title, action, disabled in (
        ("prepare:cleanup", "Data Cleanup", "Start data cleanup", False),
        ("prepare:top_laps", "Select Top Laps", "Select top laps", True),
        ("prepare:enrich", "Add Expert Features", "Add expert features", True),
        ("prepare", "Prepare data", "Run all stages", False),
    ):
        send(type="panel", id=panel)
        assert app.subheader[0].value == title
        assert app.text_input(key="data_preparation_workspace_example").value == str(workspace)
        assert [(b.label, b.disabled) for b in app.button if b.key and b.key.startswith("FormSubmitter:")] == [
            (action, disabled),
        ]
    saved = send(type="connect", target="node:lap", source="prepare")
    assert saved.annotation("lap").source_ref == str(workspace / cfg.enriched_sessions_cache_key)
    store = JsonTelemetryStore(workspace)
    store.save_document(cfg.processed_session_data_cache_key, "session", [{"speed": 120}])
    send(type="panel", id="prepare:top_laps")
    assert not next(b for b in app.button if b.label == "Select top laps").disabled


def test_canvas_edits_survive_reruns_and_rejected_changes(editor):
    app, send = editor
    send(type="panel", id="list")
    assert app.selectbox(key="tr_src_model").value != "detail"
    send(type="connect", target="node:detail", source="node:lap")
    saved = send(type="connect", target="node:model", source="node:detail")
    assert saved.annotation("detail").source_ref == "lap"
    assert saved.training("model").input_ref == "detail"
    rejected = send(type="connect", target="node:lap", source="node:detail")
    assert rejected.to_dict() == saved.to_dict()
    send(type="panel", id="node:detail")
    assert app.selectbox(key="ann_src_detail").value == "lap"
    disconnected = send(type="connect", target="node:detail", source=None)
    assert disconnected.annotation("detail").source_ref is None


def test_training_picker_and_canvas_check_the_same_dataset_structure(editor):
    from segment_tabs import shared

    store = shared.get_store()
    store.save_document("any_name", "session", [{
        "start_index": 0, "end_index": 1, "labels": ["MSP"], "telemetry_data": [{"speed": 100}],
    }])
    app, send = editor
    send(type="panel", id="node:model")
    app.selectbox(key="tr_src_model").select("any_name").run()
    assert not app.exception
    assert registry.load("example").training("model").input_ref == "any_name"
    app.selectbox(key="tr_src_model").select("sessions").run()
    assert not app.exception
    assert app.selectbox(key="tr_src_model").value == "any_name"
    saved = send(type="connect", target="node:model", source="data:sessions")
    assert saved.training("model").input_ref == "any_name"
    send(type="connect", target="node:model", source=None)
    saved = send(type="connect", target="node:model", source="data:any_name")
    assert saved.training("model").input_ref == "any_name"


@pytest.mark.parametrize(("node", "button"), [("model", "open_tr_model"), ("detail", "open_ann_detail")])
def test_connections_made_before_data_exists_are_checked_on_open(editor, node, button):
    from segment_tabs import shared

    app, send = editor
    send(type="connect", target=f"node:{node}", source="prepare")
    key = TrainingPipelineConfig().enriched_sessions_cache_key
    shared.get_store().save_document(key, "session", [{"speed": 100}])
    send(type="panel", id=f"node:{node}")
    app.button(key=button).click().run()
    assert not app.exception
    assert any("incompatible" in error.value for error in app.error)


def test_create_disconnected_annotation_and_connect_it(editor):
    app, send = editor
    send(type="panel", id="annotation")
    app.selectbox(key="add_ann_kind").select("lap").run()
    app.text_input(key="add_ann_name").set_value("Lap").run()
    app.button(key="create_annotation_node").click().run()
    assert any("already exists" in error.value for error in app.error)
    app.text_input(key="add_ann_name").set_value("Second").run()
    app.button(key="create_annotation_node").click().run()
    assert not app.exception
    assert registry.load("example").annotation("second").source_ref is None
    saved = send(type="connect", target="node:second", source="data:sessions")
    assert saved.annotation("second").source_ref == "sessions"


def test_input_form_rejects_cycle_and_keeps_original_selection(editor):
    app, send = editor
    send(type="connect", target="node:detail", source="node:lap")
    send(type="panel", id="node:lap")
    app.selectbox(key="ann_src_lap").select("detail").run()
    assert not app.exception
    assert registry.load("example").annotation("lap").source_ref == "sessions"
    assert app.selectbox(key="ann_src_lap").value == "sessions"


def test_copy_is_independent_and_shared_by_connected_annotations(editor):
    from segment_tabs import shared

    store = shared.get_store()
    app, send = editor
    send(type="panel", id="copy")
    app.text_input(key="add_copy_name").set_value("Practice").run()
    app.button(key="create_copy_node").click().run()
    assert not app.exception
    assert app.button(key="source_copy_practice").disabled
    send(type="connect", target="node:practice", source="data:sessions")
    send(type="connect", target="node:lap", source="node:practice")
    send(type="panel", id="node:lap")
    assert app.button(key="open_ann_lap").disabled
    assert all(button.label != "Copy from source" for button in app.button)

    saved = send(type="panel", id="node:practice")
    key = saved.copies[0].output_key
    assert saved.effective_input_key(saved.annotation("lap")) == key
    assert app.button(key="source_copy_practice").label == "Copy from source"
    app.button(key="source_copy_practice").click().run()
    assert not app.exception
    assert app.button(key="source_copy_practice").label == "Update from source"
    assert store.get_document(key, "session") == [{"speed": 100}]
    assert not store.has_cached_data("laps")

    send(type="panel", id="annotation")
    app.selectbox(key="add_ann_kind").select("lap").run()
    app.text_input(key="add_ann_name").set_value("Second").run()
    app.selectbox(key="add_ann_source_select").select("practice").run()
    app.button(key="create_annotation_node").click().run()
    saved = send(type="panel", id="node:lap")
    assert saved.effective_input_key(saved.annotation("second")) == key
    assert not app.button(key="open_ann_lap").disabled
    assert all(button.label != "Update from source" for button in app.button)

    send(type="panel", id="node:practice")
    store.save_document("sessions", "session", [{"speed": 110}])
    app.button(key="source_copy_practice").click().run()
    assert not app.exception
    assert store.get_document(key, "session") == [{"speed": 110}]
    app.button(key="del_copy_practice").click().run()
    assert not app.exception
    saved = registry.load("example")
    assert not saved.copies
    assert saved.annotation("lap").source_ref is None
    assert saved.annotation("second").source_ref is None
    assert store.get_document(key, "session") == [{"speed": 110}]


def test_dataset_shares_one_folder_across_outputs_and_keeps_files_on_removal(editor, tmp_path, monkeypatch):
    from segment_tabs import batch_lap, manual, shared

    store = shared.get_store()
    store.save_document("other", "second", [{
        "speed": 120, "Static_track": "silverstone", "Graphics_normalized_car_position": 0.5,
    }])
    pipeline = registry.load("example")
    pipeline.annotations.append(AnnotationNode(id="batch", kind="batch_lap", source_ref="other"))
    registry.save(pipeline)
    app, send = editor
    folder = tmp_path / "annotations"
    send(type="panel", id="dataset")
    app.text_input(key="add_dataset_name").set_value("Practice").run()
    app.text_input(key="add_dataset_folder").set_value(str(folder)).run()
    app.button(key="create_dataset_node").click().run()
    assert not app.exception
    assert folder.is_dir()
    saved = send(type="connect", target="node:practice", source="node:lap")
    key = saved.datasets[0].output_key
    send(type="panel", id="node:batch")
    app.radio(key="output_example_batch_type").set_value("Dataset node").run()
    app.button(key="output_example_batch_save").click().run()
    assert not app.exception
    send(type="connect", target="node:detail", source="node:practice")
    send(type="connect", target="node:model", source="node:practice")
    send(type="panel", id="annotation")
    app.selectbox(key="add_ann_kind").select("detailed").run()
    app.text_input(key="add_ann_name").set_value("Review").run()
    app.selectbox(key="add_ann_source_select").select("practice").run()
    app.button(key="create_annotation_node").click().run()
    saved = registry.load("example")
    assert saved.effective_input_key(saved.annotation("review")) == key

    def annotate(output, source, sessions):
        assert output == key
        segment = shared.AnnotatedSegment(
            id=source, labels=["MSP"], start_index=0, end_index=1, segment_length=1,
            telemetry_data=[{"speed": 100}],
        )
        shared.save_annotations(sessions[0], [segment], output, silent=True)

    monkeypatch.setattr(manual, "render_manual_annotation", annotate)
    monkeypatch.setattr(batch_lap, "render_batch_lap", annotate)
    for writer in ("lap", "batch"):
        send(type="panel", id=f"node:{writer}")
        app.button(key=f"open_ann_{writer}").click().run()
        assert not app.exception
        app.button(key="back_to_pipeline").click().run()

    fresh = JsonTelemetryStore(store.store_dir)
    registry.register_pipeline_locations(fresh)
    assert fresh.dataset_path(key) == folder
    assert fresh.list_document_ids(key) == ["second", "session"]
    assert fresh.get_document(key, "session")[0]["id"] == "sessions"
    assert fresh.get_document(key, "second")[0]["id"] == "other"
    send(type="panel", id="node:practice")
    app.button(key="del_dataset_practice").click().run()
    assert not app.exception
    saved = registry.load("example")
    assert not saved.datasets
    assert not saved.annotation("lap").output_key
    assert not saved.annotation("batch").output_key
    assert not saved.annotation("detail").source_ref
    assert not saved.training("model").input_ref
    assert sorted(p.name for p in folder.iterdir()) == ["second.json", "session.json"]


def test_dataset_folder_changes_preserve_wires_and_protect_writer_inputs(editor, tmp_path):
    from segment_tabs import shared

    app, send = editor
    store = shared.get_store()
    send(type="panel", id="dataset")
    app.text_input(key="add_dataset_name").set_value("Practice").run()
    app.button(key="create_dataset_node").click().run()
    saved = send(type="connect", target="node:practice", source="node:lap")
    key = saved.datasets[0].output_key
    original = store.dataset_path(key)
    assert original.is_dir()
    store.save_document(key, "old", [{"speed": 120}])
    # A separate pipeline may have selected this key via "Existing dataset".
    registry.save(Pipeline(id="other", annotations=[AnnotationNode(id="writer", kind="lap", output_key=key)]))
    send(type="panel", id="node:practice")
    for invalid in (tmp_path / "file.json", store.dataset_path("sessions")):
        app.text_input(key="dataset_folder_practice").set_value(str(invalid)).run()
        app.button(key="save_dataset_practice").click().run()
        assert not app.exception and app.error
        assert registry.load("example").to_dict() == saved.to_dict()

    folder = tmp_path / "new"
    app.session_state["last_annotation_key"] = key
    app.text_input(key="dataset_folder_practice").set_value(str(folder)).run()
    app.button(key="save_dataset_practice").click().run()
    assert not app.exception
    assert "last_annotation_key" not in app.session_state
    assert (original / "old.json").exists()
    assert store.dataset_path(key) == folder
    assert registry.load("example").annotation("lap").output_key == key
    send(type="panel", id="node:lap")
    assert app.radio(key="output_example_lap_type").value == "Dataset node"
    app.radio(key="output_example_lap_type").set_value("Default folder").run()
    app.button(key="output_example_lap_save").click().run()
    assert not app.exception
    assert registry.load("example").annotation("lap").output_key != key
    assert store.dataset_path(key) == folder


def test_legacy_copy_reuses_saved_files_and_markers_after_annotation_removal(editor, tmp_path, monkeypatch):
    from segment_tabs import manual, shared
    from training.pipelines.manifest.source_copy import source_copy_key

    app, send = editor
    source = tmp_path / "drive.json"
    source.write_text('[{"speed":120},{"speed":130}]')
    key = source_copy_key("laps")
    location = tmp_path / ".source_copies" / key / source.name
    location.parent.mkdir(parents=True)
    location.write_text('[{"speed":100},{"speed":110}]')
    registry.save(Pipeline(id="example", version=1, annotations=[
        AnnotationNode(id="lap", kind="lap", source_ref=str(source), output_key="laps",
                       output_path=str(tmp_path / "annotations.json")),
    ]))
    original = registry._path("example").read_bytes()
    saved = send(type="panel", id="node:lap")
    assert registry._path("example").read_bytes() == original
    copy = saved.copies[0]
    assert copy.source_ref == str(source)
    assert saved.annotation("lap").source_ref == copy.id
    assert copy.output_key == key
    assert shared.get_store().dataset_path(key) == location

    def annotate(output, session_key, sessions):
        assert session_key == key and sessions == ["drive"]
        segment = shared.AnnotatedSegment(
            id="left", labels=["MSP"], start_index=0, end_index=1, segment_length=1,
        )
        shared.save_annotations("drive", [segment], output, silent=True)

    monkeypatch.setattr(manual, "render_manual_annotation", annotate)
    app.button(key="open_ann_lap").click().run()
    assert not app.exception
    app.button(key="back_to_pipeline").click().run()
    app.button(key="del_ann_lap").click().run()
    saved = send(type="panel", id=f"node:{copy.id}")
    assert saved.copies == [copy]
    assert saved.annotations == []
    assert app.button(key=f"source_copy_{copy.id}").label == "Update from source"
    app.button(key=f"source_copy_{copy.id}").click().run()
    assert not app.exception
    assert shared.get_store().get_document(key, "drive") == [{"speed": 100}, {"speed": 130}]
    assert json.loads(source.read_text()) == [{"speed": 120}, {"speed": 130}]

    from training.storage import get_shared_telemetry_store

    monkeypatch.setenv("TELEMETRY_STORE_DIR", str(shared.get_store().store_dir))
    fresh_store = get_shared_telemetry_store.__wrapped__()
    assert fresh_store.dataset_path(key) == location
