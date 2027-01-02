from __future__ import annotations

import json
from types import SimpleNamespace

from training.pipelines.manifest.models import (
    AnnotationNode,
    Pipeline,
    register_annotation_copies,
    register_annotation_outputs,
)
from training.pipelines.manifest.node_kinds import get
from training.pipelines.manifest.source_copy import count_source_edits, sync_source_copy
from training.pipelines.manifest.source_row_policy import ANNOTATED_SEGMENT_ROWS, IN_PLACE_SEGMENT_ROWS
from training.storage import JsonTelemetryStore
from ui.segment_tabs import shared


def configure(monkeypatch, store, node, *, row_policy=None):
    pipeline = Pipeline.from_dict({"id": "test", "version": 1, "annotations": [node.to_dict()]})
    pipeline = Pipeline.from_dict(pipeline.to_dict())
    register_annotation_outputs(pipeline, store)
    register_annotation_copies(pipeline, store)
    copy_key = pipeline.effective_input_key(pipeline.annotation(node.id))
    row_policy = row_policy or get(node.kind).source_row_policy
    context = shared.SourceEditContext(node.output_key, copy_key, row_policy)
    monkeypatch.setattr(shared, "get_store", lambda: store)
    monkeypatch.setattr(shared, "st", SimpleNamespace(session_state={"annotation_source_edit": context}))
    return context


def refresh(store, node, context):
    return sync_source_copy(
        store,
        source_key=node.source_ref,
        copy_key=context.copy_key,
        output_key=node.output_key,
    )


def test_folder_refresh_keeps_edited_file_after_its_annotation_is_deleted(monkeypatch, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    edited_path = source / "edited.json"
    untouched_path = source / "untouched.json"
    original = b'{"data":[{"sample":1},{"sample":2}],"custom_metadata":{"test":true}}\n'
    edited_path.write_bytes(original)
    untouched_path.write_text('[{"sample":3}]')
    output = tmp_path / "output.json"
    node = AnnotationNode(
        id="lap", kind="lap", source_ref=str(source),
        output_key="annotations", output_path=str(output),
    )
    store = JsonTelemetryStore(tmp_path / "store")
    context = configure(monkeypatch, store, node)

    assert refresh(store, node, context).chunks_copied == 2
    assert (store.dataset_path(context.copy_key) / edited_path.name).read_bytes() == original
    segment = shared.AnnotatedSegment(
        id="changed", labels=["MSP"], segment_length=1, start_index=0, end_index=1,
    )
    shared.save_annotations("edited", [segment], node.output_key, silent=True)
    assert output.is_file()
    assert store.list_document_ids(node.output_key) == ["edited"]
    shared.save_annotations("edited", [], node.output_key, silent=True)
    assert not store.has_cached_data(node.output_key)
    assert count_source_edits(store, context.copy_key) == 1

    edited_path.write_text('[{"sample":10}]')
    untouched_path.write_text('[{"sample":30}]')
    (source / "new.json").write_text('[{"sample":40}]')
    store = JsonTelemetryStore(tmp_path / "store")
    context = configure(monkeypatch, store, node)
    summary = refresh(store, node, context)
    assert (summary.rows_preserved, summary.chunks_updated, summary.chunks_copied) == (1, 1, 1)
    assert (store.dataset_path(context.copy_key) / edited_path.name).read_bytes() == original
    assert store.get_document(context.copy_key, "untouched") == [{"sample": 30}]
    assert store.get_document(context.copy_key, "new") == [{"sample": 40}]


def test_single_file_with_segment_row_policy_preserves_only_the_changed_segment(monkeypatch, tmp_path):
    def segment(identity, start, speed):
        return shared.AnnotatedSegment(
            id=identity, labels=["MSP"], segment_length=1, start_index=start, end_index=start + 1,
            chunk_index="source", telemetry_data=[{"speed": speed}],
        )

    source = tmp_path / "source.json"
    left, right = segment("left", 0, 10), segment("right", 1, 20)
    source.write_text(json.dumps([left.to_dict(), right.to_dict()]))
    node = AnnotationNode(
        id="lap", kind="lap", source_ref=str(source),
        output_key="annotations", output_path=str(tmp_path / "output"),
    )
    store = JsonTelemetryStore(tmp_path / "store")
    context = configure(monkeypatch, store, node, row_policy=ANNOTATED_SEGMENT_ROWS)
    assert refresh(store, node, context).chunks_copied == 1
    assert store.dataset_path(context.copy_key).read_bytes() == source.read_bytes()

    left.notes = "Preserve this range"
    shared.save_annotations("source", [left, right], node.output_key, silent=True)
    assert count_source_edits(store, context.copy_key) == 1
    source.write_text(json.dumps([segment("right", 1, 200).to_dict(), segment("left", 0, 100).to_dict()]))

    summary = refresh(store, node, context)
    assert (summary.rows_preserved, summary.chunks_updated) == (1, 1)
    rows = store.get_document(context.copy_key, "source")
    assert [row["id"] for row in rows] == ["right", "left"]
    assert [row["telemetry_data"][0]["speed"] for row in rows] == [200, 10]
    assert store.get_document(node.output_key, "source")[0]["notes"] == "Preserve this range"


def test_single_telemetry_file_protects_only_samples_in_edited_ranges(monkeypatch, tmp_path):
    source = tmp_path / "samples.json"
    source.write_text('[{"sample":1},{"sample":2},{"sample":3}]')
    node = AnnotationNode(id="lap", kind="lap", source_ref=str(source), output_key="annotations")
    store = JsonTelemetryStore(tmp_path / "store")
    context = configure(monkeypatch, store, node)
    refresh(store, node, context)
    segment = shared.AnnotatedSegment(
        id="changed", labels=["MSP"], segment_length=1, start_index=1, end_index=2,
    )
    shared.save_annotations("samples", [segment], node.output_key, silent=True)
    source.write_text('[{"sample":10},{"sample":20},{"sample":30}]')

    assert refresh(store, node, context).rows_preserved == 1
    assert store.get_document(context.copy_key, "samples") == [
        {"sample": 10}, {"sample": 2}, {"sample": 30},
    ]


def test_copy_refresh_keeps_in_place_additions_and_deletions(monkeypatch, tmp_path):
    def segment(identity, start):
        return shared.AnnotatedSegment(
            id=identity, labels=["MSP"], segment_length=1, start_index=start, end_index=start + 1,
            chunk_index="source", telemetry_data=[{"speed": 100}],
        )

    source = tmp_path / "source.json"
    left, right, added = segment("left", 0), segment("right", 1), segment("added", 2)
    source.write_text(json.dumps([left.to_dict(), right.to_dict()]))
    store = JsonTelemetryStore(tmp_path / "store")
    store.register_path("copy", tmp_path / "copy" / source.name)
    args = dict(source_key=str(source), copy_key="copy")
    sync_source_copy(store, **args)
    context = shared.SourceEditContext("copy", "copy", IN_PLACE_SEGMENT_ROWS)
    monkeypatch.setattr(shared, "get_store", lambda: store)
    monkeypatch.setattr(shared, "st", SimpleNamespace(session_state={"annotation_source_edit": context}))
    shared.save_annotations("source", [right, added], "copy", silent=True)

    right.notes = "Updated upstream"
    source.write_text(json.dumps([left.to_dict(), right.to_dict()]))
    sync_source_copy(store, **args)
    rows = store.get_document("copy", "source")
    assert [row["id"] for row in rows] == ["right", "added"]
    assert rows[0]["notes"] == "Updated upstream"
    shared.save_annotations("source", [], "copy", silent=True)
    sync_source_copy(store, **args)
    assert store.get_document("copy", "source") == []


def test_component_can_define_rows_for_another_json_shape(tmp_path):
    from training.pipelines.manifest.source_copy import mark_source_edit
    from training.pipelines.manifest.source_row_policy import SourceRowPolicy

    policy = SourceRowPolicy(
        rows=lambda payload: list(payload.items()),
        replace_rows=lambda _payload, rows: dict(rows),
        identity=lambda row, _index: row[0],
        affected=lambda _rows, before, after: {
            key for key in before.keys() | after.keys() if before.get(key) != after.get(key)
        },
    )
    source = tmp_path / "source.json"
    source.write_text('{"a":1,"b":2}')
    store = JsonTelemetryStore(tmp_path / "store")
    store.register_path("copy", tmp_path / "copy" / source.name)
    args = dict(source_key=str(source), copy_key="copy", row_policy=policy)
    sync_source_copy(store, **args)
    mark_source_edit(store, "copy", "source", before={"a": "old"}, after={"a": "new"}, row_policy=policy)

    source.write_text('{"a":10,"b":20,"c":30}')
    assert sync_source_copy(store, **args).rows_preserved == 1
    assert store.get_document("copy", "source") == {"a": 1, "b": 20, "c": 30}


def test_output_configuration_is_on_pipeline_card(monkeypatch, tmp_path):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest
    from training.pipelines.manifest import registry

    ui = Path(__file__).resolve().parents[1] / "ui"
    monkeypatch.syspath_prepend(str(ui))
    from segment_tabs import shared as routed_shared

    monkeypatch.setattr(registry, "_STORAGE_ROOT", tmp_path / "pipelines")
    store = JsonTelemetryStore(tmp_path / "store")
    monkeypatch.setattr(routed_shared, "get_store", lambda: store)
    node = AnnotationNode(id="lap", kind="lap")
    pipeline = Pipeline(id="test", annotations=[node])
    registry.save(pipeline)

    app = AppTest.from_file(str(ui / "segment_annotation_app.py"), default_timeout=20)
    app.session_state["workflow_panel"] = "list"
    app.query_params["pipeline"] = pipeline.id
    app.run()
    assert not app.exception
    assert any(button.label == "Save output" for button in app.button)
    assert next(button for button in app.button if button.label == "Open").disabled

    app.query_params["view"] = "lap"
    app.query_params["node"] = node.id
    app.run()
    assert not app.exception
    assert any("Configure the output dataset on the pipeline card" in warning.value for warning in app.warning)
    assert not any(button.label == "Save output" for button in app.button)

    app.button(key="back_to_pipeline").click().run()
    app.radio(key="output_test_lap_type").set_value("JSON file").run()
    output = tmp_path / "annotations.json"
    app.text_input(key="output_test_lap_path").set_value(str(output)).run()
    app.button(key="output_test_lap_save").click().run()
    assert not app.exception
    configured = registry.load(pipeline.id).annotation(node.id)
    assert configured.output_path == str(output)
    assert store.dataset_path(configured.output_key) == output
