import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from training.pipelines.manifest.models import (
    MODE_COWORKER, AnnotationNode, DatasetCopyNode, Pipeline, TrainingNode, register_annotation_copies,
)
from training.pipelines.manifest.source_copy import sync_source_copy
from training.storage import JsonTelemetryStore
from ui.segment_tabs.components.workflow_connections import set_input


class WorkflowConnectionsTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = JsonTelemetryStore(directory.name)
        self.store.save_document("raw", "session", [{"speed": 100}])
        self.copy = DatasetCopyNode(id="copy", output_key="snapshot", source_ref="raw")
        self.lap = AnnotationNode(id="lap", kind="lap", output_key="laps", source_ref="raw")
        self.detail = AnnotationNode(id="detail", kind="detailed")
        self.model = TrainingNode(id="model", kind="classifier", input_ref="")
        self.pipeline = Pipeline(id="test", copies=[self.copy], annotations=[self.lap, self.detail], trainings=[self.model])

    def assert_rejected(self, node, ref, reason):
        before = self.pipeline.to_dict()
        with self.assertRaisesRegex(ValueError, reason):
            set_input(self.pipeline, self.store, node, ref)
        self.assertEqual(self.pipeline.to_dict(), before)

    def test_training_checks_the_data_for_every_source(self):
        segment = {"start_index": 0, "end_index": 1, "labels": ["MSP"], "telemetry_data": [{"speed": 100}]}
        self.store.save_document("laps", "session", [{"speed": 100}])
        for ref in ("raw", "lap", "laps", "copy"):
            self.assert_rejected(self.model, ref, "incompatible")
        self.assert_rejected(self.model, "missing", "unavailable")

        for key in ("raw", "laps"):
            self.store.save_document(key, "session", [segment])
        for ref in ("raw", "lap", "laps", "copy", "snapshot"):
            set_input(self.pipeline, self.store, self.model, ref)
            self.assertEqual(self.model.input_ref, ref)
        set_input(self.pipeline, self.store, self.model, None)
        self.assertEqual(self.model.input_ref, "")

    def test_training_checks_copy_contents_and_a_replacement_source(self):
        session = {"telemetry_data": [{"speed": 100}], "annotations": []}
        self.model.kind = "segment_cropper"
        self.store.save_document("snapshot", "session", session)
        set_input(self.pipeline, self.store, self.model, "copy")
        self.store.save_document("other", "session", [{"speed": 120}])
        self.assert_rejected(self.copy, "other", "incompatible")
        self.store.save_document("other", "session", session)
        set_input(self.pipeline, self.store, self.copy, "other")
        self.assertEqual(self.copy.source_ref, "other")

    def test_preserve_protection_only_for_unchanged_inputs(self):
        self.copy.protection_reference = {"label": "saved"}
        self.copy.legacy_output_key = "laps"
        set_input(self.pipeline, self.store, self.copy, "raw")
        self.assertEqual(self.copy.protection_reference, {"label": "saved"})
        self.assertEqual(self.copy.legacy_output_key, "laps")
        set_input(self.pipeline, self.store, self.copy, None)
        self.assertIsNone(self.copy.source_ref)
        self.assertIsNone(self.copy.protection_reference)
        self.assertIsNone(self.copy.legacy_output_key)

    def test_declared_outputs_can_be_wired_before_writing_data(self):
        set_input(self.pipeline, self.store, self.detail, "lap")
        self.assertEqual(self.pipeline.effective_output_key(self.detail), "laps")
        set_input(self.pipeline, self.store, self.detail, "laps")
        self.assertEqual(self.detail.source_ref, "laps")

    def test_disconnecting_source_keeps_single_file_copy_readable(self):
        source = Path(self.store.store_dir) / "drive.json"
        source.write_text('[{"speed":100}]')
        set_input(self.pipeline, self.store, self.copy, str(source))
        register_annotation_copies(self.pipeline, self.store)
        sync_source_copy(self.store, source_key=str(source), copy_key="snapshot")
        set_input(self.pipeline, self.store, self.lap, "copy")
        set_input(self.pipeline, self.store, self.copy, None)
        restored = Pipeline.from_dict(self.pipeline.to_dict())
        store = JsonTelemetryStore(self.store.store_dir)
        register_annotation_copies(restored, store)
        key = restored.effective_input_key(restored.annotation("lap"))
        self.assertEqual(store.get_document(key, "drive"), [{"speed": 100}])

    def test_only_declared_outputs_can_be_missing(self):
        self.assert_rejected(self.detail, "missing", "unavailable")
        self.assert_rejected(self.copy, "missing", "unavailable")
        self.lap.output_key = ""
        set_input(self.pipeline, self.store, self.detail, "lap")
        self.assertEqual(self.detail.source_ref, "lap")
        self.assertIsNone(self.pipeline.effective_input_key(self.detail))

    def test_reject_cycles_via_node_id_and_literal_output(self):
        self.assert_rejected(self.lap, "lap", "cycle")
        for ref in ("lap", "laps"):
            self.detail.source_ref = ref
            self.assert_rejected(self.lap, "detail", "cycle")
        for ref in ("copy", "copy.output", "snapshot"):
            self.lap.source_ref = ref
            self.assert_rejected(self.copy, "lap", "cycle")

    def test_check_original_input_before_copy_and_after_source_changes(self):
        self.assert_rejected(self.detail, "copy", "incompatible")
        set_input(self.pipeline, self.store, self.lap, "copy")
        self.assertEqual(self.pipeline.effective_input_key(self.lap), "snapshot")
        self.store.save_document("snapshot", "session", [{"speed": 100}])
        self.store.save_document("bad", "session", [{"telemetry_data": []}])
        self.assert_rejected(self.copy, "bad", "incompatible")
        self.assert_rejected(self.lap, "bad", "incompatible")
        self.assert_rejected(self.detail, "raw", "incompatible")

    def test_reject_read_only_and_overlapping_inputs(self):
        self.assert_rejected(self.detail, str(self.store.dataset_path("raw")), "read-only")
        self.store.register_path("laps", self.store.dataset_path("raw") / "session.json")
        self.assert_rejected(self.lap, str(self.store.dataset_path("raw")), "overlap")
        self.assert_rejected(self.lap, "copy", "overlap")
        self.assert_rejected(self.copy, str(self.store.dataset_path("snapshot")), "overlap")

    def test_legacy_coworker_requires_an_annotation_with_a_shared_output(self):
        helper = AnnotationNode(id="helper", kind="lap", mode=MODE_COWORKER)
        self.pipeline.annotations.append(helper)
        self.assert_rejected(helper, "laps", "annotation")
        self.assert_rejected(helper, "detail", "annotation")
        self.assert_rejected(helper, "copy", "annotation")
        self.lap.source_ref = "copy"
        set_input(self.pipeline, self.store, helper, "lap")
        self.assertEqual(self.pipeline.effective_output_key(helper), "laps")
        self.assertEqual(self.pipeline.effective_input_key(helper), "snapshot")
