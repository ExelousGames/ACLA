import unittest
from tempfile import TemporaryDirectory

from training.pipelines.manifest.models import AnnotationNode, DatasetCopyNode, DatasetNode, Pipeline, TrainingNode
from training.pipelines.training.config import TrainingPipelineConfig
from training.storage import JsonTelemetryStore
from ui.segment_tabs.components.workflow_graph import build_graph, connect


class WorkflowGraphTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = JsonTelemetryStore(directory.name)
        self.store.save_document("raw_sessions", "session", [{"speed": 100}])
        self.lap = AnnotationNode(id="lap", name="First lap", kind="lap", output_key="laps", source_ref="raw_sessions")
        self.detail = AnnotationNode(id="detail", kind="detailed", source_ref="laps", output_key="old")
        self.model = TrainingNode(id="model", kind="classifier", input_ref="detail")
        self.pipeline = Pipeline(id="test", annotations=[self.lap, self.detail], trainings=[self.model])

    def graph(self):
        return build_graph(self.pipeline, self.store, ["raw_sessions", "raw_sessions", "laps", "old"])

    def test_projection_resolves_producers_and_preserves_in_place_outputs_as_sources(self):
        graph = self.graph()
        data, old, lap, detail, model = [n for n in graph if n["kind"] not in ("prepare", "preparation")]
        self.assertEqual(data["name"], "Raw Sessions")
        self.assertEqual(data["detail"], "1 file")
        self.assertTrue(data["ready"])
        self.assertEqual(old["id"], "data:old")
        self.assertEqual(lap["name"], "First lap")
        self.assertEqual(lap["input"], "data:raw_sessions")
        self.assertEqual(lap["inputLabel"], "Input")
        self.assertTrue(lap["ready"])
        self.assertEqual(detail["input"], "node:lap")
        self.assertEqual(detail["inputLabel"], "Input")
        self.assertEqual(lap["outputLabel"], "Output")
        self.assertEqual(model["input"], "node:detail")
        self.assertEqual(model["inputLabel"], "Input")
        self.assertFalse(model["ready"])
        self.store.save_document("laps", "session", [{"start_index": 0, "end_index": 1, "labels": []}])
        self.assertTrue(all(node["ready"] for node in self.graph() if node["input"]))

    def test_empty_canvas_has_three_stages_and_a_combined_source(self):
        cleanup, top, enrich, prepare = build_graph(Pipeline(id="empty"), self.store, [])
        self.assertEqual([cleanup["name"], top["name"], enrich["name"]], [
            "Data Cleanup", "Select Top Laps", "Add Expert Features",
        ])
        self.assertEqual(prepare["fixedInputs"], [cleanup["id"], top["id"], enrich["id"]])
        self.assertEqual([cleanup["status"], top["status"], enrich["status"]], ["Not run", "Waiting", "Waiting"])
        self.assertEqual(prepare["id"], "prepare")
        self.assertEqual(prepare["name"], "Prepare data")
        self.assertIsNone(prepare["input"])
        self.assertEqual({item["outputLabel"] for item in (cleanup, top, prepare)}, {"Output"})
        self.assertFalse(prepare["ready"])

    def test_dataset_accepts_multiple_writers_and_feeds_readers_by_id_or_key(self):
        self.pipeline.datasets.append(DatasetNode(id="shared", output_key="results"))
        batch = AnnotationNode(id="batch", kind="batch_lap", source_ref="other_sessions")
        self.pipeline.annotations.append(batch)
        for writer in ("node:lap", "node:batch"):
            connect(self.pipeline, self.store, self.graph(), "node:shared", writer)
        connect(self.pipeline, self.store, self.graph(), "node:detail", "node:shared")
        self.model.input_ref = "results"
        restored = Pipeline.from_dict(self.pipeline.to_dict())
        items = {n["id"]: n for n in build_graph(restored, self.store, ["results"])}
        self.assertNotIn("data:results", items)
        self.assertEqual(items["node:shared"]["inputs"], ["node:lap", "node:batch"])
        self.assertEqual(items["node:detail"]["input"], "node:shared")
        self.assertEqual(items["node:model"]["input"], "node:shared")
        self.assertEqual(restored.effective_output_key(restored.annotation("detail")), "results")
        self.assertEqual(restored.effective_input_key(restored.annotation("batch")), "other_sessions")
        self.assertEqual(restored.effective_input_key(restored.annotation("lap")), "raw_sessions")
        connect(self.pipeline, self.store, self.graph(), "node:shared", None, writer="node:lap")
        self.assertIsNone(self.pipeline.effective_output_key(self.lap))
        self.assertEqual(self.pipeline.effective_output_key(batch), "results")
        self.assertEqual(self.pipeline.effective_input_key(self.detail), "results")

    def test_dataset_rejects_invalid_writers_and_cycles_in_either_direction(self):
        self.pipeline.datasets.append(DatasetNode(id="shared", output_key="results"))
        self.pipeline.copies.append(DatasetCopyNode(id="copy", output_key="snapshot", source_ref="shared"))
        self.lap.source_ref = "copy"
        before = self.pipeline.to_dict()
        for source in ("node:lap", "node:detail", "node:copy", "data:raw_sessions", "prepare", None):
            with self.subTest(source=source), self.assertRaises(ValueError):
                connect(self.pipeline, self.store, self.graph(), "node:shared", source)
            self.assertEqual(self.pipeline.to_dict(), before)

        self.lap.source_ref = "raw_sessions"
        connect(self.pipeline, self.store, self.graph(), "node:shared", "node:lap")
        with self.assertRaisesRegex(ValueError, "cycle"):
            connect(self.pipeline, self.store, self.graph(), "node:lap", "node:copy")
        self.assertEqual(self.lap.source_ref, "raw_sessions")

    def test_dataset_cannot_make_an_existing_writer_overwrite_its_input(self):
        self.pipeline.datasets.append(DatasetNode(id="shared", output_key="results"))
        self.pipeline.annotations.append(AnnotationNode(id="later", kind="lap", source_ref="lap"))
        connect(self.pipeline, self.store, self.graph(), "node:shared", "node:later")
        with self.assertRaisesRegex(ValueError, "overlap"):
            connect(self.pipeline, self.store, self.graph(), "node:shared", "node:lap")
        self.assertEqual(self.lap.output_key, "laps")

    def test_preparation_stages_expose_their_workspace_outputs(self):
        cfg = TrainingPipelineConfig()
        for node_id, key in (
            ("prepare:cleanup", cfg.processed_session_data_cache_key),
            ("prepare:top_laps", cfg.top_laps_cache_key),
        ):
            self.store.save_document(key, "session", [{"speed": 100}])
            graph = build_graph(self.pipeline, self.store, self.store.list_cache_keys())
            items = {item["id"]: item for item in graph}
            self.assertNotIn(f"data:{key}", items)
            self.assertTrue(items[node_id]["ready"])
            connect(self.pipeline, self.store, graph, "node:lap", node_id)
            self.assertEqual(self.lap.source_ref, key)
        self.assertEqual(items["prepare:enrich"]["status"], "Not run")

    def test_prepare_output_can_be_wired_before_and_after_enrichment(self):
        key = TrainingPipelineConfig().enriched_sessions_cache_key
        copy = DatasetCopyNode(id="copy", output_key="snapshot")
        self.pipeline.copies.append(copy)
        connect(self.pipeline, self.store, self.graph(), "node:copy", "prepare")
        self.assertEqual(copy.source_ref, key)
        self.store.save_document(key, "session", [{"speed": 100}])
        connect(self.pipeline, self.store, self.graph(), "node:lap", "prepare")
        self.assertEqual(self.lap.source_ref, key)
        graph = {item["id"]: item for item in build_graph(self.pipeline, self.store, [key])}
        self.assertNotIn(f"data:{key}", graph)
        self.assertTrue(graph["prepare"]["ready"])
        self.assertEqual(graph["node:lap"]["input"], "prepare")
        self.assertEqual(graph["node:copy"]["input"], "prepare")
        connect(self.pipeline, self.store, self.graph(), "node:lap", None)
        self.assertIsNone(self.lap.source_ref)

    def test_copy_has_its_own_ports_and_output_readiness(self):
        copy = DatasetCopyNode(id="copy", name="Practice", output_key="snapshot")
        self.pipeline.copies.append(copy)
        initial = {item["id"]: item for item in self.graph()}
        self.assertEqual(initial["node:copy"]["status"], "Connect input")
        connect(self.pipeline, self.store, self.graph(), "node:copy", "data:raw_sessions")
        connect(self.pipeline, self.store, self.graph(), "node:lap", "node:copy")
        self.assertEqual(copy.source_ref, "raw_sessions")
        self.assertEqual(self.lap.source_ref, "copy")
        graph = {item["id"]: item for item in self.graph()}
        card = graph["node:copy"]
        self.assertEqual(card["kind"], "copy")
        self.assertEqual(card["name"], "Practice")
        self.assertEqual(card["input"], "data:raw_sessions")
        self.assertEqual(card["inputLabel"], "Input")
        self.assertEqual(card["outputLabel"], "Output")
        self.assertEqual(card["status"], "Copy input")
        self.assertEqual(graph["node:lap"]["input"], "node:copy")
        self.assertFalse(graph["node:lap"]["ready"])
        self.store.save_document("snapshot", "session", [{"speed": 100}])
        for ref in ("copy", "copy.output", "snapshot"):
            self.lap.source_ref = ref
            graph = {item["id"]: item for item in build_graph(self.pipeline, self.store, [ref])}
            self.assertNotIn(f"data:{ref}", graph)
            self.assertTrue(graph["node:copy"]["ready"])
            self.assertTrue(graph["node:lap"]["ready"])
            self.assertEqual(graph["node:lap"]["input"], "node:copy")

    def test_copy_accepts_upstream_outputs_and_can_be_disconnected(self):
        first = DatasetCopyNode(id="first", output_key="snapshot")
        second = DatasetCopyNode(id="second", output_key="second_snapshot")
        self.pipeline.copies.extend([first, second])
        connect(self.pipeline, self.store, self.graph(), "node:first", "node:lap")
        connect(self.pipeline, self.store, self.graph(), "node:second", "node:first")
        self.assertEqual(first.source_ref, "lap")
        self.assertEqual(second.source_ref, "first")
        connect(self.pipeline, self.store, self.graph(), "node:first", None)
        self.assertIsNone(first.source_ref)

    def test_external_input_and_missing_training_kind(self):
        self.lap.source_ref = str(self.store.dataset_path("raw_sessions"))
        self.model.kind = "removed"
        graph = {item["id"]: item for item in self.graph()}
        self.assertIn("data:" + self.lap.source_ref, graph)
        self.assertFalse(graph["node:model"]["ready"])
        self.assertIn("removed", graph["node:model"]["detail"])

    def test_training_only_source_survives_reload_without_a_store_listing(self):
        self.model.input_ref = str(self.store.dataset_path("external"))
        restored = Pipeline.from_dict(self.pipeline.to_dict())
        items = {n["id"]: n for n in build_graph(restored, self.store, [])}
        source_id = "data:" + self.model.input_ref
        self.assertEqual(items[source_id]["outputLabel"], "Output")
        self.assertEqual(items["node:model"]["input"], source_id)

    def test_preparation_data_is_checked_independently_of_port_labels(self):
        graph = self.graph()
        for node in graph:
            if node["outputLabel"]:
                node["outputLabel"] = "Anything"
        connect(self.pipeline, self.store, graph, "node:detail", "prepare")
        key = TrainingPipelineConfig().enriched_sessions_cache_key
        self.assertEqual(self.detail.source_ref, key)
        self.store.save_document(key, "session", [{"speed": 100}])
        with self.assertRaisesRegex(ValueError, "incompatible"):
            connect(self.pipeline, self.store, graph, "node:model", "prepare")
        self.store.save_document(key, "session", [{
            "start_index": 0, "end_index": 1, "labels": ["MSP"], "telemetry_data": [{"speed": 100}],
        }])
        connect(self.pipeline, self.store, graph, "node:model", "prepare")
        self.assertEqual(self.model.input_ref, key)

    def test_legacy_output_reference_does_not_create_a_second_data_port(self):
        self.detail.source_ref = "lap.output"
        graph = build_graph(self.pipeline, self.store, ["lap.output"])
        self.assertNotIn("data:lap.output", {item["id"] for item in graph})
        self.assertEqual(next(item["input"] for item in graph if item["id"] == "node:detail"), "node:lap")

    def test_rewire_and_disconnect(self):
        self.lap.source_ref = None
        connect(self.pipeline, self.store, self.graph(), "node:lap", "data:raw_sessions")
        self.assertEqual(self.lap.source_ref, "raw_sessions")
        connect(self.pipeline, self.store, self.graph(), "node:model", "node:lap")
        self.assertEqual(self.model.input_ref, "lap")
        for target in ("node:detail", "node:model"):
            connect(self.pipeline, self.store, self.graph(), target, None)
        self.assertIsNone(self.detail.source_ref)
        self.assertEqual(self.model.input_ref, "")
        connect(self.pipeline, self.store, self.graph(), "node:detail", "node:lap")
        self.assertEqual(self.detail.source_ref, "lap")

    def test_invalid_edges_leave_manifest_unchanged(self):
        self.pipeline.copies.append(DatasetCopyNode(id="copy", output_key="snapshot", source_ref="lap"))
        before = self.pipeline.to_dict()
        for target, source in (
            ("node:copy", "node:model"), ("node:lap", "node:copy"),
            ("node:detail", "data:raw_sessions"), ("node:lap", "node:detail"),
            ("node:model", "data:raw_sessions"), ("data:raw_sessions", "node:lap"),
            ("prepare", "node:lap"), ("prepare:top_laps", None), ("node:lap", "prepare:enrich"),
            ("node:lap", "node:model"), ("node:missing", None), ("node:lap", "data:/missing"),
            ([], None), ("node:detail", {}),
        ):
            with self.subTest(target=target, source=source), self.assertRaises(ValueError):
                connect(self.pipeline, self.store, self.graph(), target, source)
            self.assertEqual(self.pipeline.to_dict(), before)

    def test_deleted_endpoints_cannot_be_reconnected(self):
        stale = self.graph()
        self.pipeline.annotations.remove(self.lap)
        with self.assertRaises(ValueError):
            connect(self.pipeline, self.store, stale, "node:detail", "node:lap")
        with self.assertRaises(ValueError):
            connect(self.pipeline, self.store, stale, "node:lap", None)
