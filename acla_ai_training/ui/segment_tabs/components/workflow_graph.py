"""Translate pipeline references to canvas ports and back."""

from functools import cache
from pathlib import Path
from typing import Any

from training.pipelines.manifest import node_kinds
from training.pipelines.manifest.models import AnnotationNode, DatasetCopyNode, DatasetNode, Pipeline, TrainingNode
from training.pipelines.training.config import TrainingPipelineConfig

from .data_preparation import preparation_steps
from .workflow_connections import dataset_producers, set_input, set_output_dataset


def build_graph(
    pipeline: Pipeline, store: Any, sources: list[str], *, workspace: Path | None = None,
) -> list[dict]:
    producers = {key: f"node:{node.id}" for key, node in dataset_producers(pipeline).items()}

    @cache
    def count(key: str | None) -> int:
        try:
            metadata = store.get_cache_metadata(key) if key else None
        except (OSError, ValueError):
            return 0
        return metadata.document_count if metadata else 0

    def files(key: str) -> str:
        total = count(key)
        return "1 file" if total == 1 else f"{total:,} files"

    graph = []
    default_workspace = store.store_dir.resolve()
    workspace = workspace or default_workspace
    steps = preparation_steps(TrainingPipelineConfig())
    for number, step in enumerate(steps, 1):
        combined = step.stage == "all"
        path = str(workspace / step.output_key)
        key = step.output_key
        if workspace != default_workspace or key in producers or store.dataset_path(key).resolve() != Path(path):
            key = path
        ready = bool(count(path))
        waiting = any(not count(str(workspace / required)) for required in step.requires)
        # Enrichment and the full run write the same dataset. Give it one port.
        output_label = "" if step.stage == "enrich" else "Output"
        if output_label:
            producers[key] = step.node_id
            producers[path] = step.node_id
        graph.append({
            "id": step.node_id, "kind": "prepare" if combined else "preparation",
            "name": step.name, "detail": "Run all 3 stages" if combined else f"Step {number} · {files(path)}",
            "input": None, "inputLabel": "", "outputLabel": output_label, "outputKey": key,
            "fixedInputs": [s.node_id for s in steps if s.stage != "all"] if combined else None,
            "status": "Ready" if ready else "Waiting" if waiting else "Not run",
            "ready": ready, "tooltip": f"{step.description}\nOutput: {path} · {files(path)}",
        })

    referenced = [node.source_ref for node in pipeline.nodes]
    for key in [*sources, *referenced]:
        if not key or key in producers:
            continue
        producers[key] = f"data:{key}"
        name = Path(key).name.removesuffix(".json").replace("_", " ").replace("-", " ").strip()
        graph.append({
            "id": producers[key], "kind": "dataset", "name": name.title() or key,
            "detail": files(key), "input": None, "inputLabel": "", "outputLabel": "Output",
            "status": "Ready" if count(key) else "No data", "ready": bool(count(key)), "tooltip": key,
        })

    for node in pipeline.nodes:
        if isinstance(node, DatasetNode):
            key = node.output_key
            writers = [f"node:{writer.id}" for writer in pipeline.dataset_writers(node)]
            graph.append({
                "id": f"node:{node.id}", "kind": "dataset", "name": node.name or node.id,
                "detail": f"Dataset · {files(key)}", "input": None, "inputs": writers,
                "inputLabel": "Input", "outputLabel": "Output",
                "status": "Ready" if count(key) else "Empty", "ready": bool(count(key)),
                "tooltip": f"Folder: {store.dataset_path(key)}\nConnected outputs: {len(writers)}",
            })
            continue
        annotation = isinstance(node, AnnotationNode)
        copy = isinstance(node, DatasetCopyNode)
        training = isinstance(node, TrainingNode)
        edits_input = annotation and node.dataset_workflow == "in_place"
        ref = node.source_ref
        effective = pipeline.effective_input_key(node)
        output = None if training else pipeline.effective_output_key(node)
        try:
            spec = None if copy else node_kinds.get(node.kind)
        except KeyError:
            spec = None
        if copy:
            kind = "copy"
            detail = "Dataset Copy"
        else:
            kind = "annotation" if annotation else "training"
            detail = spec.display if spec else f"Unavailable · {node.kind}"
        if not copy and not spec:
            status = "Unavailable"
        elif ref not in producers:
            status = "Connect input"
        elif not training and not edits_input and not output:
            status = "Set output"
        elif edits_input and effective and Path(effective).is_absolute():
            status = "Read-only"
        elif count(output if copy else effective):
            status = "Ready"
        elif copy and count(effective):
            status = "Copy input"
        else:
            status = "No data"
        tooltip = f"Input: {effective or ref or 'None'}"
        if output:
            tooltip += f"\nOutput: {output} · {files(output)}"
        graph.append({
            "id": f"node:{node.id}", "kind": kind,
            "name": node.name or (detail if copy or spec else node.id), "detail": detail,
            "input": producers.get(ref),
            "inputLabel": "Input", "outputLabel": "" if training else "Output",
            "status": status, "ready": status == "Ready", "tooltip": tooltip,
        })
    return graph


def connect(
    pipeline: Pipeline, store: Any, graph: list[dict], target: str, source: str | None,
    *, writer: str | None = None,
) -> None:
    """Apply a canvas edit to the manifest. The caller saves successful changes."""
    ports = {item["id"]: item for item in graph}
    if not isinstance(target, str) or target not in ports or not ports[target]["inputLabel"]:
        raise ValueError("Choose an input port.")
    if source is not None and (not isinstance(source, str) or source not in ports or not ports[source]["outputLabel"]):
        raise ValueError("Choose an output port.")
    try:
        target_id = target.removeprefix("node:")
        node = pipeline.training(target_id) if ports[target]["kind"] == "training" else pipeline.dataset_node(target_id)
        if isinstance(node, DatasetNode):
            if source is None:
                if not isinstance(writer, str) or writer not in ports[target]["inputs"]:
                    raise ValueError("Choose the output to disconnect.")
                annotation = pipeline.annotation(writer.removeprefix("node:"))
                if annotation.output_key != node.output_key:
                    raise ValueError("This output is no longer connected to the dataset.")
            else:
                if ports[source]["kind"] != "annotation":
                    raise ValueError("Connect a separate annotation output to this Dataset node.")
                annotation = pipeline.annotation(source.removeprefix("node:"))
            set_output_dataset(pipeline, store, annotation, node if source else None)
            return
        ref = None
        if source is not None:
            if "outputKey" in ports[source]:
                ref = ports[source]["outputKey"]
            elif source.startswith("data:"):
                ref = source.removeprefix("data:")
            else:
                ref = pipeline.dataset_node(source.removeprefix("node:")).id
    except KeyError as exc:
        raise ValueError("A selected workflow node no longer exists.") from exc
    set_input(pipeline, store, node, ref, declared=source is not None and "outputKey" in ports[source])
