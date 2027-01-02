"""Validate an explicit connection change before altering a pipeline manifest."""

from dataclasses import replace
from pathlib import Path
from typing import Any

from training.pipelines.manifest import node_kinds
from training.pipelines.manifest.dataset_structure import check_input_dataset
from training.pipelines.manifest.models import (
    AnnotationNode, DatasetCopyNode, DatasetNode, Pipeline, TrainingNode, annotation_paths_overlap,
)


def dataset_producers(pipeline: Pipeline) -> dict[str, AnnotationNode | DatasetCopyNode | DatasetNode]:
    # In-place editors and coworkers share a dataset. Only the owner can
    # stand in for a literal dataset key. Explicit node IDs take precedence.
    nodes = pipeline.dataset_nodes
    producers = {n.output_key: n for n in pipeline.annotations if n.output_key and n.has_separate_output}
    producers.update((copy.output_key, copy) for copy in pipeline.copies)
    producers.update((dataset.output_key, dataset) for dataset in pipeline.datasets)
    producers.update((f"{item.id}.output", item) for item in nodes)
    producers.update((item.id, item) for item in nodes)
    return producers


def check_compatibility(store: Any, key: str | None, node: AnnotationNode | TrainingNode) -> None:
    spec = node_kinds.get(node.kind)
    result = check_input_dataset(store, key, spec)
    if result.status != "compatible":
        issue = result.message or next(iter(result.issues.values()), "")
        raise ValueError(f"Input for {spec.display} is {result.status}. {issue}")


def _check_distinct_output(store: Any, location: Path, *inputs: str | None) -> None:
    if any(
        annotation_paths_overlap(location, store.dataset_path(key))
        for key in inputs if key
    ):
        raise ValueError("The output location overlaps the input dataset.")


def _check_cycle(pipeline: Pipeline, producers: dict, target_id: str, ref: str | None) -> None:
    pending = [ref]
    seen = set()
    while pending:
        upstream = producers.get(pending.pop())
        if not upstream or upstream.id in seen:
            continue
        if upstream.id == target_id:
            raise ValueError("This connection would create a cycle.")
        seen.add(upstream.id)
        if isinstance(upstream, DatasetNode):
            pending.extend(writer.id for writer in pipeline.dataset_writers(upstream))
        else:
            pending.append(upstream.source_ref)


def check_writer_location(pipeline: Pipeline, store: Any, node: AnnotationNode, location: Path) -> None:
    copy = pipeline.input_copy(node)
    original = pipeline.effective_input_key(copy) if copy else None
    _check_distinct_output(store, location, pipeline.effective_input_key(node), original)


def set_output_dataset(
    pipeline: Pipeline, store: Any, node: AnnotationNode, dataset: DatasetNode | None,
) -> None:
    """Bind one writer to a shared folder without moving any existing files."""
    if not node.has_separate_output:
        raise ValueError("Only annotations with a separate output can write to a Dataset node.")
    key = dataset.output_key if dataset else ""
    if node.output_key == key:
        return
    if dataset:
        _check_cycle(pipeline, dataset_producers(pipeline), dataset.id, node.id)
        # A writer may also feed another writer, directly or through a copy.
        proposed = replace(pipeline, annotations=[
            replace(item, output_key=key) if item.id == node.id else item
            for item in pipeline.annotations
        ])
        for writer in proposed.dataset_writers(dataset):
            check_writer_location(proposed, store, writer, store.dataset_path(key))
    node.output_key = key
    node.output_path = node.output_dir = None
    node.protection_reference = None


def _check_dataset_input(
    pipeline: Pipeline, store: Any, node: AnnotationNode | DatasetCopyNode | TrainingNode, *, declared: bool,
) -> None:
    producers = dataset_producers(pipeline)
    declared = declared or node.source_ref in producers
    _check_cycle(pipeline, producers, node.id, node.source_ref)

    effective = pipeline.effective_input_key(node)
    if isinstance(node, DatasetCopyNode):
        _check_distinct_output(store, store.dataset_path(node.output_key), effective)
    elif isinstance(node, AnnotationNode):
        output = pipeline.effective_output_key(node)
        if node.shares_legacy_output and not output:
            raise ValueError("Choose an annotation with a configured shared output.")
        if node.dataset_workflow == "in_place":
            if effective and Path(effective).is_absolute():
                raise ValueError("Direct source paths are read-only. Choose a writable dataset.")
        elif output:
            check_writer_location(pipeline, store, node, store.dataset_path(output))

    # Copies preserve structure. Until a copy exists, inspect its nearest populated source.
    copies = {copy.output_key: copy for copy in pipeline.copies}
    while effective in copies and not store.has_cached_data(effective):
        effective = pipeline.effective_input_key(copies.pop(effective))
    if not effective or not store.has_cached_data(effective):
        if declared:
            return
        raise ValueError("The source dataset is unavailable.")

    if not isinstance(node, DatasetCopyNode):
        check_compatibility(store, effective, node)
        return

    # Validate a replacement against consumers even if the old copy is still populated.
    for consumer in [*pipeline.annotations, *pipeline.trainings]:
        if pipeline.effective_input_key(consumer) == node.output_key:
            if isinstance(consumer, AnnotationNode):
                output = pipeline.effective_output_key(consumer)
                if output:
                    _check_distinct_output(store, store.dataset_path(output), effective)
            check_compatibility(store, effective, consumer)


def set_input(
    pipeline: Pipeline, store: Any, node: AnnotationNode | DatasetCopyNode | TrainingNode, ref: str | None,
    *, declared: bool = False,
) -> None:
    """Connect a new input or disconnect with None. The caller saves the pipeline."""
    if node.source_ref == ref:
        return
    if ref is not None:
        try:
            proposed = replace(node, input_ref=ref) if isinstance(node, TrainingNode) else replace(node, source_ref=ref)
            _check_dataset_input(pipeline, store, proposed, declared=declared)
        except (KeyError, OSError, RuntimeError) as exc:
            raise ValueError(f"Could not verify the input dataset. {exc}") from exc
    if isinstance(node, TrainingNode):
        node.input_ref = ref or ""
        return
    node.source_ref = ref
    node.protection_reference = None
    if isinstance(node, DatasetCopyNode):
        node.legacy_output_key = None
        node.filename = (
            store.dataset_path(node.output_key).name
            if ref is None and store.is_file_dataset(node.output_key) else None
        )
