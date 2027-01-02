"""Read-only preflight checks for a proposed annotation component."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from training.pipelines.manifest import node_kinds
from training.pipelines.manifest.dataset_structure import DatasetCompatibility, check_input_dataset
from training.pipelines.manifest.models import (
    MODE_COWORKER,
    MODE_SECONDARY_WORKER,
    MODE_SOURCE,
    AnnotationNode,
    Pipeline,
    annotation_paths_overlap,
)


@dataclass(frozen=True)
class AnnotationCreationSafetyResult:
    errors: tuple[str, ...] = ()
    input_compatibility: DatasetCompatibility | None = None

    @property
    def safe(self) -> bool:
        return not self.errors


class AnnotationCreationSafetyCheck:
    """Validate a new node before modifying or saving its pipeline."""

    def __init__(self, pipeline: Pipeline, store: Any) -> None:
        self.pipeline = pipeline
        self.store = store

    def check(self, node: AnnotationNode, *, allow_disconnected: bool = False) -> AnnotationCreationSafetyResult:
        errors: list[str] = []
        if not node.id or not (node.name or "").strip():
            errors.append("An annotation name and id are required.")
        if any(
            existing.id == node.id
            or (
                existing.name and node.name
                and existing.name.strip().casefold() == node.name.strip().casefold()
            )
            for existing in [*self.pipeline.dataset_nodes, *self.pipeline.trainings]
        ):
            errors.append(f"A node named `{node.name}` (id `{node.id}`) already exists.")
        try:
            spec = node_kinds.get(node.kind)
        except KeyError:
            spec = None
        if spec is None or spec.category != "annotation":
            errors.append("Choose a registered annotation Kind.")
        if node.mode not in (MODE_SOURCE, MODE_SECONDARY_WORKER, MODE_COWORKER):
            errors.append("Choose a valid annotation mode.")
        if not node.source_ref and not (allow_disconnected and node.mode == MODE_SOURCE):
            errors.append("Choose an input dataset.")
        # Node IDs take precedence over dataset keys when resolving references.
        # Adding one must not redirect any existing or pending input.
        refs = [
            node.source_ref,
            *(n.source_ref for n in self.pipeline.dataset_nodes),
            *(n.input_ref for n in self.pipeline.trainings),
        ]
        if node.id and any(ref in (node.id, f"{node.id}.output") for ref in refs):
            errors.append("Choose a different name: this node id conflicts with an input dataset reference.")
        if errors or spec is None or not node.source_ref:
            return AnnotationCreationSafetyResult(tuple(errors))

        if node.shares_legacy_output and self.pipeline._resolve_target(node) is None:
            return AnnotationCreationSafetyResult(("The target annotation could not be resolved.",))

        input_key = self.pipeline.effective_input_key(node)
        if spec.dataset_workflow == "in_place" and input_key and Path(input_key).is_absolute():
            return AnnotationCreationSafetyResult((
                "Choose a writable input dataset. Direct source paths are read-only.",
            ))
        if node.shares_legacy_output:
            self._check_shared_output(node, input_key, errors)

        copy = self.pipeline.input_copy(node)
        if copy and not self.store.has_cached_data(input_key):
            input_key = self.pipeline.effective_input_key(copy)
            if not input_key and allow_disconnected:
                return AnnotationCreationSafetyResult(tuple(errors))
        if allow_disconnected and any(d.output_key == input_key for d in self.pipeline.datasets):
            if not self.store.has_cached_data(input_key):
                return AnnotationCreationSafetyResult(tuple(errors))
        compatibility = check_input_dataset(self.store, input_key, spec)
        if compatibility.status == "incompatible":
            errors.append(f"Input structure is incompatible with {spec.display}.")
        elif compatibility.status == "unavailable":
            errors.append("Input structure could not be checked. " + compatibility.message)
        return AnnotationCreationSafetyResult(tuple(errors), compatibility)

    def _check_shared_output(
        self, node: AnnotationNode, input_key: str | None, errors: list[str],
    ) -> None:
        output_key = self.pipeline.effective_output_key(node)
        if not output_key:
            errors.append("Configure the target annotation's shared output before creating a coworker.")
            return
        # A coworker must not write over either the effective input or the
        # original source of its target's private input copy.
        copy = self.pipeline.input_copy(node)
        original_key = self.pipeline.effective_input_key(copy) if copy else None
        try:
            output_path = self.store.dataset_path(output_key)
            if any(
                annotation_paths_overlap(output_path, self.store.dataset_path(key))
                for key in (input_key, original_key) if key
            ):
                errors.append("The shared output location overlaps the input dataset.")
        except (OSError, RuntimeError, ValueError) as exc:
            errors.append(f"Could not verify the shared output location: {exc}")
