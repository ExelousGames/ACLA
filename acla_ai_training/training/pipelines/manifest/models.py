"""Pipeline manifest dataclasses.

An annotation's kind defines how it reads and writes datasets. Legacy
worker settings are retained for components with existing shared datasets.

Training nodes read annotation output via :meth:`Pipeline.resolve_source_key`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from training.pipelines.manifest.node_kinds import DatasetWorkflow, canonicalize, get


MODE_SOURCE = "source"
MODE_SECONDARY_WORKER = "secondary_worker"
MODE_COWORKER = "coworker"
_VALID_MODES = {MODE_SOURCE, MODE_SECONDARY_WORKER, MODE_COWORKER}
_SOURCE_MODE_ALIASES = {"copy", "fork"}
_LEGACY_OUTPUT_SUFFIX = ".output"


def _now_iso() -> str:
    return datetime.now().isoformat()


@dataclass
class AnnotationNode:
    id: str                                          # unique within pipeline (stable ref key)
    kind: str                                        # matches a NodeKindSpec.kind
    output_key: str = ""                             # this annotation's configured output dataset key
    name: Optional[str] = None                       # user-editable display label; falls back to kind.display
    source_ref: Optional[str] = None                 # source: any cache_key or annotation id. Worker modes: target annotation id.
    mode: str = MODE_SOURCE                          # legacy worker wiring
    output_dir: Optional[str] = None                 # parent directory for the output dataset; None uses the default store
    protection_reference: Optional[Dict[str, str]] = None  # legacy source-copy protection for existing manifests
    output_path: Optional[str] = None                # exact folder or JSON file for a custom output

    @property
    def dataset_workflow(self) -> DatasetWorkflow:
        try:
            return get(self.kind).dataset_workflow
        except KeyError:
            return "copy"

    @property
    def shares_legacy_output(self) -> bool:
        return self.mode == MODE_COWORKER and self.dataset_workflow == "copy"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        if self.mode == MODE_SOURCE or self.dataset_workflow in {"in_place", "separate"}:
            del data["mode"]
        return data

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AnnotationNode":
        # Tolerate the legacy schema (had `input_ref`).
        source_ref = d.get("source_ref") or d.get("input_ref")
        # Canonicalize legacy kind strings (parent/children/batch → new names).
        # Tolerate old manifest values, but never preserve copy/fork as
        # active modes.
        raw_mode = d.get("mode")
        if raw_mode in _SOURCE_MODE_ALIASES:
            mode = MODE_SOURCE
        elif raw_mode in _VALID_MODES:
            mode = raw_mode
        elif d.get("coworker_mode"):
            mode = MODE_COWORKER
        elif raw_mode is None:
            mode = MODE_SOURCE
        else:
            raise ValueError(f"Invalid annotation mode for {d['id']!r}: {raw_mode!r}")
        node = cls(
            id=d["id"],
            kind=canonicalize(d["kind"]),
            output_key=d.get("output_key", "") or "",
            name=d.get("name"),
            source_ref=source_ref,
            mode=mode,
            output_dir=d.get("output_dir"),
            protection_reference=d.get("protection_reference"),
            output_path=d.get("output_path"),
        )
        if node.dataset_workflow in {"in_place", "separate"}:
            node.mode = MODE_SOURCE
        return node


@dataclass
class TrainingNode:
    id: str                                          # unique within pipeline (slug of name)
    kind: str                                        # matches a NodeKindSpec.kind
    input_ref: str                                   # annotation id whose output trains the model
    name: Optional[str] = None                       # user-given display label; falls back to kind.display
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainingNode":
        return cls(
            id=d["id"],
            kind=d["kind"],
            input_ref=d["input_ref"],
            name=d.get("name"),
            extra=dict(d.get("extra", {})),
        )


@dataclass
class Pipeline:
    id: str
    version: int = 1
    created_at: str = field(default_factory=_now_iso)
    annotations: List[AnnotationNode] = field(default_factory=list)
    trainings: List[TrainingNode] = field(default_factory=list)

    # ── Lookups ──────────────────────────────────────────────────────────
    def annotation(self, node_id: str) -> AnnotationNode:
        for n in self.annotations:
            if n.id == node_id:
                return n
        raise KeyError(node_id)

    def training(self, node_id: str) -> TrainingNode:
        for n in self.trainings:
            if n.id == node_id:
                return n
        raise KeyError(node_id)

    def resolve_source_key(self, ref: Optional[str], _seen: Optional[set] = None) -> Optional[str]:
        """Turn a ``source_ref`` into the actual output cache_key.

        A node id resolves to that annotation's effective output.
        Legacy ``"<node_id>.output"`` refs are accepted on load/runtime.

        Anything else is assumed to already be a cache_key in the store.
        """
        if not ref:
            return None
        target_id = self._target_id_from_ref(ref)
        if target_id:
            try:
                target = self.annotation(target_id)
            except KeyError:
                return None
            return self.effective_output_key(target, _seen)
        return ref

    def _resolve_target(self, node: "AnnotationNode") -> Optional["AnnotationNode"]:
        """Sibling node referenced by a worker node's source_ref."""
        target_id = self._target_id_from_ref(node.source_ref)
        if not target_id:
            return None
        try:
            return self.annotation(target_id)
        except KeyError:
            return None

    def _target_id_from_ref(self, ref: Optional[str]) -> Optional[str]:
        if not ref:
            return None
        node_ids = {node.id for node in self.annotations}
        if ref in node_ids:
            return ref
        if ref.endswith(_LEGACY_OUTPUT_SUFFIX):
            node_id = ref[:-len(_LEGACY_OUTPUT_SUFFIX)]
            if node_id in node_ids:
                return node_id
        return None

    def _serialize_ref(self, ref: Optional[str]) -> Optional[str]:
        target_id = self._target_id_from_ref(ref)
        return target_id if target_id else ref

    def source_copy_owner(self, node: "AnnotationNode") -> Optional["AnnotationNode"]:
        """Resolve the source component whose copy a writer annotates."""
        seen = set()
        while node.shares_legacy_output:
            if node.id in seen:
                return None
            seen.add(node.id)
            target = self._resolve_target(node)
            if target is None:
                return None
            node = target
        return node if node.dataset_workflow == "copy" else None

    def effective_input_key(
        self, node: "AnnotationNode", _seen: Optional[set] = None,
    ) -> Optional[str]:
        """Resolve the configured input, including private copies for Lap Annotation."""
        if node.dataset_workflow == "in_place":
            return self.effective_output_key(node, _seen)
        if node.dataset_workflow == "separate":
            return self.resolve_source_key(node.source_ref, _seen)
        if not node.shares_legacy_output:
            if node.output_key:
                from training.pipelines.manifest.source_copy import source_copy_key
                return source_copy_key(node.output_key)
            return self.resolve_source_key(node.source_ref, _seen)
        seen = _seen if _seen is not None else set()
        if node.id in seen:
            return None
        seen = seen | {node.id}
        target = self._resolve_target(node)
        if target is None:
            return None
        return self.effective_input_key(target, seen)

    def effective_output_key(
        self, node: "AnnotationNode", _seen: Optional[set] = None,
    ) -> Optional[str]:
        """Resolve the dataset this annotation actually writes to."""
        edits_input = node.dataset_workflow == "in_place"
        if not edits_input and not node.shares_legacy_output:
            return node.output_key or None
        seen = _seen if _seen is not None else set()
        if node.id in seen:
            return None
        seen = seen | {node.id}
        if edits_input:
            return self.resolve_source_key(node.source_ref, seen)
        target = self._resolve_target(node)
        if target is None:
            return None
        return self.effective_output_key(target, seen)

    # ── Serialization ────────────────────────────────────────────────────
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "version": self.version,
            "created_at": self.created_at,
            "annotations": [
                {
                    **n.to_dict(),
                    "source_ref": self._serialize_ref(n.source_ref),
                }
                for n in self.annotations
            ],
            "trainings": [
                {
                    **n.to_dict(),
                    "input_ref": self._serialize_ref(n.input_ref),
                }
                for n in self.trainings
            ],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Pipeline":
        # Note: legacy manifests had a top-level ``inputs`` list. We drop
        # it on load — each annotation now owns its own source_ref.
        pipeline = cls(
            id=d["id"],
            version=int(d.get("version", 1)),
            created_at=d.get("created_at", _now_iso()),
            annotations=[AnnotationNode.from_dict(x) for x in d.get("annotations", [])],
            trainings=[TrainingNode.from_dict(x) for x in d.get("trainings", [])],
        )
        for node in pipeline.annotations:
            node.source_ref = pipeline._serialize_ref(node.source_ref)
        for node in pipeline.trainings:
            node.input_ref = pipeline._serialize_ref(node.input_ref)
        return pipeline


__all__ = [
    "MODE_SOURCE",
    "MODE_SECONDARY_WORKER",
    "MODE_COWORKER",
    "AnnotationNode",
    "TrainingNode",
    "Pipeline",
    "annotation_paths_overlap",
    "register_annotation_copies",
    "register_annotation_outputs",
]



def register_annotation_outputs(pipeline: Pipeline, store: Any) -> None:
    """Publish output locations so any process can look them up by key."""
    for node in pipeline.annotations:
        if not node.output_key:
            continue
        if hasattr(store, "register_directory"):
            store.register_directory(node.output_key, node.output_dir)
        if hasattr(store, "register_path"):
            store.register_path(node.output_key, node.output_path)


def register_annotation_copies(pipeline: Pipeline, store: Any) -> None:
    """Keep each private copy in the same format as its source."""
    from training.pipelines.manifest.source_copy import source_copy_key

    for node in pipeline.annotations:
        if not node.output_key or pipeline.source_copy_owner(node) is not node:
            continue
        copy_key = source_copy_key(node.output_key)
        directory = Path(node.output_path).parent if node.output_path else node.output_dir
        store.register_directory(copy_key, directory)
        store.register_path(copy_key, None)
        source_key = pipeline.resolve_source_key(node.source_ref)
        if source_key and store.is_file_dataset(source_key):
            copy_folder = store.dataset_path(copy_key)
            source_name = store.dataset_path(source_key).name
            copy_file = copy_folder.parent / ".source_copies" / copy_folder.name / source_name
            store.register_path(copy_key, copy_file)


def annotation_paths_overlap(left: Path, right: Path) -> bool:
    left, right = left.resolve(), right.resolve()
    if left == right:
        return True
    return any(
        file.suffix.lower() == ".json" and not file.is_dir() and file.parent == folder
        for file, folder in ((left, right), (right, left))
    )
