"""Pipeline manifest dataclasses.

An annotation's kind defines how it reads and writes datasets. Legacy
worker settings are retained for components with existing shared datasets.

Training nodes resolve the same dataset references as annotations and copies.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional

from training.pipelines.manifest.node_kinds import DatasetWorkflow, canonicalize, get
from training.pipelines.manifest.source_copy import source_copy_key


MODE_SOURCE = "source"
MODE_SECONDARY_WORKER = "secondary_worker"
MODE_COWORKER = "coworker"
_VALID_MODES = {MODE_SOURCE, MODE_SECONDARY_WORKER, MODE_COWORKER}
_SOURCE_MODE_ALIASES = {"copy", "fork"}
_LEGACY_OUTPUT_SUFFIX = ".output"


def _now_iso() -> str:
    return datetime.now().isoformat()


@dataclass
class DatasetNode:
    """A folder shared by annotations that select its output key."""
    id: str
    output_key: str
    name: Optional[str] = None
    directory: Optional[str] = None
    # A dataset can have multiple writers, each with its own input.
    source_ref: ClassVar[None] = None


@dataclass
class DatasetCopyNode:
    id: str
    output_key: str
    name: Optional[str] = None
    source_ref: Optional[str] = None
    output_dir: Optional[str] = None
    # Retain the document filename when the source wire is removed.
    filename: Optional[str] = None
    # Older copies need the original annotation output to initialize edit markers.
    protection_reference: Optional[Dict[str, str]] = None
    legacy_output_key: Optional[str] = None


@dataclass
class AnnotationNode:
    id: str                                          # unique within pipeline (stable ref key)
    kind: str                                        # matches a NodeKindSpec.kind
    output_key: str = ""                             # this annotation's configured output dataset key
    name: Optional[str] = None                       # user-editable display label; falls back to kind.display
    source_ref: Optional[str] = None                 # dataset key, copy id or annotation id
    mode: str = MODE_SOURCE                          # legacy worker wiring
    output_dir: Optional[str] = None                 # parent directory for the output dataset; None uses the default store
    protection_reference: Optional[Dict[str, str]] = None  # legacy source-copy protection for existing manifests
    output_path: Optional[str] = None                # exact folder or JSON file for a custom output

    @property
    def dataset_workflow(self) -> DatasetWorkflow:
        try:
            return get(self.kind).dataset_workflow
        except KeyError:
            return "separate"

    @property
    def shares_legacy_output(self) -> bool:
        return self.mode == MODE_COWORKER and canonicalize(self.kind) == "lap"

    @property
    def has_separate_output(self) -> bool:
        return self.dataset_workflow == "separate" and not self.shares_legacy_output

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        if self.mode == MODE_SOURCE or canonicalize(self.kind) != "lap":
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
        if node.kind != "lap":
            node.mode = MODE_SOURCE
        return node


@dataclass
class TrainingNode:
    id: str                                          # unique within pipeline (slug of name)
    kind: str                                        # matches a NodeKindSpec.kind
    input_ref: str                                   # dataset key, copy id or annotation id
    name: Optional[str] = None                       # user-given display label; falls back to kind.display
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def source_ref(self) -> Optional[str]:
        """Expose the common input reference while preserving the saved manifest format."""
        return self.input_ref or None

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
    version: int = 2
    created_at: str = field(default_factory=_now_iso)
    annotations: List[AnnotationNode] = field(default_factory=list)
    trainings: List[TrainingNode] = field(default_factory=list)
    copies: List[DatasetCopyNode] = field(default_factory=list)
    datasets: List[DatasetNode] = field(default_factory=list)

    # ── Lookups ──────────────────────────────────────────────────────────
    @property
    def dataset_nodes(self) -> list[DatasetNode | DatasetCopyNode | AnnotationNode]:
        return [*self.datasets, *self.copies, *self.annotations]

    @property
    def nodes(self) -> list[DatasetNode | DatasetCopyNode | AnnotationNode | TrainingNode]:
        return [*self.dataset_nodes, *self.trainings]

    def dataset_node(self, node_id: str) -> DatasetNode | DatasetCopyNode | AnnotationNode:
        for node in self.dataset_nodes:
            if node.id == node_id:
                return node
        raise KeyError(node_id)

    def dataset_writers(self, dataset: DatasetNode) -> list[AnnotationNode]:
        return [
            node for node in self.annotations
            if node.has_separate_output and node.output_key == dataset.output_key
        ]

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

        A node id resolves to that dataset, copy or annotation's effective output.
        Legacy ``"<node_id>.output"`` refs are accepted on load/runtime.

        Anything else is assumed to already be a cache_key in the store.
        """
        if not ref:
            return None
        target_id = self._target_id_from_ref(ref)
        if target_id:
            return self.effective_output_key(self.dataset_node(target_id), _seen)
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
        node_ids = {node.id for node in self.dataset_nodes}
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

    def input_copy(self, node: AnnotationNode | TrainingNode) -> Optional[DatasetCopyNode]:
        """Find the copy being edited, including through in-place and coworker links."""
        key = self.effective_input_key(node)
        return next((copy for copy in self.copies if copy.output_key == key), None)

    def effective_input_key(
        self, node: AnnotationNode | DatasetCopyNode | TrainingNode, _seen: Optional[set] = None,
    ) -> Optional[str]:
        """Only legacy coworkers inherit another annotation's input."""
        if not isinstance(node, AnnotationNode) or not node.shares_legacy_output:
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
        self, node: AnnotationNode | DatasetCopyNode | DatasetNode, _seen: Optional[set] = None,
    ) -> Optional[str]:
        """Resolve the dataset this node actually writes to."""
        if isinstance(node, (DatasetCopyNode, DatasetNode)):
            return node.output_key
        if node.has_separate_output:
            return node.output_key or None
        seen = _seen if _seen is not None else set()
        if node.id in seen:
            return None
        seen = seen | {node.id}
        if node.dataset_workflow == "in_place":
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
            "datasets": [asdict(n) for n in self.datasets],
            "copies": [
                {**asdict(n), "source_ref": self._serialize_ref(n.source_ref)}
                for n in self.copies
            ],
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
            datasets=[DatasetNode(**x) for x in d.get("datasets", [])],
            copies=[DatasetCopyNode(**x) for x in d.get("copies", [])],
            annotations=[AnnotationNode.from_dict(x) for x in d.get("annotations", [])],
            trainings=[TrainingNode.from_dict(x) for x in d.get("trainings", [])],
        )
        if pipeline.version < 2:
            pipeline._split_lap_copies()
            pipeline.version = 2
        for node in [*pipeline.copies, *pipeline.annotations]:
            node.source_ref = pipeline._serialize_ref(node.source_ref)
        for node in pipeline.trainings:
            node.input_ref = pipeline._serialize_ref(node.input_ref)
        return pipeline

    def _split_lap_copies(self) -> None:
        """Expose existing private copies without moving data or changing edit keys."""
        reserved = {node.id for node in [*self.dataset_nodes, *self.trainings]}
        reserved.update(node.source_ref for node in self.dataset_nodes)
        reserved.update(node.output_key for node in self.dataset_nodes)
        reserved.update(node.input_ref for node in self.trainings)
        for node in self.annotations:
            if node.kind != "lap" or node.shares_legacy_output or not node.output_key:
                continue
            copy_id = f"{node.id}_copy"
            while copy_id in reserved or f"{copy_id}.output" in reserved:
                copy_id += "_copy"
            reserved.add(copy_id)
            self.copies.append(DatasetCopyNode(
                id=copy_id, name=f"{node.name or node.id} copy",
                source_ref=node.source_ref, output_key=source_copy_key(node.output_key),
                output_dir=str(Path(node.output_path).parent) if node.output_path else node.output_dir,
                protection_reference=node.protection_reference,
                legacy_output_key=node.output_key if node.protection_reference else None,
            ))
            node.source_ref = copy_id
            node.protection_reference = None


__all__ = [
    "MODE_SOURCE",
    "MODE_SECONDARY_WORKER",
    "MODE_COWORKER",
    "AnnotationNode",
    "DatasetNode",
    "DatasetCopyNode",
    "TrainingNode",
    "Pipeline",
    "annotation_paths_overlap",
    "register_annotation_copies",
    "register_annotation_outputs",
]



def register_annotation_outputs(pipeline: Pipeline, store: Any, *, shared_keys: set[str] | None = None) -> None:
    """Publish output locations so any process can look them up by key."""
    if shared_keys is None:
        shared_keys = {dataset.output_key for dataset in pipeline.datasets}
    for dataset in pipeline.datasets:
        store.register_directory(dataset.output_key, None)
        store.register_path(dataset.output_key, dataset.directory)
    for node in pipeline.annotations:
        if not node.output_key or node.output_key in shared_keys:
            continue
        if hasattr(store, "register_directory"):
            store.register_directory(node.output_key, node.output_dir)
        if hasattr(store, "register_path"):
            store.register_path(node.output_key, node.output_path)


def register_annotation_copies(pipeline: Pipeline, store: Any) -> None:
    """Match the source format and preserve file basenames used as document IDs."""
    pending = {node.output_key: node for node in pipeline.copies}

    def register(node: DatasetCopyNode) -> None:
        copy_key = node.output_key
        pending.pop(copy_key)
        source_key = pipeline.resolve_source_key(node.source_ref)
        if source_key in pending:
            register(pending[source_key])
        store.register_directory(copy_key, node.output_dir)
        store.register_path(copy_key, None)
        source_name = node.filename
        if source_key and store.is_file_dataset(source_key):
            source_name = store.dataset_path(source_key).name
        if source_name:
            copy_folder = store.dataset_path(copy_key)
            copy_file = copy_folder.parent / ".source_copies" / copy_folder.name / Path(source_name).name
            store.register_path(copy_key, copy_file)

    while pending:
        register(next(iter(pending.values())))


def annotation_paths_overlap(left: Path, right: Path) -> bool:
    left, right = left.resolve(), right.resolve()
    if left == right:
        return True
    return any(
        file.suffix.lower() == ".json" and not file.is_dir() and file.parent == folder
        for file, folder in ((left, right), (right, left))
    )
