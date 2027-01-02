"""Protected-session helpers for annotation-aware data refreshes.

The data-prep pipeline runs inside Docker, so this module reads pipeline
manifests through the normal registry and uses only paths stored in those
manifests. A session is protected once any annotation output has a saved
document for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Set

from training.pipelines.manifest import registry
from training.pipelines.manifest.models import register_annotation_outputs


def normalise_session_ids(session_ids: Iterable[Any] | None) -> Set[str]:
    return {str(session_id) for session_id in session_ids or ()}


def is_protected_session_id(
    session_id: Any,
    protected_session_ids: Iterable[Any] | None,
) -> bool:
    return str(session_id) in normalise_session_ids(
        protected_session_ids
    )


def collect_protected_session_ids(store: Any) -> Set[str]:
    """Collect session IDs with saved annotations across all manifests."""
    pipelines = []
    for pipeline_id in registry.list_pipelines():
        pipeline = registry.load(pipeline_id)
        if pipeline is not None:
            pipelines.append(pipeline)

    shared_keys = {d.output_key for p in pipelines for d in p.datasets}
    for pipeline in pipelines:
        try:
            register_annotation_outputs(pipeline, store, shared_keys=shared_keys)
        except OSError as exc:
            print(f"[WARNING] Failed to register annotation outputs for {pipeline.id!r}: {exc}")

    protected: Set[str] = set()
    seen_output_keys: Set[str] = set()
    for pipeline in pipelines:
        for node in pipeline.annotations:
            output_key = pipeline.effective_output_key(node)
            if not output_key or output_key in seen_output_keys:
                continue
            seen_output_keys.add(output_key)
            try:
                if not store.has_cached_data(output_key):
                    continue
                protected.update(store.list_document_ids(output_key))
            except Exception as exc:
                print(
                    f"[WARNING] Failed to inspect annotation output "
                    f"{output_key!r} for protected sessions: {exc}"
                )
    return protected


@dataclass
class ProtectedCleanupSummary:
    cache_key: str
    chunks_total: int = 0
    chunks_deleted: int = 0
    chunks_kept: int = 0


def clear_unprotected_chunks(
    store: Any,
    cache_key: str,
    protected_session_ids: Iterable[Any] | None,
) -> ProtectedCleanupSummary:
    """Clear a cache while preserving chunks for protected sessions."""
    summary = ProtectedCleanupSummary(cache_key=cache_key)
    protected = normalise_session_ids(protected_session_ids)
    if not protected:
        store.clear_cache(cache_key)
        return summary

    if not store.has_cached_data(cache_key):
        return summary

    session_ids = store.list_document_ids(cache_key)
    summary.chunks_total = len(session_ids)
    for session_id in session_ids:
        if session_id in protected:
            summary.chunks_kept += 1
            continue
        if store.delete_document(cache_key, session_id):
            summary.chunks_deleted += 1
    return summary


def has_unprotected_chunks(
    store: Any,
    cache_key: str,
    protected_session_ids: Iterable[Any] | None,
) -> bool:
    """Return True when a cache has at least one chunk safe to refresh."""
    protected = normalise_session_ids(protected_session_ids)
    if not store.has_cached_data(cache_key):
        return False
    for session_id in store.list_document_ids(cache_key):
        if session_id not in protected:
            return True
    return False


__all__ = [
    "ProtectedCleanupSummary",
    "clear_unprotected_chunks",
    "collect_protected_session_ids",
    "has_unprotected_chunks",
    "is_protected_session_id",
    "normalise_session_ids",
]
