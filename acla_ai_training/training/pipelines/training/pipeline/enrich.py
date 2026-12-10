"""
Enrichment stage of the training pipeline.

Builds the top-lap reference and tire-grip enrichment models, then streams the
cached sessions through both models to produce the enriched dataset used
by segmentation and transformer training.
"""

import asyncio
import logging
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.features.tire_grip import TireGripAnalysisService
from app.integrations.backend.client import backend_service as default_backend_service
from app.ml.segment_classifier.service import segment_classifier
from training.model_publication import save_ai_model
from training.pipelines.inference.visualizer import (
    visualize_optimal_segments,
    visualize_segment_position_coverage,
)
from training.pipelines.training.pipeline.cleaning import print_section_divider
from training.pipelines.training.pipeline.parallel import map_chunks_in_processes
from training.pipelines.manifest.protection import normalise_session_ids
from app.top_laps.model import NoTopLapReferenceError
from training.top_laps.service import TopLapReferenceModelService


_worker_reference_model: Optional[TopLapReferenceModelService] = None
_worker_tire_service: Optional[TireGripAnalysisService] = None


def _initialize_enrichment_worker(reference_data, tire_data) -> None:
    global _worker_reference_model, _worker_tire_service
    _worker_reference_model = TopLapReferenceModelService().load_reference_model(reference_data)
    _worker_tire_service = TireGripAnalysisService().deserialize_tire_grip_model(tire_data)


def _enrich_session(session):
    records, session_id = session
    enriched = asyncio.run(enrich_sessions_with_context(
        records, _worker_reference_model, _worker_tire_service,
    ))
    return enriched, session_id


async def enrich_sessions_with_context(
    records: List[Dict[str, Any]],
    top_lap_reference_model: TopLapReferenceModelService,
    tire_service: TireGripAnalysisService,
) -> List[Dict[str, Any]]:
    """Enrich a single session with all contextual features."""
    if not records:
        return []

    reference_features = []
    try:
        reference_features = (
            top_lap_reference_model.extract_reference_features(records)
        )
    except NoTopLapReferenceError as e:
        print(
            f"[WARN] No top-lap reference for ({e.game}, {e.track}, {e.car}); "
            f"skipping session ({len(records)} records)"
        )
        return []
    except Exception as e:
        raise RuntimeError(
            f"Failed to extract top-lap reference features: {str(e)}"
        )

    enriched_records = []
    for i, telemetry_record in enumerate(records):
        enriched_record = telemetry_record.copy()

        if i < len(reference_features):
            enriched_record.update(reference_features[i])

        enriched_records.append(enriched_record)

    return await tire_service.enrich(enriched_records)


async def enriched_contextual_data(
    sessions_cache_key: str,
    *,
    telemetry_store,
    cache_config,
    backend_service=None,
    logger: Optional[logging.Logger] = None,
    protected_session_ids: Optional[Iterable[Any]] = None,
    max_workers: int = 4,
) -> Tuple[str, Any]:
    """Build the reference models and save contextual features per session."""
    if max_workers < 1:
        raise ValueError("Workers must be at least 1")
    backend = backend_service or default_backend_service
    log = logger or logging.getLogger(__name__)

    print_section_divider("BUILDING ENRICHMENT MODELS")

    top_lap_reference_model = TopLapReferenceModelService(
        logger=log,
        debug=True,
    )

    top_laps_cache_key = cache_config.top_laps_cache_key
    reference_result = (
        await top_lap_reference_model.build_from_cached_top_laps(
            top_laps_cache_key,
            telemetry_store=telemetry_store,
        )
    )

    serialized_data = top_lap_reference_model.serialize_reference_model()
    if not serialized_data:
        raise RuntimeError("No serialized top-lap reference model data available")

    await save_ai_model(
        backend,
        model_type="top_lap_reference",
        model_data=serialized_data,
        metadata=reference_result.get("reference_summary", {}),
        is_active=True,
    )
    print("[INFO] ✓ Top-lap reference model built and saved")

    tire_service = TireGripAnalysisService()
    protected = normalise_session_ids(protected_session_ids)

    def unprotected_sessions():
        for records, session_id in telemetry_store.iter_documents(sessions_cache_key, include_ids=True):
            if session_id not in protected:
                yield records, session_id

    print("[INFO] Reading cached session telemetry to train tire grip model")
    tire_grip_training = await tire_service.train_tire_grip_model_streaming(
        chunk_iterator=(records for records, _ in unprotected_sessions())
    )
    if not tire_grip_training.get("success", False):
        raise RuntimeError(
            "Tire grip training yielded no safe samples; cannot proceed with contextual enrichment"
        )
    tire_service_serialized = tire_service.serialize_tire_grip_model()

    await save_ai_model(
        backend,
        model_type="tire_grip_analysis",
        model_data=tire_service_serialized,
        metadata={
            "training_summary": tire_grip_training,
            "serialization_timestamp": tire_service_serialized.get("serialized_timestamp"),
            "feature_catalog": tire_service.feature_catalog.CONTEXT_FEATURES,
        },
        is_active=True,
    )
    print("[INFO] ✓ Tire grip analysis model trained on sessions and saved")

    print_section_divider("ADDING EXPERT FEATURES TO SESSION TELEMETRY")
    enriched_sessions_cache_key = cache_config.enriched_sessions_cache_key

    async def enriched_sessions():
        if max_workers == 1:
            for records, session_id in unprotected_sessions():
                yield await enrich_sessions_with_context(
                    records, top_lap_reference_model, tire_service,
                ), session_id
            return
        async for result in map_chunks_in_processes(
            _enrich_session, unprotected_sessions(), max_workers=max_workers,
            initializer=_initialize_enrichment_worker,
            initargs=(serialized_data, tire_service_serialized),
        ):
            yield result

    print(f"[INFO] Adding expert features with {max_workers} worker(s)")
    sessions_saved = 0
    async for records, session_id in enriched_sessions():
        if not records:
            print(f"[INFO] Session {session_id} skipped (empty or no top-lap reference)")
            continue
        if not telemetry_store.save_document(enriched_sessions_cache_key, session_id, records):
            raise RuntimeError(f"Failed to save enriched session {session_id}")
        sessions_saved += 1

    print(f"[SUCCESS] Saved {sessions_saved} enriched sessions to {enriched_sessions_cache_key}")

    return enriched_sessions_cache_key, top_lap_reference_model


async def process_and_cache_segments(
    enriched_sessions_cache_key: str,
    segments_cache_key: str,
    max_segment_length: int,
    *,
    telemetry_store,
) -> str:
    """Process enriched sessions: filter into segments, visualize, and cache."""
    print_section_divider("PROCESSING ENRICHED DATA INTO SEGMENTS")

    processed_sessions = 0
    for records, session_id in telemetry_store.iter_documents(enriched_sessions_cache_key, include_ids=True):
        session_df = pd.DataFrame(records)
        if session_df.empty:
            continue

        processed_sessions += 1
        print(f"[INFO] Processing enriched session {session_id}: {len(session_df)} records")
        detected = segment_classifier.detect_segments(session_df)
        if not telemetry_store.save_document(
            segments_cache_key, session_id, [segment.to_dict() for segment in detected],
        ):
            raise RuntimeError(f"Failed to save segments for session {session_id}")

    print(f"[SUCCESS] Processed {processed_sessions} enriched sessions")
    print(f"  - Segments cached to: {segments_cache_key}")

    print_section_divider("GENERATING VISUALIZATIONS FROM CACHED SEGMENTS")

    coverage_histogram_bins = np.linspace(0.0, 1.0, num=101)
    coverage_histogram_counts = np.zeros(len(coverage_histogram_bins) - 1, dtype=np.float64)
    coverage_sample_count = 0

    segments_to_visualize = []
    max_viz_segments = 5

    visualized_sessions = 0
    for session_segments in telemetry_store.iter_documents(segments_cache_key):
        if not session_segments:
            continue

        if len(segments_to_visualize) < max_viz_segments:
            remaining = max_viz_segments - len(segments_to_visualize)
            for seg_dict in session_segments[:remaining]:
                segments_to_visualize.append(seg_dict.get("telemetry_data", []))

        session_positions = []
        for segment_item in session_segments:
            telemetry_data = segment_item.get("telemetry_data", [])

            for record in telemetry_data:
                position_value = record.get("Graphics_normalized_car_position")
                if position_value is not None:
                    try:
                        val = float(position_value)
                        if not np.isnan(val):
                            session_positions.append(min(1.0, max(0.0, val)))
                    except (TypeError, ValueError):
                        pass

        if session_positions:
            positions = np.asarray(session_positions, dtype=float)
            counts, _ = np.histogram(
                positions,
                bins=coverage_histogram_bins,
                range=(0.0, 1.0),
            )
            coverage_histogram_counts += counts
            coverage_sample_count += positions.size

        visualized_sessions += 1
        if visualized_sessions % 10 == 0:
            print(f"[INFO] Processed {visualized_sessions} cached sessions for visualization...")

    if segments_to_visualize:
        try:
            visualization_payloads = visualize_optimal_segments(
                segments_to_visualize,
                max_segments=len(segments_to_visualize),
                file_name_prefix=f"{segments_cache_key}_sample",
                return_base64=False,
            )
            if visualization_payloads:
                print(f"[INFO] Generated {len(visualization_payloads)} sample segment visualizations")
        except Exception as viz_error:
            print(f"[WARN] Failed to visualize sample segments: {viz_error}")

    try:
        if coverage_sample_count > 0:
            coverage_payload = visualize_segment_position_coverage(
                histogram_counts=coverage_histogram_counts,
                bin_edges=coverage_histogram_bins,
                total_points=coverage_sample_count,
                file_name_prefix=f"{segments_cache_key}_coverage",
                return_base64=False,
            )
            saved_path = coverage_payload.get("saved_path")
            if saved_path:
                print(f"[INFO] Saved normalized position coverage visualization to {saved_path}")
        else:
            print("[WARN] No normalized car position samples found; skipping coverage visualization")
    except Exception as coverage_error:
        print(f"[WARN] Failed to generate normalized position coverage visualization: {coverage_error}")

    return segments_cache_key
