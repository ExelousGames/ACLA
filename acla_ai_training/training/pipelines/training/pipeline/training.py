"""
Training stage of the pipeline.

Reads annotated segments from cache, filters them for transformer-relevant
labels, and trains / saves the coach transformer model.
"""

import traceback
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.integrations.backend.client import backend_service as default_backend_service
from training.model_publication import save_ai_model
from training.pipelines.manifest.dataset_structure import training_records
from training.pipelines.manifest.models import annotation_paths_overlap
from training.pipelines.training.config import TrainingPipelineConfig
from training.pipelines.training.pipeline.cleaning import print_section_divider
from training.pipelines.training.transformer_trainer import (
    prepare_and_train_coach_transformer_model,
)


async def run_transformer_guidance_training(
    annotation_cache_key: str,
    *,
    telemetry_store,
    config: Optional[TrainingPipelineConfig] = None,
    cache_config: Optional[TrainingPipelineConfig] = None,
    backend_service=None,
    shuffle_dataset: bool = True,
) -> Dict[str, Any]:
    pipeline_config = config or cache_config
    if pipeline_config is None:
        raise ValueError("run_transformer_guidance_training requires a TrainingPipelineConfig")

    backend = backend_service or default_backend_service

    transformer_training: Optional[Dict[str, Any]] = None
    generated_datasets: List[Any] = []

    try:
        print(f"[INFO] Filtering annotations from {annotation_cache_key}...")
        segments_cache_key = pipeline_config.training_segments_cache_key
        if annotation_paths_overlap(
            telemetry_store.dataset_path(segments_cache_key), telemetry_store.dataset_path(annotation_cache_key),
        ):
            raise RuntimeError("Filtered training segments require a separate output dataset")
        telemetry_store.clear_cache(segments_cache_key)
        total_filtered = 0
        total_segments_checked = 0

        for payload, session_id in telemetry_store.iter_documents(annotation_cache_key, include_ids=True):
            records = training_records(payload)
            total_segments_checked += len(records)
            filtered_segments = [
                segment for segment in records
                if isinstance(segment, dict) and any(label in ("EA", "RM") for label in segment.get("labels", []))
            ]
            if not filtered_segments:
                continue
            if not telemetry_store.save_document(segments_cache_key, session_id, filtered_segments):
                raise RuntimeError(f"Failed to cache filtered segments for session {session_id}")
            total_filtered += len(filtered_segments)

        print(f"[INFO] Found {total_filtered} annotated segments with EA/RM labels (scanned {total_segments_checked}).")

        if not total_filtered:
            raise RuntimeError(f"No segments found with EA or RM labels in {annotation_cache_key}")

        print(f"[INFO] Cached filtered segments to {segments_cache_key}")

        transformer_training = await prepare_and_train_coach_transformer_model(
            data_cache=telemetry_store,
            segments_cache_key=segments_cache_key,
        )

        if not transformer_training.get("success"):
            raise RuntimeError(transformer_training.get("error") or "Transformer training failed")

        await save_ai_model(
            backend,
            model_type="transformer_expert_action",
            model_data=transformer_training["serialized_model"],
            metadata={
                "training_history": transformer_training["training_history"],
                "test_metrics": transformer_training["test_metrics"],
                "training_timestamp": datetime.now().isoformat(),
            },
            is_active=True,
        )
        print("[INFO] ✓ Transformer model trained and saved")

    except RuntimeError as runtime_error:
        print(f"[ERROR] Pipeline error: {runtime_error}")
        return {
            "success": False,
            "error": str(runtime_error),
        }
    except Exception as training_error:
        print(f"[ERROR] Unexpected error: {training_error}")
        traceback.print_exc()
        return {
            "success": False,
            "error": f"Transformer training failed: {training_error}",
        }

    result_payload = {
        "success": True,
        "datasets": generated_datasets,
        "transformer_training": transformer_training,
    }

    print_section_divider("TRANSFORMER TRAINING COMPLETED")
    return result_payload
