"""Workspace preparation steps shared by the workflow canvas and job controls."""

from dataclasses import dataclass

from training.pipelines.training.config import TrainingPipelineConfig


@dataclass(frozen=True)
class PreparationStep:
    stage: str
    job: str
    name: str
    description: str
    button: str
    output_key: str
    requires: tuple[str, ...] = ()

    @property
    def node_id(self) -> str:
        return "prepare" if self.stage == "all" else f"prepare:{self.stage}"


def preparation_steps(cfg: TrainingPipelineConfig) -> tuple[PreparationStep, ...]:
    cleaned = cfg.processed_session_data_cache_key
    top_laps = cfg.top_laps_cache_key
    enriched = cfg.enriched_sessions_cache_key
    return (
        PreparationStep(
            "cleanup", "prepare_data", "Data Cleanup",
            "Clean the workspace’s raw telemetry. Download it if needed.",
            "Start data cleanup", cleaned,
        ),
        PreparationStep(
            "top_laps", "select_top_laps", "Select Top Laps",
            "Select the fastest valid lap for each game, track, car, and grip from the cleaned sessions.",
            "Select top laps", top_laps, (cleaned,),
        ),
        PreparationStep(
            "enrich", "add_expert_features", "Add Expert Features",
            "Use the selected top laps to add expert features to the cleaned telemetry for annotation.",
            "Add expert features", enriched, (cleaned, top_laps),
        ),
        PreparationStep(
            "all", "prepare_all", "Prepare data",
            "Run Data Cleanup, Select Top Laps and Add Expert Features in order. "
            "This rebuilds the preparation datasets in this workspace.",
            "Run all stages", enriched,
        ),
    )
