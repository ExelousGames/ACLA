import math
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from training.pipelines.training import prepare_training_data as cli
from training.pipelines.training.pipeline import parallel
from training.pipelines.training.pipeline.cleaning import process_single_session


def test_cleaning_ignores_unavailable_frames_before_resampling():
    records = [
        {
            "game_recorded_from": "acc",
            "Static_track": "spa",
            "Static_car_model": "car-a",
            "Graphics_completed_lap": 1,
            "Graphics_current_time": 1000.0 + i * 500,
            "Graphics_normalized_car_position": i / 2,
            "Graphics_is_valid_lap": True,
        }
        for i in range(3)
    ]
    records[1]["available"] = True
    unavailable = {"available": False, "game_recorded_from": "acc"}
    mixed_records = [unavailable, records[0], unavailable, *records[1:], unavailable]

    expected, expected_error, _ = process_single_session(records, "session-1", 500)
    cleaned, error, session_id = process_single_session(mixed_records, "session-1", 500)

    assert expected_error is None
    assert len(expected) == 3
    assert error is None
    assert session_id == "session-1"
    assert cleaned == expected


def test_cleaning_preserves_classifier_yaw_and_interpolates_across_wraparound():
    records = [
        {"Graphics_current_time": 0, "Physics_heading": 3.1},
        {"Graphics_current_time": 1000, "Physics_heading": -3.0},
    ]

    cleaned, error, _ = process_single_session(records, "session-1", 500)

    assert error is None
    assert [row["Physics_heading"] for row in cleaned] == pytest.approx([3.1, 0.05 - math.pi, -3.0])


def test_cleaning_skips_entirely_unavailable_session():
    records = [{"available": False, "game_recorded_from": "acc"}]

    assert process_single_session(records, "session-1", 500) == ([], None, "session-1")


@pytest.mark.asyncio
async def test_process_map_bounds_reads_and_keeps_order(monkeypatch):
    consumed = []
    second_finished = Event()

    def chunks():
        for value in range(7):
            consumed.append(value)
            yield value

    def worker(value):
        if value == 0:
            assert second_finished.wait(timeout=5)
        if value == 1:
            second_finished.set()
        return value * 2

    def executor(**kwargs):
        assert kwargs["max_workers"] == 2
        assert kwargs["mp_context"].get_start_method() == "spawn"
        return ThreadPoolExecutor(max_workers=kwargs["max_workers"])

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", executor)
    results = []
    async for result in parallel.map_chunks_in_processes(worker, chunks(), max_workers=2):
        results.append(result)
        assert len(consumed) == min(len(results) + 1, 7)
    assert results == list(range(0, 14, 2))


@pytest.mark.asyncio
@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("stage", ["all", "cleanup", "top_laps", "enrich"])
async def test_cli_passes_worker_count_to_preparation(monkeypatch, workers, stage):
    from training.pipelines.training.config import TrainingPipelineConfig

    service = SimpleNamespace(
        telemetry_store=object(), pipeline_config=TrainingPipelineConfig(),
        backend_service=object(),
    )
    prepare = AsyncMock(return_value={"success": True})
    monkeypatch.setattr(cli, "Full_dataset_TelemetryMLService", lambda **kwargs: service)
    monkeypatch.setattr(cli, "prepare_training_data", prepare)
    monkeypatch.setattr(sys, "argv", ["prepare_training_data", "--stage", stage, "--workers", str(workers)])
    assert await cli.main() == 0
    prepare.assert_awaited_once_with(
        telemetry_store=service.telemetry_store, config=service.pipeline_config,
        backend_service=service.backend_service,
        stage=stage, max_workers=workers,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["all", "cleanup", "top_laps", "enrich"])
async def test_cli_uses_selected_workspace_for_each_stage(monkeypatch, tmp_path, stage):
    from training.storage import JsonTelemetryStore

    default_store = JsonTelemetryStore(tmp_path / "default")
    workspace = tmp_path / "selected workspace"
    backend = object()

    def make_service(*, pipeline_config, **kwargs):
        return SimpleNamespace(
            telemetry_store=default_store, pipeline_config=pipeline_config,
            backend_service=backend,
        )

    prepare = AsyncMock(return_value={"success": True})
    monkeypatch.setattr(cli, "Full_dataset_TelemetryMLService", make_service)
    monkeypatch.setattr(cli, "prepare_training_data", prepare)
    monkeypatch.setattr(sys, "argv", [
        "prepare_training_data", "--stage", stage, "--workspace-directory", str(workspace),
    ])

    assert await cli.main() == 0
    prepare.assert_awaited_once()
    args = prepare.await_args.kwargs
    assert args["stage"] == stage
    assert args["telemetry_store"].store_dir == workspace
    assert not args["config"].session_cleanup
    assert workspace.is_dir()


@pytest.mark.asyncio
@pytest.mark.parametrize("workers", ["0", "-1", "1.5"])
async def test_cli_rejects_invalid_workers_before_initializing_services(monkeypatch, workers):
    service = Mock()
    monkeypatch.setattr(cli, "Full_dataset_TelemetryMLService", service)
    monkeypatch.setattr(sys, "argv", ["prepare_training_data", "--workers", workers])
    with pytest.raises(SystemExit) as error:
        await cli.main()
    assert error.value.code == 2
    service.assert_not_called()
