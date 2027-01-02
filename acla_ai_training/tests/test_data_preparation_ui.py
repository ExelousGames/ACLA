import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

UI_DIR = Path(__file__).resolve().parents[1] / "ui"
if str(UI_DIR) not in sys.path:
    sys.path.insert(0, str(UI_DIR))

from segment_tabs import _training_runner, pipeline_view
from training.pipelines.training.config import TrainingPipelineConfig
from training.storage import JsonTelemetryStore


def _render_preparation():
    import streamlit as st
    from segment_tabs.pipeline_view import _render_data_preparation_card
    from training.pipelines.training.config import TrainingPipelineConfig
    from training.storage import JsonTelemetryStore

    store = JsonTelemetryStore(st.session_state["store_dir"])
    st.session_state["workspace_sources"] = _render_data_preparation_card(store, TrainingPipelineConfig())


def _populate_workspace(path, keys):
    store = JsonTelemetryStore(path)
    for key in keys:
        for session_id in ("one", "two"):
            assert store.save_document(key, session_id, [{}])


@pytest.fixture
def preparation_app(monkeypatch, tmp_path):
    # AppTest replaces __main__, which multiprocessing uses to start workers.
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])
    monkeypatch.setattr(pipeline_view.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(pipeline_view, "read_marker", lambda job: None)
    monkeypatch.setattr(_training_runner, "read_marker", lambda job: None)
    app = AppTest.from_function(_render_preparation)
    app.session_state["store_dir"] = str(tmp_path / "store")
    return app


@pytest.mark.parametrize("available,disabled", [
    ([], [False, True, True, False]),
    (["cleaned"], [False, False, True, False]),
    (["cleaned", "top"], [False, False, False, False]),
])
def test_preparation_cards_follow_cache_prerequisites(preparation_app, available, disabled):
    cfg = TrainingPipelineConfig()
    keys = {"cleaned": cfg.processed_session_data_cache_key, "top": cfg.top_laps_cache_key}
    _populate_workspace(preparation_app.session_state["store_dir"], [keys[name] for name in available])
    preparation_app.run()
    assert not preparation_app.exception
    assert [heading.value for heading in preparation_app.subheader] == [
        "1. Data Cleanup", "2. Select Top Laps", "3. Add Expert Features", "Prepare data",
    ]
    assert [button.disabled for button in preparation_app.button] == disabled
    assert sum("ready · 2 files" in caption.value for caption in preparation_app.caption) == len(available)


@pytest.mark.parametrize("index,job,stage", [
    (0, "prepare_data", "cleanup"),
    (1, "select_top_laps", "top_laps"),
    (2, "add_expert_features", "enrich"),
    (3, "prepare_all", "all"),
])
@pytest.mark.parametrize("workers", [1, 3])
def test_preparation_buttons_run_only_the_selected_stage(
    monkeypatch, preparation_app, tmp_path, index, job, stage, workers,
):
    cfg = TrainingPipelineConfig()
    workspace = tmp_path / "my workspace"
    _populate_workspace(workspace, (cfg.processed_session_data_cache_key, cfg.top_laps_cache_key))
    spawn = Mock()
    monkeypatch.setattr(pipeline_view, "spawn", spawn)
    preparation_app.run()
    preparation_app.text_input[0].set_value(str(workspace)).run()
    preparation_app.number_input[0].set_value(workers).run()
    preparation_app.button[index].click().run()
    assert not preparation_app.exception
    spawn.assert_called_once_with(job, [
        sys.executable, "-u", "-m", "training.pipelines.training.prepare_training_data", "--stage", stage,
        "--workers", str(workers), "--workspace-directory", str(workspace),
    ])


@pytest.mark.parametrize("running", ["select_top_laps", "prepare_all"])
def test_running_stage_disables_other_preparation_actions(monkeypatch, preparation_app, running):
    cfg = TrainingPipelineConfig()
    _populate_workspace(
        preparation_app.session_state["store_dir"], (cfg.processed_session_data_cache_key, cfg.top_laps_cache_key),
    )
    monkeypatch.setattr(pipeline_view, "read_marker", lambda job: {"pid": 123} if job == running else None)
    monkeypatch.setattr(pipeline_view, "pid_alive", lambda pid: True)
    preparation_app.run()
    assert not preparation_app.exception
    assert all(button.disabled for button in preparation_app.button)
    assert preparation_app.number_input[0].disabled
    assert preparation_app.text_input[0].disabled


@pytest.mark.parametrize("cpus,expected", [(8, 4), (2, 2), (None, 1)])
def test_worker_control_defaults_to_available_cpus(monkeypatch, preparation_app, cpus, expected):
    monkeypatch.setattr(pipeline_view.os, "cpu_count", lambda: cpus)
    preparation_app.run()
    assert not preparation_app.exception
    workers = preparation_app.number_input[0]
    assert workers.value == expected
    assert workers.min == 1
    assert workers.max == (cpus or 1)



def test_workspace_selection_uses_only_its_datasets(preparation_app, tmp_path):
    cfg = TrainingPipelineConfig()
    _populate_workspace(
        preparation_app.session_state["store_dir"], (cfg.processed_session_data_cache_key, cfg.top_laps_cache_key),
    )
    preparation_app.run()
    assert [button.disabled for button in preparation_app.button] == [False, False, False, False]

    workspace = tmp_path / "my workspace"
    preparation_app.text_input[0].set_value(str(workspace)).run()
    assert not preparation_app.exception
    assert preparation_app.text_input[0].label == "Workspace folder"
    assert not preparation_app.radio
    assert [button.disabled for button in preparation_app.button] == [False, True, True, False]

    _populate_workspace(workspace, (cfg.processed_session_data_cache_key, cfg.enriched_sessions_cache_key))
    preparation_app.run()
    assert [button.disabled for button in preparation_app.button] == [False, False, True, False]
    assert preparation_app.session_state["workspace_sources"] == [
        str(workspace / cfg.processed_session_data_cache_key),
        str(workspace / cfg.enriched_sessions_cache_key),
    ]


def test_workspace_selection_rejects_a_file(preparation_app, tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text("[]", encoding="utf-8")
    preparation_app.run()
    preparation_app.text_input[0].set_value(str(path)).run()
    assert not preparation_app.exception
    assert all(button.disabled for button in preparation_app.button)
    assert preparation_app.warning[0].value == "Choose a workspace folder."
