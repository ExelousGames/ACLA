from unittest.mock import Mock

from training.storage import JsonTelemetryStore
from training.storage.datasets.telemetry_dataset import TelemetryActionDataset


def test_transformer_sizes_and_reads_batches_from_session_documents(tmp_path, monkeypatch):
    store = JsonTelemetryStore(tmp_path)
    for session_index, length in enumerate((3, 4, 5, 12)):
        rows = [{"Physics_brake": timestep / length} for timestep in range(length)]
        assert store.save_document(
            "segments", f"session-{session_index}", [{"telemetry_data": rows}]
        )

    dataset = TelemetryActionDataset(store, "segments")
    stats = dataset.get_segment_info()["length_statistics"]

    assert len(dataset) == 4
    assert stats["count"] == 4
    assert stats["max"] == 12

    get_document = Mock(wraps=store.get_document)
    monkeypatch.setattr(store, "get_document", get_document)
    [(inputs, targets, weights, padding)] = list(dataset.get_session_batches(3))

    get_document.assert_called_once_with("segments", "session-3")
    assert inputs.shape == targets.shape == (1, 11, 1)
    assert weights.shape == padding.shape == (1, 11)
    assert not padding.any()
