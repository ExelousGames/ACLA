import json
from unittest.mock import AsyncMock

import pytest

from training.ml.segment_classifier.trainer import SegmentClassifierTrainer
from training.storage import JsonTelemetryStore


class _Store:
    def __init__(self, source_documents):
        self.source_documents = source_documents
        self.saved = {}

    def iter_documents(self, cache_key, include_ids=False):
        documents = self.saved.get(cache_key, self.source_documents.get(cache_key, {}))
        for document_id, payload in documents.items():
            yield (payload, document_id) if include_ids else payload

    def clear_cache(self, cache_key):
        self.saved[cache_key] = {}

    def save_document(self, cache_key, document_id, payload):
        self.saved.setdefault(cache_key, {})[str(document_id)] = payload
        return True


def _segment(segment_id, label="MSP", parent_id=None):
    segment = {
        "id": f"segment-{segment_id}",
        "labels": [label],
        "start_index": segment_id,
        "end_index": segment_id + 2,
        "telemetry_data": [{"speed": 40}, {"speed": 41}],
    }
    if parent_id is not None:
        segment["parent_id"] = parent_id
    return segment


def _trainer(store):
    trainer = SegmentClassifierTrainer.__new__(SegmentClassifierTrainer)
    trainer.store = store
    return trainer


def _saved_session_ids(store, *keys):
    return {
        session_id
        for key in keys
        for session_id in store.saved.get(key, {})
    }


@pytest.mark.asyncio
async def test_external_dataset_splits_are_written_to_the_managed_store(tmp_path):
    source = tmp_path / "segments.json"
    original = json.dumps([_segment(1), _segment(2)])
    source.write_text(original)
    store = JsonTelemetryStore(tmp_path / "store")
    trainer = _trainer(store)
    trainer._configure_training_backend = lambda: None
    trainer.fit_preprocessors = AsyncMock(side_effect=RuntimeError("stop after split"))

    with pytest.raises(RuntimeError, match="stop after split"):
        await trainer.train_model(annotation_cache_key=str(source))

    train_key, val_key = store.list_cache_keys()
    assert train_key.endswith("_train") and val_key.endswith("_val")
    assert all(len(store.get_document(key, "segments")) == 1 for key in (train_key, val_key))
    assert source.read_text() == original


@pytest.mark.asyncio
async def test_prepare_training_data_splits_samples_and_keeps_children_with_parent():
    store = _Store({
        "source": {
            "session-a": [
                _segment(1),
                _segment(101, label="MSP1", parent_id="segment-1"),
                _segment(2),
            ],
            "session-b": [_segment(3)],
            "session-c": [_segment(4)],
        }
    })

    await _trainer(store).prepare_training_data(
        "source",
        "train",
        "val",
        val_split=0.25,
    )

    train_records = [
        record for records in store.saved["train"].values() for record in records
    ]
    val_records = [
        record for records in store.saved["val"].values() for record in records
    ]
    train_parents = {record["id"] for record in train_records if not record.get("parent_id")}
    val_parents = {record["id"] for record in val_records if not record.get("parent_id")}

    assert len(train_parents) == 3
    assert len(val_parents) == 1
    assert train_parents.isdisjoint(val_parents)
    assert train_parents | val_parents == {
        "segment-1",
        "segment-2",
        "segment-3",
        "segment-4",
    }
    child_records = [
        record
        for record in train_records + val_records
        if record.get("parent_id")
    ]
    assert len(child_records) == 1
    child_partition = train_parents if child_records[0] in train_records else val_parents
    assert child_records[0]["parent_id"] in child_partition


@pytest.mark.asyncio
async def test_prepare_training_data_uses_only_selected_sessions():
    store = _Store({
        "source": {
            "session-a": [_segment(1)],
            "session-b": [_segment(2)],
            "session-c": [_segment(3)],
        }
    })

    await _trainer(store).prepare_training_data(
        "source",
        "train",
        "val",
        session_ids=["session-a", "session-c"],
    )

    assert _saved_session_ids(store, "train", "val") == {"session-a", "session-c"}


@pytest.mark.asyncio
async def test_prepare_training_data_rejects_empty_session_selection():
    store = _Store({"source": {"session-a": [_segment(1)]}})

    with pytest.raises(ValueError, match="At least one session"):
        await _trainer(store).prepare_training_data(
            "source",
            "train",
            "val",
            session_ids=[],
        )


@pytest.mark.asyncio
async def test_prepare_training_data_rejects_missing_selected_sessions():
    store = _Store({"source": {"session-a": [_segment(1)]}})

    with pytest.raises(ValueError, match="No annotation sessions.*session-missing"):
        await _trainer(store).prepare_training_data(
            "source",
            "train",
            "val",
            session_ids=["session-missing"],
        )


@pytest.mark.asyncio
async def test_zero_validation_split_keeps_every_session_in_training():
    store = _Store({
        "source": {
            "session-a": [_segment(1)],
            "session-b": [_segment(2)],
        }
    })

    await _trainer(store).prepare_training_data(
        "source",
        "train",
        "val",
        val_split=0,
    )

    assert _saved_session_ids(store, "train") == {"session-a", "session-b"}
    assert store.saved["val"] == {}


@pytest.mark.asyncio
async def test_positive_validation_split_requires_two_samples():
    store = _Store({"source": {"session-a": [_segment(1)]}})

    with pytest.raises(ValueError, match="at least two annotated samples"):
        await _trainer(store).prepare_training_data(
            "source",
            "train",
            "val",
            val_split=0.1,
        )


@pytest.mark.asyncio
async def test_training_splits_discard_track_labels_without_adding_metadata():
    import copy

    parent = _segment(1)
    parent["labels"] = ["silverstone", "silverstone1", "MSP", "ST1"]
    child = _segment(2, parent_id=parent["id"])
    child["labels"] = ["silverstone", "sliverstone6", "MSP1"]
    source = [parent, child, _segment(3)]
    original = copy.deepcopy(source)
    store = _Store({"source": {"session": source}})

    await _trainer(store).prepare_training_data("source", "train", "val", val_split=0.5)

    saved = {
        record["id"]: record
        for key in ("train", "val")
        for records in store.saved[key].values()
        for record in records
    }
    expected = copy.deepcopy(original)
    expected[0]["labels"] = ["MSP", "ST1"]
    expected[1]["labels"] = ["MSP1"]
    assert saved == {record["id"]: record for record in expected}
    assert source == original
