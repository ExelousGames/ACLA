import json

from training.storage import JsonTelemetryStore


def test_saves_one_json_file_per_document_with_inline_metadata(tmp_path):
    store = JsonTelemetryStore(tmp_path)
    session = [{"sample": 1, "position": float("nan")}, {"sample": 2}]
    assert store.save_document("sessions", "session-1", session, metadata={"map": "spa"})
    assert store.save_document("sessions", "session-2", [{"sample": 3}])
    lap_id = "acc|spa|car/model|grip2"
    assert store.save_document("top_laps", lap_id, [{"sample": 2}], metadata={"lap_num": 4})

    assert sorted(path.name for path in store.dataset_directory("sessions").iterdir()) == [
        "session-1.json", "session-2.json",
    ]
    path = store.dataset_directory("sessions") / "session-1.json"
    contents = json.loads(path.read_text())
    assert contents["metadata"]["map"] == "spa"
    assert contents["metadata"]["document_id"] == "session-1"
    assert contents["metadata"]["record_count"] == 2
    assert contents["data"] == [{"sample": 1, "position": None}, {"sample": 2}]
    assert list(store.iter_documents("sessions", include_ids=True)) == [
        (contents["data"], "session-1"), ([{"sample": 3}], "session-2"),
    ]

    lap_path, = store.dataset_directory("top_laps").iterdir()
    assert lap_path.suffix == ".json"
    assert json.loads(lap_path.read_text())["metadata"]["lap_num"] == 4
    assert store.list_document_ids("top_laps") == [lap_id]
    assert store.get_document("top_laps", lap_id) == [{"sample": 2}]


def test_rewrites_are_atomic_and_custom_datasets_are_discoverable(tmp_path):
    store = JsonTelemetryStore(tmp_path / "store")
    store.register_directory("annotations", tmp_path / "custom")
    assert store.save_document("annotations", "session-1", [{"label": "EA"}])
    assert not store.save_document("annotations", "session-1", [object()])
    assert store.get_document("annotations", "session-1") == [{"label": "EA"}]
    assert store.save_document("annotations", "session-1", [{"label": "RM"}])
    assert store.get_document("annotations", "session-1") == [{"label": "RM"}]
    assert store.list_cache_keys() == ["annotations"]
    assert store.get_cache_metadata("annotations").document_count == 1
    assert list((tmp_path / "custom" / "annotations").iterdir()) == [
        tmp_path / "custom" / "annotations" / "session-1.json",
    ]
    assert store.delete_document("annotations", "session-1")
    assert not store.has_cached_data("annotations")



def test_single_file_dataset_backups_restore_every_document(tmp_path):
    from training.storage.backup import create_telemetry_backup, restore_telemetry_backup

    store = JsonTelemetryStore(tmp_path / "store")
    output = tmp_path / "export" / "annotations.json"
    store.register_path("annotations", output)
    assert store.save_document("annotations", "one", [{"label": "EA"}])
    assert store.save_document("annotations", "two", [{"label": "RM"}])
    assert store.list_document_ids("annotations") == ["one", "two"]
    backup = create_telemetry_backup(store)
    assert backup["manifest"]["file_count"] == 1
    assert store.delete_document("annotations", "one")
    assert store.get_document("annotations", "one") is None
    assert store.get_document("annotations", "two") == [{"label": "RM"}]

    restored = JsonTelemetryStore(store.store_dir)
    restore_telemetry_backup(backup["backup"]["filename"], restored)
    assert restored.dataset_path("annotations") == output
    assert restored.get_document("annotations", "one") == [{"label": "EA"}]
    assert restored.get_document("annotations", "two") == [{"label": "RM"}]
