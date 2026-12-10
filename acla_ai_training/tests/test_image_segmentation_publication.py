from __future__ import annotations

import asyncio
import json
import sys
from email import policy
from email.parser import BytesParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from training import model_publication
from training.image_segmentation import publication
from training.image_segmentation.__main__ import main
from training.image_segmentation.trainer import train_model


@pytest.fixture
def trained(tmp_path, monkeypatch):
    run = tmp_path / "train7"
    weights = run / "weights"
    weights.mkdir(parents=True)
    checkpoint = weights / "best.pt"
    checkpoint.write_bytes(b"saved segmentation weights\x00\xff")
    last = weights / "last.pt"
    last.write_bytes(b"last checkpoint")
    artifact = weights / "best.onnx"
    artifact.write_bytes(b"exported ONNX graph\x00\xff")
    data = tmp_path / "data.yaml"
    data.write_text("names: [track, car]\n")
    saved_model = SimpleNamespace(
        task="segment", names={1: "car", 0: "track"},
        export=MagicMock(return_value=str(artifact)),
        ckpt={
            "train_args": {"model": "yolo11n-seg.pt", "epochs": 2, "imgsz": 128, "batch": 2},
            "train_metrics": {"metrics/mAP50(M)": 0.75},
        },
    )
    network = MagicMock(task="segment")
    network.trainer = SimpleNamespace(best=checkpoint, last=last)
    factory = MagicMock(side_effect=lambda *args, **kwargs: network if kwargs else saved_model)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=factory))
    return SimpleNamespace(
        checkpoint=checkpoint, artifact=artifact, last=last, data=data, network=network,
        saved_model=saved_model, factory=factory,
    )


def test_checkpoint_upload_sends_onnx_class_id_order_metadata_and_auth(trained, monkeypatch):
    backend = SimpleNamespace(
        base_url="http://backend", base_port="7001",
        ensure_connection=AsyncMock(return_value=True),
        get_auth_headers=lambda: {"Authorization": "Bearer test-token"},
    )
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(201, json={"_id": "saved-model"})

    client_type = httpx.AsyncClient
    monkeypatch.setattr(
        model_publication.httpx, "AsyncClient",
        lambda **kwargs: client_type(transport=httpx.MockTransport(handle), **kwargs),
    )
    record = asyncio.run(publication.upload_checkpoint(
        trained.checkpoint, name="race-boundaries", backend_service=backend,
    ))

    assert record == {"_id": "saved-model"}
    export_options = trained.saved_model.export.call_args.kwargs
    assert export_options["format"] == "onnx"
    assert export_options["imgsz"] == 128
    assert export_options["batch"] == 1
    assert export_options["dynamic"] is False
    assert len(requests) == 1
    request = requests[0]
    assert str(request.url) == "http://backend:7001/ai-model/ultralytics"
    assert request.headers["Authorization"] == "Bearer test-token"
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode() + request.content
    )
    parts = {part.get_param("name", header="content-disposition"): part for part in message.iter_parts()}
    assert set(parts) == {"file", "metadata"}
    assert parts["file"].get_filename() == "best.onnx"
    assert parts["file"].get_payload(decode=True) == trained.artifact.read_bytes()
    assert json.loads(parts["metadata"].get_payload(decode=True)) == {
        "name": "race-boundaries", "task": "segment", "classNames": ["track", "car"],
        "metadata": {
            "artifactFormat": "onnx",
            "trainingRunId": "train7", "baseModel": "yolo11n-seg.pt",
            "epochs": 2, "imgsz": 128, "batch": 2,
            "metrics": {"metrics/mAP50(M)": 0.75},
        },
    }


@pytest.mark.parametrize("problem", ["missing", "empty", "extension", "task", "name", "metrics"])
def test_invalid_checkpoint_fails_before_backend_connection(trained, problem):
    backend = SimpleNamespace(ensure_connection=AsyncMock())
    checkpoint = trained.checkpoint
    name = "track-segments"
    if problem == "missing":
        checkpoint = checkpoint.with_name("missing.pt")
    elif problem == "empty":
        checkpoint.write_bytes(b"")
    elif problem == "extension":
        checkpoint = checkpoint.with_suffix(".json")
    elif problem == "task":
        trained.saved_model.task = "detect"
    elif problem == "name":
        name = " "
    else:
        trained.saved_model.ckpt["train_metrics"] = {"map50": float("nan")}

    with pytest.raises(ValueError):
        asyncio.run(publication.upload_checkpoint(checkpoint, name=name, backend_service=backend))
    backend.ensure_connection.assert_not_awaited()
    trained.saved_model.export.assert_not_called()


@pytest.mark.parametrize("problem", ["missing", "empty", "pt", "failure"])
def test_failed_export_never_uploads_checkpoint(trained, problem):
    backend = SimpleNamespace(ensure_connection=AsyncMock())
    before = trained.checkpoint.read_bytes()
    if problem == "missing":
        trained.artifact.unlink()
    elif problem == "empty":
        trained.artifact.write_bytes(b"")
    elif problem == "pt":
        trained.saved_model.export.return_value = str(trained.checkpoint)
    else:
        trained.saved_model.export.side_effect = RuntimeError("export failed")

    with pytest.raises((ValueError, RuntimeError)):
        asyncio.run(publication.upload_checkpoint(trained.checkpoint, backend_service=backend))

    backend.ensure_connection.assert_not_awaited()
    assert trained.checkpoint.read_bytes() == before


@pytest.mark.parametrize("best_exists", [True, False])
def test_successful_training_publishes_actual_run_checkpoint(trained, monkeypatch, capsys, best_exists):
    if not best_exists:
        trained.checkpoint.unlink()
    upload = AsyncMock(return_value={"_id": "saved-model"})
    monkeypatch.setattr(publication, "upload_checkpoint", upload)

    result = train_model(trained.data, upload_name="race-boundaries")

    assert result is trained.network.train.return_value
    upload.assert_awaited_once_with(
        trained.checkpoint if best_exists else trained.last, name="race-boundaries",
    )
    assert "Model uploaded to backend: saved-model" in capsys.readouterr().out


def test_failed_training_never_uploads(trained, monkeypatch):
    upload = AsyncMock()
    monkeypatch.setattr(publication, "upload_checkpoint", upload)
    trained.network.train.side_effect = RuntimeError("training failed")
    with pytest.raises(RuntimeError, match="training failed"):
        train_model(trained.data)
    upload.assert_not_awaited()


def test_paired_training_runs_both_datasets_before_publishing(trained, monkeypatch):
    driving_use = trained.data.parent / "driving-use" / "data.yaml"
    driving_use.parent.mkdir()
    driving_use.write_text("names: [directly drivable, alternative road]\n")
    road_network = MagicMock(task="segment")
    trained.factory.side_effect = [trained.network, road_network]
    upload = AsyncMock(return_value={"_id": "saved-model"})
    monkeypatch.setattr(publication, "upload_checkpoint", upload)
    road_network.train.side_effect = lambda **kwargs: upload.assert_not_awaited()

    assert train_model(trained.data) is trained.network.train.return_value

    assert trained.network.train.call_args.kwargs["data"] == str(trained.data)
    options = road_network.train.call_args.kwargs
    assert options["data"] == str(driving_use)
    assert Path(options["project"]) == trained.checkpoint.parent.parent
    assert options["name"] == "driving-use"
    upload.assert_awaited_once_with(trained.checkpoint, name="track-segments")


def test_pair_upload_links_specific_companion_before_publishing_surface(trained, monkeypatch):
    checkpoint = trained.checkpoint.parent.parent / "driving-use" / "weights" / "last.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"driving-use checkpoint")
    artifact = checkpoint.with_suffix(".onnx")
    artifact.write_bytes(b"driving-use graph")
    road_model = SimpleNamespace(
        task="segment", names={0: "alternative road", 1: "directly drivable"},
        ckpt=trained.saved_model.ckpt, export=MagicMock(return_value=str(artifact)),
    )
    trained.factory.side_effect = [trained.saved_model, road_model]
    sent = []
    companion_id = "a" * 24

    async def send(_, model_file, filename, metadata):
        sent.append((model_file.read(), filename, metadata))
        return {"_id": companion_id if len(sent) == 1 else "b" * 24}

    monkeypatch.setattr(publication, "upload_ultralytics_model", send)
    record = asyncio.run(publication.upload_checkpoint(trained.checkpoint, backend_service=object()))

    assert record == {"_id": "b" * 24}
    assert len(sent) == 2
    road, surface = sent
    assert road[:2] == (artifact.read_bytes(), "last.onnx")
    assert road[2]["classNames"] == ["alternative road", "directly drivable"]
    assert road[2]["metadata"]["segmentationLayer"] == "driving-use"
    assert surface[:2] == (trained.artifact.read_bytes(), "best.onnx")
    assert surface[2]["metadata"]["drivingUseModelId"] == companion_id


def test_incomplete_pair_does_not_publish_surface(trained, monkeypatch):
    (trained.checkpoint.parent.parent / "driving-use").mkdir()
    send = AsyncMock()
    monkeypatch.setattr(publication, "upload_ultralytics_model", send)

    with pytest.raises(ValueError, match="Checkpoint is missing"):
        asyncio.run(publication.upload_checkpoint(trained.checkpoint, backend_service=object()))

    send.assert_not_awaited()


def test_named_training_and_upload_preserve_layers_in_onnx_and_backend_metadata(trained, monkeypatch):
    import onnx

    layers = ["scenery", "routes"]
    trained.data.write_text("names: [track, car]\nsegmentationLayer: scenery\nsegmentationLayers: [scenery, routes]\n")
    route_data = trained.data.parent / "routes" / "data.yaml"
    route_data.parent.mkdir()
    route_data.write_text("names: [exit lane]\nsegmentationLayer: routes\nsegmentationLayers: [routes]\n")
    run = trained.checkpoint.parent.parent
    route_checkpoint = run / "routes" / "weights" / "best.pt"
    route_artifact = route_checkpoint.with_suffix(".onnx")
    route_network = MagicMock(task="segment")

    def save_route_weights(**kwargs):
        route_checkpoint.parent.mkdir()
        route_checkpoint.write_bytes(b"routes checkpoint")

    route_network.train.side_effect = save_route_weights
    route_model = SimpleNamespace(
        task="segment", names={0: "exit lane"}, ckpt=trained.saved_model.ckpt,
        export=MagicMock(return_value=str(route_artifact)),
    )
    trained.factory.side_effect = [trained.network, route_network, trained.saved_model, route_model]

    train_model(trained.data, upload=False)

    assert Path(route_network.train.call_args.kwargs["data"]) == route_data
    assert route_network.train.call_args.kwargs["name"] == "routes"
    for layer, folder, artifact in (("scenery", run, trained.artifact), ("routes", run / "routes", route_artifact)):
        assert json.loads((folder / "segmentation.json").read_text()) == {
            "segmentationLayer": layer, "segmentationLayers": layers,
        }
        graph = onnx.helper.make_model(onnx.helper.make_graph([], layer, [], []))
        onnx.helper.set_model_props(graph, {"task": "segment"})
        onnx.save(graph, artifact)

    sent = []
    role_id = "a" * 24

    async def send(_, model_file, filename, info):
        graph = onnx.load_model_from_string(model_file.read())
        sent.append((info["metadata"], {entry.key: entry.value for entry in graph.metadata_props}))
        return {"_id": role_id if len(sent) == 1 else "b" * 24}

    monkeypatch.setattr(publication, "upload_ultralytics_model", send)
    asyncio.run(publication.upload_checkpoint(trained.checkpoint, backend_service=object()))

    assert [info["segmentationLayer"] for info, _ in sent] == ["routes", "scenery"]
    assert [info["segmentationPrimary"] for info, _ in sent] == [False, True]
    assert sent[1][0]["segmentationLayerModelIds"] == {"routes": role_id}
    for info, props in sent:
        assert info["segmentationLayers"] == json.loads(props["segmentationLayers"]) == layers
        assert props["segmentationLayer"] == info["segmentationLayer"]
        assert props["task"] == "segment"


@pytest.mark.parametrize("failure", [httpx.ReadTimeout("upload timed out"), RuntimeError("export failed")])
def test_publication_failure_reports_preserved_checkpoint_without_retry(trained, monkeypatch, failure):
    before = trained.checkpoint.read_bytes()
    upload = AsyncMock(side_effect=failure)
    monkeypatch.setattr(publication, "upload_checkpoint", upload)

    with pytest.raises(RuntimeError, match="Training completed, but ONNX export or backend upload failed") as error:
        train_model(trained.data)

    assert str(trained.checkpoint) in str(error.value)
    assert trained.checkpoint.read_bytes() == before
    upload.assert_awaited_once()


@pytest.mark.parametrize("command", ["train", "train-labelme"])
def test_training_commands_upload_by_default_and_allow_offline_runs(trained, monkeypatch, command):
    from training.image_segmentation import splits

    monkeypatch.setattr(splits, "prepare_training_dataset", lambda *args, **kwargs: trained.data)
    upload = AsyncMock(return_value={"_id": "saved-model"})
    monkeypatch.setattr(publication, "upload_checkpoint", upload)
    args = [command, "--upload-name", "race-boundaries"]
    if command == "train":
        args += ["--data", str(trained.data)]
    else:
        args += [str(trained.data.parent)]

    assert main(args) == 0
    upload.assert_awaited_once_with(trained.checkpoint, name="race-boundaries")
    upload.reset_mock()
    assert main([*args, "--no-upload"]) == 0
    upload.assert_not_awaited()


def test_upload_command_publishes_without_retraining(trained, monkeypatch, capsys):
    upload = AsyncMock(return_value={"_id": "saved-model"})
    monkeypatch.setattr(publication, "upload_checkpoint", upload)
    assert main(["upload", str(trained.checkpoint), "--name", "race-boundaries"]) == 0
    upload.assert_awaited_once_with(trained.checkpoint, name="race-boundaries")
    trained.network.train.assert_not_called()
    assert "saved-model" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["train", "train-labelme", "upload"])
def test_all_segmentation_publication_paths_send_only_onnx(trained, monkeypatch, command):
    from training.image_segmentation import splits

    monkeypatch.setattr(splits, "prepare_training_dataset", lambda *args, **kwargs: trained.data)
    backend = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "app.integrations.backend.client", SimpleNamespace(backend_service=backend))
    sent = []

    async def send(service, model_file, filename, metadata):
        sent.append((filename, model_file.read(), metadata))
        return {"_id": "saved-model"}

    monkeypatch.setattr(publication, "upload_ultralytics_model", send)
    args = {
        "train": ["--data", str(trained.data)],
        "train-labelme": [str(trained.data.parent)],
        "upload": [str(trained.checkpoint)],
    }[command]
    assert main([command, *args]) == 0
    assert len(sent) == 1
    filename, content, metadata = sent[0]
    assert Path(filename).suffix == ".onnx"
    assert content == trained.artifact.read_bytes()
    assert content != trained.checkpoint.read_bytes()
    assert metadata["metadata"]["artifactFormat"] == "onnx"


@pytest.mark.parametrize("command", ["upload", "train"])
def test_cli_upload_failure_exits_nonzero(trained, monkeypatch, capsys, command):
    monkeypatch.setattr(publication, "upload_checkpoint", AsyncMock(side_effect=ConnectionError("offline")))
    args = ["upload", str(trained.checkpoint)] if command == "upload" else ["train", "--data", str(trained.data)]
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert "offline" in capsys.readouterr().err
