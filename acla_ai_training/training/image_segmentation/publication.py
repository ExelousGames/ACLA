"""Export segmentation checkpoints as ONNX for the backend model API."""

from __future__ import annotations

import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any

from training.model_publication import upload_ultralytics_model

from . import DRIVING_USE_DIR, DRIVING_USE_LABELS, SEGMENTATION_METADATA, is_layer_name


def _export_checkpoint(checkpoint: Path, name: str, **layer_metadata) -> tuple[Path, dict[str, Any]]:
    if checkpoint.suffix.lower() != ".pt":
        raise ValueError("Model file must use the .pt extension")
    if not checkpoint.is_file() or not checkpoint.stat().st_size:
        raise ValueError(f"Checkpoint is missing or empty: {checkpoint}")
    if not name.strip() or len(name) > 200:
        raise ValueError("Model name must contain 1 to 200 characters")

    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    if model.task != "segment":
        raise ValueError("Only segmentation checkpoints can be published by this component")
    names = model.names
    args = model.ckpt.get("train_args", {})
    metadata = {
        "name": name.strip(),
        "task": "segment",
        "classNames": [names[index] for index in range(len(names))],
        "metadata": {
            "artifactFormat": "onnx",
            "trainingRunId": checkpoint.parent.parent.name,
            "baseModel": args.get("model"),
            "epochs": args.get("epochs"),
            "imgsz": args.get("imgsz"),
            "batch": args.get("batch"),
            "metrics": model.ckpt.get("train_metrics", {}),
            **layer_metadata,
        },
    }
    # Reject invalid JSON metrics before exporting or transferring the model.
    json.dumps(metadata, allow_nan=False)
    artifact = Path(model.export(
        format="onnx", imgsz=args.get("imgsz", 768), batch=1, dynamic=False,
        device="cpu", opset=17, simplify=False, nms=None,
    ))
    if artifact.suffix.lower() != ".onnx" or not artifact.is_file() or not artifact.stat().st_size:
        raise ValueError(f"ONNX export is missing or empty: {artifact}")
    if layer_metadata:
        import onnx

        graph = onnx.load(artifact, load_external_data=False)
        properties = {entry.key: entry.value for entry in graph.metadata_props}
        properties.update(
            segmentationLayer=layer_metadata["segmentationLayer"],
            segmentationLayers=json.dumps(layer_metadata["segmentationLayers"]),
        )
        onnx.helper.set_model_props(graph, properties)
        with TemporaryDirectory(dir=artifact.parent, prefix=".onnx-") as directory:
            temporary = Path(directory) / artifact.name
            onnx.save(graph, temporary)
            temporary.replace(artifact)
    return artifact, metadata


async def upload_checkpoint(
    checkpoint: Path,
    *,
    name: str = "track-segments",
    backend_service=None,
) -> dict[str, Any]:
    """Publish the primary segmentation model with links to its companion layers."""
    checkpoint = checkpoint.resolve()
    run = checkpoint.parent.parent
    manifest = run / SEGMENTATION_METADATA
    named_layers = manifest.is_file()
    if named_layers:
        config = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError(f"Expected a segmentation metadata object in {manifest}.")
        layer = config.get("segmentationLayer")
        layers = config.get("segmentationLayers")
        if (
            not isinstance(layers, list) or not layers or layer not in layers
            or not all(is_layer_name(value) for value in layers) or len(set(layers)) != len(layers)
        ):
            raise ValueError(f"Invalid segmentation layer metadata in {manifest}.")
        if layer != layers[0]:
            raise ValueError("Upload the parent run's primary checkpoint to publish all layers.")
        companions = layers[1:]
        artifact, metadata = _export_checkpoint(
            checkpoint, name, segmentationLayer=layer, segmentationLayers=layers, segmentationPrimary=True,
        )
    else:
        if run.name == DRIVING_USE_DIR:
            raise ValueError("Upload the parent run's surface checkpoint to publish both models.")
        companions = [DRIVING_USE_DIR] if (run / DRIVING_USE_DIR).is_dir() else []
        artifact, metadata = _export_checkpoint(checkpoint, name)

    exported = {}
    class_names = set(metadata["classNames"])
    for layer in companions:
        weights = run / layer / "weights"
        layer_checkpoint = weights / "best.pt"
        if not layer_checkpoint.is_file():
            layer_checkpoint = weights / "last.pt"
        if named_layers:
            layer_artifact, details = _export_checkpoint(
                layer_checkpoint, f"track-{layer}",
                segmentationLayer=layer, segmentationLayers=layers, segmentationPrimary=False,
            )
        else:
            layer_artifact, details = _export_checkpoint(layer_checkpoint, f"track-{layer}")
            details["metadata"]["segmentationLayer"] = layer
            if class_names & DRIVING_USE_LABELS or set(details["classNames"]) - DRIVING_USE_LABELS:
                raise ValueError("The surface and driving-use checkpoints must have separate label sets.")
        names = set(details["classNames"])
        if not names or class_names & names:
            raise ValueError("Segmentation layer checkpoints must have separate label sets.")
        class_names.update(names)
        exported[layer] = (layer_artifact, details)

    if backend_service is None:
        from app.integrations.backend.client import backend_service

    linked = {}
    for layer, (layer_artifact, details) in exported.items():
        with layer_artifact.open("rb") as model_file:
            record = await upload_ultralytics_model(backend_service, model_file, layer_artifact.name, details)
        model_id = record.get("_id")
        if not isinstance(model_id, str) or not re.fullmatch(r"[a-f\d]{24}", model_id):
            raise ValueError(f"The backend did not return a valid model ID for layer {layer!r}.")
        linked[layer] = model_id
    if linked and named_layers:
        metadata["metadata"]["segmentationLayerModelIds"] = linked
    if DRIVING_USE_DIR in linked:
        metadata["metadata"]["drivingUseModelId"] = linked[DRIVING_USE_DIR]

    with artifact.open("rb") as model_file:
        return await upload_ultralytics_model(
            backend_service, model_file, artifact.name, metadata,
        )
