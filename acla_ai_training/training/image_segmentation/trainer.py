"""Train image segmentation locally and publish its ONNX export to the backend."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import yaml

from . import DRIVING_USE_DIR, SEGMENTATION_METADATA, WORKSPACE_DIR, is_layer_name


def _print_validation_header(validator):
    # Progress bars truncate this header on narrow terminals; plain output wraps.
    print(validator.get_desc(), flush=True)


def _train_dataset(data: Path, model: str, **options):
    from ultralytics import YOLO

    network = YOLO(model, task="segment")
    if network.task != "segment":
        raise ValueError("Use a segmentation checkpoint or model YAML, such as yolo26n-seg.pt.")
    network.add_callback("on_val_start", _print_validation_header)
    names = yaml.safe_load(data.read_text(encoding="utf-8")).get("names", [])
    if isinstance(names, dict):
        names = names.values()
    has_boundaries = bool({"left_boundary", "right_boundary"}.intersection(names))
    if has_boundaries or any(label.endswith((" left", " right")) for label in names):
        # Flips keep class IDs, incorrectly turning left regions into right.
        options.update(fliplr=0.0, flipud=0.0, copy_paste=0.0)
    if has_boundaries:
        # Avoid further downsampling thin targets after the input image resize.
        options["mask_ratio"] = 1
    results = network.train(data=str(data), overlap_mask=False, **options)
    return network, results


def _dataset_layers(data: Path) -> tuple[str | None, dict[str, Path]]:
    config = yaml.safe_load(data.read_text(encoding="utf-8")) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Expected a dataset object in {data}.")
    layer = config.get("segmentationLayer")
    layers = config.get("segmentationLayers")
    if layer is None and layers is None:
        companion = data.parent / DRIVING_USE_DIR / "data.yaml"
        return None, {DRIVING_USE_DIR: companion} if companion.is_file() else {}
    if (
        not isinstance(layers, list) or not layers or layers[0] != layer
        or not all(is_layer_name(name) for name in layers) or len(set(layers)) != len(layers)
    ):
        raise ValueError(f"Invalid segmentation layer metadata in {data}.")

    companions = {}
    for name in layers[1:]:
        companion = data.parent / name / "data.yaml"
        config = yaml.safe_load(companion.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.get("segmentationLayer") != name:
            raise ValueError(f"Expected segmentation layer {name!r} in {companion}.")
        companions[name] = companion
    return layer, companions


def _write_run_metadata(run: Path, layer: str, layers: list[str]) -> None:
    target = run / SEGMENTATION_METADATA
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "segmentationLayer": layer, "segmentationLayers": layers,
    }, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)


def train_model(
    data: Path,
    *,
    model: str = "yolo26n-seg.pt",
    epochs: int = 100,
    imgsz: int = 768,
    batch: int = 8,
    device: str = "0",
    workers: int = 0,
    project: Path = WORKSPACE_DIR / "storage/image_segmentation/runs",
    name: str = "train",
    upload: bool = True,
    upload_name: str = "track-segments",
):
    data = data.resolve()
    if not data.is_file():
        raise FileNotFoundError(f"Dataset YAML does not exist: {data}")
    primary, companions = _dataset_layers(data)

    model_path = Path(model)
    if model_path.suffix == ".pt" and model_path.name == model and not model_path.is_file():
        # Give Ultralytics an absolute download target instead of the working directory.
        model = str(WORKSPACE_DIR / "storage/image_segmentation/pretrained" / model_path)
    options = dict(epochs=epochs, imgsz=imgsz, batch=batch, device=device, workers=workers)
    network, results = _train_dataset(
        data, model, project=str(project.resolve()), name=name, **options,
    )
    checkpoint = network.trainer.best
    if not checkpoint.is_file():
        checkpoint = network.trainer.last
    run = checkpoint.parent.parent
    if primary is not None:
        layers = [primary, *companions]
        _write_run_metadata(run, primary, layers)
    if companions:
        del network
    for layer, layer_data in companions.items():
        layer_run = run / layer
        layer_run.mkdir()
        if primary is not None:
            _write_run_metadata(layer_run, layer, layers)
        _train_dataset(
            layer_data, model, project=str(run), name=layer,
            exist_ok=True, **options,
        )

    if upload:
        from .publication import upload_checkpoint

        print(f"Exporting and uploading trained checkpoint as ONNX: {checkpoint}", flush=True)
        try:
            record = asyncio.run(upload_checkpoint(checkpoint, name=upload_name))
        except (OSError, ValueError, ImportError, RuntimeError, httpx.HTTPError) as exc:
            raise RuntimeError(
                f"Training completed, but ONNX export or backend upload failed: {exc}. "
                f"The local checkpoint is preserved at {checkpoint}. "
                "Use the upload command to publish it without retraining."
            ) from exc
        print(f"Model uploaded to backend: {record['_id']}", flush=True)
    return results
