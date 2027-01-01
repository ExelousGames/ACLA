"""Labelme polygon/polyline annotation and Ultralytics training for racing images."""

import json
import re
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = PACKAGE_DIR.parents[1]
DEFAULT_LABELS = PACKAGE_DIR / "label_layers"
SEGMENTATION_METADATA = "segmentation.json"
DRIVING_USE_DIR = "driving-use"  # Directory used by previously prepared datasets and runs.
MERGED_LABELS = {
    "track": "asphalt road",
    "pit lane": "asphalt road",
    "Outfield asphalt road": "asphalt road",
    "outfield asphalt road": "asphalt road",
    "racing track white line": "white line",
    "dash line": "white line",
    "destoryable": "fence",
} | {
    f"{label} {side}": label
    for label in ("curb", "grass", "fence", "sand", "forest", "buildings")
    for side in ("left", "right")
} | {
    f"{label} {side}": "white line"
    for label in ("outfield asphalt road", "racing track white line", "pit lane")
    for side in ("left", "right")
}


def is_layer_name(layer: object) -> bool:
    return (
        isinstance(layer, str)
        and re.fullmatch(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", layer) is not None
        and layer not in {"images", "labels", "weights"}
    )


def read_label_layers(path: Path = DEFAULT_LABELS) -> dict[str, list[str]]:
    """Read layer definitions in display order, with the primary layer first."""
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"No label layer JSON files in {path}.")
    layers = {}
    seen_labels = set()
    primary = None
    for file in files:
        definition = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(definition, dict):
            raise ValueError(f"{file}: Expected a label layer object.")
        layer = definition.get("layer")
        if not is_layer_name(layer):
            raise ValueError(f"{file}: Layer needs a lowercase name suitable for a directory.")
        if layer in layers:
            raise ValueError(f"{file}: Duplicate layer name {layer!r}.")
        labels = definition.get("labels")
        if not isinstance(labels, list) or not labels or any(
            not isinstance(label, str) or not label.strip() for label in labels
        ):
            raise ValueError(f"{file}: Layer needs a nonempty list of class names.")
        if len(labels) != len(set(labels)) or seen_labels.intersection(labels):
            raise ValueError(f"{file}: Class names must be unique across label layers.")
        is_primary = definition.get("primary", False)
        if not isinstance(is_primary, bool):
            raise ValueError(f"{file}: 'primary' must be true or false.")
        if is_primary:
            if primary is not None:
                raise ValueError(f"{file}: Only one label layer may be primary.")
            primary = layer
        layers[layer] = labels
        seen_labels.update(labels)
    if len(layers) > 1 and primary is None:
        raise ValueError(f"{path}: Mark the primary label layer with 'primary': true.")
    if primary is not None:
        return {primary: layers.pop(primary), **layers}
    return layers


def read_labels(path: Path = DEFAULT_LABELS) -> list[str]:
    if path.is_dir() or path.suffix.lower() == ".json":
        return [label for labels in read_label_layers(path).values() for label in labels]
    labels = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("The labels file must contain unique, nonempty class names.")
    return labels


# Compatibility for checkpoints and flat label files using the original taxonomy.
DRIVING_USE_LABELS = frozenset(read_label_layers().get(DRIVING_USE_DIR, ()))
