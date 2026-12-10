from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml
from PIL import Image

from training.image_segmentation import DEFAULT_LABELS, PACKAGE_DIR, WORKSPACE_DIR, read_label_layers, read_labels
from training.image_segmentation.__main__ import main
from training.image_segmentation.dataset import prepare_dataset
from training.image_segmentation.trainer import train_model


def _annotation(folder: Path, *, labels=("asphalt road",), name="frame") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 50)).save(folder / f"{name}.png")
    path = folder / f"{name}.json"
    path.write_text(json.dumps({
        "imagePath": f"{name}.png", "imageWidth": 100, "imageHeight": 50,
        "shapes": [
            {"label": label, "shape_type": "polygon", "points": [[0, 0], [100, 0], [50, 50]]}
            for label in labels
        ],
    }))
    return path


def test_preparation_preserves_classes_polygons_and_nested_names(tmp_path):
    labels = read_label_layers()["road-surface"]
    _annotation(tmp_path / "train/session_a", labels=labels)
    _annotation(tmp_path / "train/session_b", labels=("car", "car"))
    _annotation(tmp_path / "val/session_c", labels=())
    Image.new("RGB", (100, 50)).save(tmp_path / "train/unreviewed.png")
    for folder, name in (("train/session_a", "frame"), ("val/session_c", "frame"), ("train", "unreviewed")):
        (tmp_path / folder / f"{name}.position.json").write_text(json.dumps({
            "session_id": folder, "image": f"{name}.png",
            "references": [[1, 2, 3], [4, 5, 6]], "target": [[0, 0, 0], [0, 0, 0]],
        }))
    original = (tmp_path / "train/session_a/frame.json").read_bytes()

    data = prepare_dataset(tmp_path / "train", tmp_path / "val", tmp_path / "output")

    assert yaml.safe_load(data.read_text()) == {
        "train": "images/train", "val": "images/val", "names": labels,
        "segmentationLayer": "road-surface", "segmentationLayers": ["road-surface"],
    }
    rows = (data.parent / "labels/train/session_a/frame.txt").read_text().splitlines()
    assert len(rows) == len(labels)
    for label, row in zip(labels, rows):
        assert [float(value) for value in row.split()] == [labels.index(label), 0, 0, 1, 0, 0.5, 1]
    assert len((data.parent / "labels/train/session_b/frame.txt").read_text().splitlines()) == 2
    assert (data.parent / "labels/val/session_c/frame.txt").read_text() == ""
    assert not (data.parent / "images/train/unreviewed.png").exists()
    assert (data.parent / "images/train/session_a/frame.png").read_bytes() == (
        tmp_path / "train/session_a/frame.png"
    ).read_bytes()
    assert (tmp_path / "train/session_a/frame.json").read_bytes() == original


def test_surface_and_driving_use_export_independent_targets(tmp_path):
    train, val = tmp_path / "train", tmp_path / "val"
    paired = _annotation(train, labels=("asphalt road", "alternative road"))
    _annotation(val, labels=("asphalt road", "directly drivable"))
    _annotation(train, name="surface_only")
    _annotation(train, labels=("directly drivable",), name="use_only")
    _annotation(train, labels=(), name="background")
    before = paired.read_bytes()

    surface_yaml = prepare_dataset(train, val, tmp_path / "output")
    surface = surface_yaml.parent
    driving_use = surface / "driving-use"
    surface_data = yaml.safe_load(surface_yaml.read_text())
    use_data = yaml.safe_load((driving_use / "data.yaml").read_text())
    surface_names = surface_data["names"]
    use_names = use_data["names"]

    assert surface_names == read_label_layers()["road-surface"]
    assert use_names == read_label_layers()["driving-use"]
    assert surface_data["segmentationLayer"] == "road-surface"
    assert surface_data["segmentationLayers"] == ["road-surface", "driving-use"]
    assert use_data["segmentationLayer"] == "driving-use"
    assert sorted(p.name for p in (surface / "labels/train").glob("*.txt")) == [
        "background.txt", "frame.txt", "surface_only.txt",
    ]
    assert sorted(p.name for p in (driving_use / "labels/train").glob("*.txt")) == [
        "frame.txt", "use_only.txt",
    ]
    surface_class, *surface_points = (surface / "labels/train/frame.txt").read_text().split()
    use_class, *use_points = (driving_use / "labels/train/frame.txt").read_text().split()
    assert surface_names[int(surface_class)] == "asphalt road"
    assert use_names[int(use_class)] == "alternative road"
    assert surface_points == use_points
    assert paired.read_bytes() == before


def test_missing_driving_use_split_does_not_export_partial_pair(tmp_path):
    train, val = tmp_path / "train", tmp_path / "val"
    _annotation(train, labels=("asphalt road", "directly drivable"))
    _annotation(val)

    output = tmp_path / "output"
    with pytest.raises(ValueError, match="driving use dataset needs annotated frames"):
        prepare_dataset(train, val, output)
    assert not output.exists()


def test_custom_json_names_determine_dataset_layers(tmp_path):
    layer_dir = tmp_path / "custom"
    layer_dir.mkdir()
    (layer_dir / "a.json").write_text(json.dumps({"layer": "routes", "labels": ["exit lane"]}))
    (layer_dir / "b.json").write_text(json.dumps({
        "layer": "scenery", "primary": True, "labels": ["guardrail", "trees"],
    }))
    train, val = tmp_path / "train", tmp_path / "val"
    for split in (train, val):
        _annotation(split, labels=("exit lane", "trees"))

    data = prepare_dataset(train, val, tmp_path / "output", labels_file=layer_dir)

    config = yaml.safe_load(data.read_text())
    assert config["segmentationLayer"] == "scenery"
    assert config["segmentationLayers"] == ["scenery", "routes"]
    assert read_labels(layer_dir) == ["guardrail", "trees", "exit lane"]
    assert (data.parent / "labels/train/frame.txt").read_text().startswith("1 ")
    routes = data.parent / "routes"
    assert yaml.safe_load((routes / "data.yaml").read_text())["segmentationLayer"] == "routes"
    assert (routes / "labels/train/frame.txt").read_text().startswith("0 ")


@pytest.mark.parametrize(("change", "message"), [
    ({"label": "gravel"}, "Unknown label"),
    ({"shape_type": "rectangle"}, "Only polygon"),
    ({"points": [[0, 0], [10, 10]]}, "at least three"),
    ({"points": [[0, 0], [10, 10], [20, 20]]}, "nonzero area"),
    ({"points": [[0, 0], [101, 0], [50, 50]]}, "inside the image"),
    ({"points": [[0, 0], [float("nan"), 0], [50, 50]]}, "finite numbers"),
])
def test_bad_polygons_fail_before_writing_output(tmp_path, change, message):
    _annotation(tmp_path / "train")
    path = _annotation(tmp_path / "val")
    annotation = json.loads(path.read_text())
    annotation["shapes"][0].update(change)
    path.write_text(json.dumps(annotation))

    with pytest.raises(ValueError, match=message):
        prepare_dataset(tmp_path / "train", tmp_path / "val", tmp_path / "output")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("problem", ["missing_image", "wrong_size", "duplicate_image"])
def test_invalid_image_references_are_rejected(tmp_path, problem):
    _annotation(tmp_path / "train")
    path = _annotation(tmp_path / "val")
    annotation = json.loads(path.read_text())
    if problem == "missing_image":
        annotation["imagePath"] = "missing.png"
    elif problem == "wrong_size":
        annotation["imageWidth"] = 200
    else:
        annotation["imagePath"] = "../train/frame.png"
    path.write_text(json.dumps(annotation))

    with pytest.raises(ValueError, match=str(path)):
        prepare_dataset(tmp_path / "train", tmp_path / "val", tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_custom_labels_and_external_relative_image_path(tmp_path):
    path = _annotation(tmp_path / "train", labels=("barrier",))
    _annotation(tmp_path / "val", labels=("barrier",))
    images = tmp_path / "images"
    images.mkdir()
    (path.parent / "frame.png").rename(images / "frame.png")
    annotation = json.loads(path.read_text())
    annotation["imagePath"] = "../images/frame.png"
    path.write_text(json.dumps(annotation))
    labels = tmp_path / "labels.txt"
    labels.write_text("track\nbarrier\n")

    data = prepare_dataset(tmp_path / "train", tmp_path / "val", tmp_path / "out", labels_file=labels)

    assert (data.parent / "labels/train/frame.txt").read_text().startswith("1 ")
    assert yaml.safe_load(data.read_text())["names"] == ["track", "barrier"]


def test_refuses_missing_split_and_existing_output(tmp_path):
    _annotation(tmp_path / "train")
    with pytest.raises(ValueError, match="No Labelme JSON annotations in val"):
        prepare_dataset(tmp_path / "train", tmp_path / "val", tmp_path / "out")
    _annotation(tmp_path / "val")
    data = prepare_dataset(tmp_path / "train", tmp_path / "val", tmp_path / "out")
    before = data.read_bytes()
    with pytest.raises(FileExistsError):
        prepare_dataset(tmp_path / "train", tmp_path / "val", tmp_path / "out")
    assert data.read_bytes() == before


@pytest.fixture
def labelme_shutdown(monkeypatch):
    from training.image_segmentation import processes

    stop = MagicMock()
    monkeypatch.setattr(processes, "stop_existing_labelme", stop)
    return stop


@pytest.mark.parametrize("annotated_only", [False, True])
def test_desktop_launcher_uses_same_python_and_shared_labels(tmp_path, monkeypatch, labelme_shutdown, annotated_only):
    from training.image_segmentation import __main__ as cli

    def start(command):
        labelme_shutdown.assert_called_once_with()
        return 0

    launch = MagicMock(side_effect=start)
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(cli.subprocess, "call", launch)

    assert main(["annotate", str(tmp_path), *(["--annotated-only"] if annotated_only else [])]) == 0
    command = launch.call_args.args[0]
    assert ("--annotated-only" in command) is annotated_only
    assert command[:3] == [sys.executable, str(PACKAGE_DIR / "labelme_editor.py"), str(tmp_path)]
    assert command[command.index("--labels") + 1] == str(DEFAULT_LABELS)
    config = yaml.safe_load(Path(command[command.index("--config") + 1]).read_text())
    assert config["validate_label"] == "exact"
    assert config["with_image_data"] is False


@pytest.mark.parametrize("with_images", [False, True])
@pytest.mark.parametrize("annotated_only", [False, True])
def test_headless_launcher_opens_browser_with_optional_images(tmp_path, monkeypatch, with_images, labelme_shutdown, annotated_only):
    from training.image_segmentation import __main__ as cli
    from training.image_segmentation import browser

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    def start(command):
        labelme_shutdown.assert_called_once_with()
        return 7

    launch = MagicMock(side_effect=start)
    monkeypatch.setattr(browser, "run_browser", launch)
    images = [str(tmp_path)] if with_images else []

    assert main(["annotate", *images, *(["--annotated-only"] if annotated_only else [])]) == 7
    command = launch.call_args.args[0]
    assert ("--annotated-only" in command) is annotated_only
    assert command[:2] == [sys.executable, str(PACKAGE_DIR / "labelme_editor.py")]
    assert command[2:2 + len(images)] == images
    assert command[2 + len(images)] == "--labels"


def test_browser_flag_overrides_desktop_display(monkeypatch, labelme_shutdown):
    from training.image_segmentation import __main__ as cli
    from training.image_segmentation import browser

    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    launch = MagicMock(return_value=0)
    monkeypatch.setattr(browser, "run_browser", launch)

    assert main(["annotate", "--browser"]) == 0
    labelme_shutdown.assert_called_once_with()
    launch.assert_called_once()


def test_failed_shutdown_does_not_launch_a_replacement(monkeypatch, labelme_shutdown):
    from training.image_segmentation import __main__ as cli
    from training.image_segmentation import browser

    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    desktop = MagicMock()
    web = MagicMock()
    monkeypatch.setattr(cli.subprocess, "call", desktop)
    monkeypatch.setattr(browser, "run_browser", web)
    labelme_shutdown.side_effect = RuntimeError("Previous session did not stop")

    with pytest.raises(SystemExit) as exc:
        main(["annotate"])

    assert exc.value.code == 2
    desktop.assert_not_called()
    web.assert_not_called()


@pytest.mark.parametrize("plugin_dir", ["/fake/cv2/qt/plugins", "/custom/qt/plugins"])
@pytest.mark.parametrize("annotated_only", [False, True])
def test_labelme_child_removes_only_opencv_qt_paths(monkeypatch, plugin_dir, annotated_only):
    from training.image_segmentation import labelme_editor

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(__file__="/fake/cv2/__init__.py"))
    monkeypatch.setattr(labelme_editor.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setenv("QT_QPA_PLATFORM_PLUGIN_PATH", plugin_dir)
    monkeypatch.setenv("QT_QPA_FONTDIR", "/fake/cv2/qt/fonts")
    monkeypatch.setattr(sys, "argv", ["labelme_editor.py", "/images", *(["--annotated-only"] if annotated_only else [])])
    create_window = MagicMock(wraps=labelme_editor.create_main_window)
    monkeypatch.setattr(labelme_editor, "create_main_window", create_window)

    def start_labelme(*args, **kwargs):
        assert sys.argv == ["labelme_editor.py", "/images"]
        assert "QT_QPA_FONTDIR" not in labelme_editor.os.environ
        expected = plugin_dir if plugin_dir.startswith("/custom") else None
        assert labelme_editor.os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH") == expected

    launch = MagicMock(side_effect=start_labelme)

    class Window:
        def __init__(self, *, config_overrides):
            self.config = config_overrides

    labelme_cli = SimpleNamespace(MainWindow=Window, main=launch)
    monkeypatch.setitem(sys.modules, "labelme", SimpleNamespace(__main__=labelme_cli))
    labelme_editor.main()
    create_window.assert_called_once_with(Window, annotated_only=annotated_only, labels=read_labels())
    window = labelme_cli.MainWindow(config_overrides={"auto_save": True})
    assert window.config == {"auto_save": True, "labels": read_labels()}
    launch.assert_called_once_with()


def test_train_cli_passes_dataset_and_device_to_segmentation_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data.yaml"
    data.write_text("names: [track]\n")
    model = MagicMock(task="segment")
    factory = MagicMock(return_value=model)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=factory))

    assert main([
        "train", "--no-upload", "--data", str(data), "--epochs", "2", "--imgsz", "128",
        "--batch", "2", "--device", "0", "--project", str(tmp_path / "runs"),
    ]) == 0

    factory.assert_called_once_with(
        str(WORKSPACE_DIR / "storage/image_segmentation/pretrained/yolo26n-seg.pt"), task="segment",
    )
    model.train.assert_called_once_with(
        data=str(data), epochs=2, imgsz=128, batch=2, device="0", workers=0,
        project=str(tmp_path / "runs"), name="train", overlap_mask=False,
    )


def test_detection_checkpoint_cannot_silently_train_boxes(tmp_path, monkeypatch):
    data = tmp_path / "data.yaml"
    data.touch()
    model = MagicMock(task="detect")
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda *a, **kw: model))

    with pytest.raises(ValueError, match="segmentation checkpoint"):
        train_model(data, model="yolo11n.pt")
    model.train.assert_not_called()
