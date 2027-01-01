from __future__ import annotations

import json
import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from training.image_segmentation import PACKAGE_DIR
from training.image_segmentation.labelme_editor import create_main_window, polyline_polygon_points


def test_ai_annotation_can_resolve_a_cached_model(monkeypatch):
    download = pytest.importorskip("labelme.widgets.download")
    import osam

    model_type = osam.apis.get_model_type_by_name("efficientsam:10m")
    # Exercise Labelme's AI drawing path without downloading model weights.
    monkeypatch.setattr(model_type, "get_size", lambda: 1)
    assert download.download_ai_model("efficientsam:10m", parent=None)


@pytest.mark.parametrize("points", [
    [(10, 20), (30, 20)],
    [(20, 10), (20, 30)],
    [(10, 10), (30, 30)],
    [(10, 20), (10.01, 20)],
])
def test_straight_polygon_preserves_width_and_flat_end_caps(points):
    polygon = polyline_polygon_points(points, 6)

    assert len(polygon) == 4
    for center in points:
        cap = sorted(polygon, key=lambda point: math.dist(point, center))[:2]
        assert ((cap[0][0] + cap[1][0]) / 2, (cap[0][1] + cap[1][1]) / 2) == pytest.approx(center)
        assert math.dist(*cap) == pytest.approx(6)


def test_straight_polygon_follows_both_sides_without_crossing_the_centerline():
    assert set(polyline_polygon_points([(10, 20), (20, 20), (30, 20)], 8)) == {
        (10, 24), (30, 24), (30, 16), (10, 16),
    }


def normal_crossings(polygon, center, tangent):
    length = math.hypot(*tangent)
    nx, ny = -tangent[1] / length, tangent[0] / length
    distances = []
    for start, end in zip(polygon, polygon[1:] + polygon[:1]):
        ex, ey = end[0] - start[0], end[1] - start[1]
        denominator = nx * ey - ny * ex
        if abs(denominator) < 1e-8:
            continue
        dx, dy = start[0] - center[0], start[1] - center[1]
        along_edge = (dx * ny - dy * nx) / denominator
        if 0 <= along_edge < 1:
            distances.append((dx * ey - dy * ex) / denominator)
    # A normal through a sharp bend can also cross a distant part of the stroke.
    return [max(distance for distance in distances if distance < 0),
            min(distance for distance in distances if distance > 0)]


@pytest.mark.parametrize("turn", [-1, 1])
@pytest.mark.parametrize("width", [2, 8, 15, 32])
def test_bends_add_smooth_inner_and_outer_edges_at_constant_width(turn, width):
    polygon = polyline_polygon_points([(10, 60), (60, 60), (60, 60 + turn * 50)], width)
    assert 8 <= len(polygon) <= 20

    # Removing nearly collinear vertices must preserve straight-section width
    # to subpixel precision as well as keeping the curved edges smooth.
    assert normal_crossings(polygon, (20, 60), (1, 0)) == pytest.approx([-width / 2, width / 2], abs=0.1)
    assert normal_crossings(polygon, (60, 60 + turn * 40), (0, turn)) == pytest.approx([-width / 2, width / 2], abs=0.1)

    trim = min(width, 25)
    tolerance = min(0.5, width * 0.025) + 0.1
    for t in (0.1, 0.25, 0.5, 0.75, 0.9):
        # Quadratic centerline from the incoming tangent through the click to
        # the outgoing tangent. Measure each edge, not just a vertex-pair gap.
        center = (60 - trim * (1 - t) ** 2, 60 + turn * trim * t ** 2)
        tangent = (1 - t, turn * t)
        assert normal_crossings(polygon, center, tangent) == pytest.approx([-width / 2, width / 2], abs=tolerance)


@pytest.mark.parametrize("angle", [-135, -120, -45, 45, 120, 135])
def test_sharp_and_gentle_bends_preserve_width(angle):
    width = 15
    dx, dy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    polygon = polyline_polygon_points([(-200, 0), (0, 0), (200 * dx, 200 * dy)], width)
    trim = width / (1 + dx)
    for t in (0.1, 0.25, 0.5, 0.75, 0.9):
        center = (trim * (t * t * dx - (1 - t) ** 2), trim * t * t * dy)
        tangent = (1 - t + t * dx, t * dy)
        assert normal_crossings(polygon, center, tangent) == pytest.approx([-width / 2, width / 2], abs=0.5)


@pytest.mark.parametrize("points", [
    [(10, 10), (30, 10), (10, 10)],  # Reversal.
    [(10, 10), (30, 10), (11, 11)],  # Almost a reversal.
    [(10, 10), (12, 10), (12, 12)],  # Segments shorter than the width.
    [(10, 10), (30, 10), (30, 30), (50, 30)],  # Opposing adjacent bends.
])
def test_tight_and_adjacent_bends_produce_finite_nonzero_edges(points):
    polygon = polyline_polygon_points(points, 8)
    assert len(polygon) >= 4
    assert all(math.isfinite(value) for point in polygon for value in point)
    assert all(math.dist(start, end) > 0 for start, end in zip(polygon, polygon[1:] + polygon[:1]))
    assert all(6 <= x <= 54 and 6 <= y <= 34 for x, y in polygon)


def test_repeated_clicks_do_not_add_degenerate_edges():
    assert polyline_polygon_points([(10, 20), (10, 20), (30, 20)], 8) == polyline_polygon_points(
        [(10, 20), (30, 20)], 8,
    )


@pytest.mark.parametrize("width", [0, -1, float("nan"), float("inf")])
def test_invalid_width_is_rejected(width):
    with pytest.raises(ValueError, match="width"):
        polyline_polygon_points([(10, 20), (30, 20)], width)


@pytest.mark.parametrize("points", [[], [(10, 20)], [(10, 20), (10, 20)]])
def test_centerline_needs_two_distinct_points(points):
    with pytest.raises(ValueError, match="distinct points"):
        polyline_polygon_points(points, 8)


@pytest.fixture
def editor(tmp_path, monkeypatch):
    app_module = pytest.importorskip("labelme.app")
    from PyQt5 import QtCore, QtGui, QtWidgets

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.delenv("QT_QPA_PLATFORM_PLUGIN_PATH", raising=False)
    monkeypatch.delenv("QT_QPA_FONTDIR", raising=False)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    # Keep window preferences isolated from the user's annotation session.
    settings = QtCore.QSettings(str(tmp_path / "settings.ini"), QtCore.QSettings.IniFormat)
    monkeypatch.setattr(app_module.QtCore, "QSettings", lambda *args: settings)
    image = QtGui.QImage(100, 100, QtGui.QImage.Format_RGB32)
    image.fill(QtCore.Qt.white)
    image_path = tmp_path / "frame.png"
    image.save(str(image_path))
    window = create_main_window(app_module.MainWindow)(
        config_file=PACKAGE_DIR / "labelme.yaml", file_or_dir=str(image_path),
        config_overrides={"labels": ["track"]},
    )
    monkeypatch.setattr(window._label_dialog, "popup", lambda *args, **kwargs: ("track", {}, None, ""))
    yield window, image_path.with_suffix(".json")
    window.close()
    window.deleteLater()
    app.processEvents()


def finish_polyline(window, points):
    from PyQt5 import QtCore
    from labelme._shape import Shape

    canvas = window._canvas_widgets.canvas
    shape = Shape(shape_type="linestrip")
    for x, y in points:
        shape.add_point(QtCore.QPointF(x, y))
    canvas._current = shape
    canvas._finalize()
    return canvas


def region(points, shape_type="polygon"):
    from labelme._shape import Shape
    from PyQt5.QtCore import QPointF

    shape = Shape(label="track", shape_type=shape_type)
    for point in points:
        shape.add_point(QPointF(*point))
    shape.close()
    return shape


def brush_stroke(canvas, *positions):
    from PyQt5 import QtCore, QtGui, QtWidgets

    def send(kind, position, button, buttons):
        local = (QtCore.QPointF(*position) + canvas._compute_image_origin_offset()) * canvas.scale
        event = QtGui.QMouseEvent(kind, local, button, buttons, QtCore.Qt.NoModifier)
        QtWidgets.QApplication.sendEvent(canvas, event)

    left, none = QtCore.Qt.LeftButton, QtCore.Qt.NoButton
    send(QtCore.QEvent.MouseButtonPress, positions[0], left, left)
    for position in positions[1:]:
        send(QtCore.QEvent.MouseMove, position, none, left)
    send(QtCore.QEvent.MouseButtonRelease, positions[-1], left, none)


def test_overlap_tool_follows_single_visible_selection_and_edit_mode(editor):
    from PyQt5 import QtCore, QtWidgets

    window, _ = editor
    brush = window._overlap_brush
    canvas = window._canvas_widgets.canvas
    left = window.findChild(QtWidgets.QToolBar, "CreateShapeToolsToolBar")
    assert brush.action in left.actions()
    assert window.toolBarArea(brush.radius.parentWidget()) == QtCore.Qt.TopToolBarArea
    assert not brush.action.isEnabled()
    window._insert_shapes([region([(5, 5), (30, 5), (30, 30)]), region([(15, 5), (50, 5), (50, 30)])])
    assert not brush.action.isEnabled()
    labels = window._docks.label_list
    labels.clearSelection()
    labels.select_item(labels[0])
    assert brush.action.isEnabled()
    brush.action.trigger()
    assert brush.action.isChecked()
    labels[0].setCheckState(QtCore.Qt.Unchecked)
    assert not brush.action.isEnabled() and not brush.action.isChecked()
    labels[0].setCheckState(QtCore.Qt.Checked)
    brush.action.trigger()
    window._actions.edit_mode.trigger()
    assert not brush.action.isChecked() and brush.action.isEnabled()
    brush.action.trigger()
    window._actions.create_mode.trigger()
    assert not brush.action.isChecked() and not brush.action.isEnabled()
    assert not canvas.selected_shapes


def test_overlap_brush_only_moves_in_range_points_inside_checked_areas(editor):
    from PyQt5.QtCore import QPointF, Qt

    window, annotation = editor
    canvas = window._canvas_widgets.canvas
    target = region([(5, 5), (45, 30), (40, 35), (45, 40), (35, 45), (5, 80)])
    obstacle = region([(40, 10), (90, 10), (90, 80), (40, 80)])
    hidden = region([(10, 10), (39, 75)], "rectangle")
    window._insert_shapes([target, obstacle, hidden])
    canvas.select_shapes([target])
    window._docks.label_list[2].setCheckState(Qt.Unchecked)
    canvas.scale = 2.5
    brush = window._overlap_brush
    brush.radius.setValue(6)
    brush.action.trigger()
    original = json.loads(annotation.read_text())["shapes"]
    backups = len(canvas.shape_backups)
    brush_stroke(canvas, (35, 45))  # Hidden area only.
    brush_stroke(canvas, (40, 35))  # Touching the edge, both interior points outside the circle.
    assert len(canvas.shape_backups) == backups
    assert json.loads(annotation.read_text())["shapes"] == original

    brush_stroke(canvas, (45, 30))
    assert 39 <= target.points[1].x() < 40
    assert target.points[1].y() == pytest.approx(30)
    assert target.points[2:] == [QPointF(*point) for point in original[0]["points"][2:]]
    assert canvas.selected_shapes == [target]
    brush.radius.setValue(16)
    brush_stroke(canvas, (45, 30))
    assert 39 <= target.points[3].x() < 40
    saved = json.loads(annotation.read_text())["shapes"]
    assert saved[1:] == original[1:]
    assert saved[0]["points"][4:] == original[0]["points"][4:]
    assert len(canvas.shape_backups) == backups + 2
    window.undo_shape_edit()
    window.undo_shape_edit()
    assert json.loads(annotation.read_text())["shapes"] == original


def test_overlap_drag_sweeps_between_events_and_undoes_as_one_edit(editor):
    window, annotation = editor
    canvas = window._canvas_widgets.canvas
    target = region([(10, 10), (55, 20), (55, 50), (55, 80), (10, 90)])
    window._insert_shapes([
        target, region([(40, 0), (56, 100)], "rectangle"), region([(54, 0), (90, 100)], "rectangle"),
    ])
    canvas.select_shapes([target])
    window._overlap_brush.radius.setValue(2)
    window._overlap_brush.action.trigger()
    original = json.loads(annotation.read_text())["shapes"]
    backups = len(canvas.shape_backups)
    brush_stroke(canvas, (55, 20), (55, 80))
    assert all(39 <= p.x() < 40 for p in target.points[1:4])
    assert len(canvas.shape_backups) == backups + 1
    assert window._actions.undo.isEnabled()
    assert json.loads(annotation.read_text())["shapes"][0]["points"] == [[p.x(), p.y()] for p in target.points]
    window.undo_shape_edit()
    assert not window._overlap_brush.action.isEnabled()
    assert json.loads(annotation.read_text())["shapes"] == original


def test_overlap_brush_respects_image_edges_and_rechecks_visibility(editor):
    from PyQt5.QtCore import QPointF, Qt

    window, annotation = editor
    canvas = window._canvas_widgets.canvas
    target = region([(2, 50), (80, 20), (80, 80)])
    window._insert_shapes([
        target, region([(0, 0), (40, 100)], "rectangle"), region([(40, 0), (100, 100)], "rectangle"),
    ])
    canvas.select_shapes([target])
    window._overlap_brush.action.trigger()
    original = annotation.read_bytes()
    brush_stroke(canvas, (2, 50))
    assert annotation.read_bytes() == original  # No free space in the image.
    window._docks.label_list[2].setCheckState(Qt.Unchecked)
    brush_stroke(canvas, (2, 50))
    assert 40 < target.points[0].x() <= 41
    assert target.points[0].y() == pytest.approx(50)
    assert target.points[1:] == [QPointF(80, 20), QPointF(80, 80)]


def test_escape_cancels_unfinished_overlap_stroke(editor):
    from PyQt5 import QtCore, QtTest

    window, annotation = editor
    canvas = window._canvas_widgets.canvas
    target = region([(5, 5), (45, 50), (5, 95)])
    window._insert_shapes([target, region([(40, 10), (90, 90)], "rectangle")])
    canvas.select_shapes([target])
    window._overlap_brush.action.trigger()
    original = annotation.read_bytes()
    backups = len(canvas.shape_backups)
    pos = ((target.points[1] + canvas._compute_image_origin_offset()) * canvas.scale).toPoint()
    QtTest.QTest.mousePress(canvas, QtCore.Qt.LeftButton, pos=pos)
    assert target.points[1].x() < 40
    QtTest.QTest.keyClick(canvas, QtCore.Qt.Key_Escape)
    QtTest.QTest.mouseRelease(canvas, QtCore.Qt.LeftButton, pos=pos)
    assert not window._overlap_brush.action.isChecked()
    assert target.points[1] == QtCore.QPointF(45, 50)
    assert annotation.read_bytes() == original
    assert len(canvas.shape_backups) == backups


def test_annotated_filter_controls_nested_file_list_navigation_and_search(editor):
    window, annotation = editor
    window._switch_canvas_mode(edit=False, create_mode="polyline_polygon")
    finish_polyline(window, [(10, 20), (30, 20)])
    saved = annotation.read_bytes()
    nested = annotation.parent / "session"
    nested.mkdir()
    annotated = nested / "frame_2.png"
    unannotated = nested / "frame_3.png"
    for image in (annotated, unannotated):
        window._image.save(str(image))
    data = json.loads(saved)
    data["imagePath"] = annotated.name
    annotated.with_suffix(".json").write_text(json.dumps(data))
    unannotated.with_suffix(".position.json").write_text("{}")
    window._load_from_file_or_dir(str(annotation.parent))
    all_images = window.image_list
    assert len(all_images) == 3
    window._load_file(str(unannotated))

    action = window._annotated_only_action
    assert action in window._menus.view.actions()
    action.trigger()
    assert window.image_list == [str(annotation.with_suffix(".png")), str(annotated)]
    assert window._image_path == window.image_list[0]
    window._open_next_image()
    assert window._image_path == str(annotated)
    window._open_next_image()
    assert window._image_path == str(annotated)
    window._open_prev_image()
    assert window._image_path == str(annotation.with_suffix(".png"))

    window._docks.file_search.setText("frame_3")
    assert window.image_list == []
    assert window._image_path is None
    assert not window._canvas_widgets.canvas.isEnabled()
    window._docks.file_search.clear()
    window._open_next_image()
    window._open_next_image()
    action.trigger()
    assert window.image_list == all_images
    assert window._image_path == str(annotated)
    assert annotation.read_bytes() == saved
    assert not unannotated.with_suffix(".json").exists()


@pytest.mark.parametrize("open_later", [False, True])
def test_annotated_only_startup_includes_saved_empty_annotations(editor, open_later):
    from labelme.app import MainWindow

    original, annotation = editor
    assert original.save_labels(str(annotation))
    original._image.save(str(annotation.with_name("unannotated.png")))
    window = create_main_window(MainWindow, annotated_only=True)(
        config_file=PACKAGE_DIR / "labelme.yaml",
        file_or_dir=None if open_later else str(annotation.parent),
        config_overrides={"labels": ["track"]},
    )
    try:
        if open_later:
            window._load_from_file_or_dir(str(annotation.parent))
        assert window._annotated_only_action.isChecked()
        assert window.image_list == [str(annotation.with_suffix(".png"))]
        assert window._image_path == window.image_list[0]
        assert window._canvas_widgets.canvas.shapes == []
    finally:
        window.close()
        window.deleteLater()


def test_cancelling_annotated_filter_preserves_unsaved_work(editor, monkeypatch):
    from PyQt5 import QtWidgets

    window, _ = editor
    window._actions.save_auto.setChecked(False)
    window._switch_canvas_mode(edit=False, create_mode="polyline_polygon")
    finish_polyline(window, [(10, 20), (30, 20)])
    current_image, images = window._image_path, window.image_list
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *args: QtWidgets.QMessageBox.Cancel)

    window._annotated_only_action.trigger()

    assert not window._annotated_only_action.isChecked()
    assert window._image_path == current_image
    assert window.image_list == images
    assert window._is_changed
    assert len(window._canvas_widgets.canvas.shapes) == 1
    window.mark_clean()


def test_polygon_tool_saves_polygon_and_keeps_undo_history(editor):
    window, annotation = editor
    action = dict(window._actions.draw)["polyline_polygon"]
    assert action.isEnabled()
    assert action in window._menus.edit.actions()
    action.trigger()
    assert not action.isEnabled()
    assert window._actions.create_line_strip_mode.isEnabled()
    canvas = finish_polyline(window, [(10, 20), (30, 20), (60, 40)])

    saved = json.loads(annotation.read_text())["shapes"]
    assert len(saved) == 1
    assert saved[0]["shape_type"] == "polygon"
    assert saved[0]["label"] == "track"
    assert len(saved[0]["points"]) > 6
    assert canvas.shape_backups[-1][-1].shape_type == "polygon"

    finish_polyline(window, [(10, 60), (30, 60)])
    assert len(canvas.shapes) == 2
    window.undo_shape_edit()
    assert len(canvas.shapes) == 1

    # An edit followed by undo restores the generated polygon, not its centerline.
    original = list(canvas.shapes[0].points)
    canvas.shapes[0].points[0] = original[0] + type(original[0])(2, 1)
    canvas.backup_shapes()
    window.undo_shape_edit()
    assert canvas.shapes[0].shape_type == "polygon"
    assert canvas.shapes[0].points == original


def test_width_setting_controls_new_polygon_and_clips_to_image(editor, monkeypatch):
    from PyQt5 import QtWidgets

    window, annotation = editor
    monkeypatch.setattr(QtWidgets.QInputDialog, "getDouble", lambda *args: (12.0, True))
    window._set_polygon_width()
    monkeypatch.setattr(QtWidgets.QInputDialog, "getDouble", lambda *args: (99.0, False))
    window._set_polygon_width()
    window._switch_canvas_mode(edit=False, create_mode="polyline_polygon")
    finish_polyline(window, [(10, 3), (90, 3)])
    assert sorted(json.loads(annotation.read_text())["shapes"][0]["points"]) == [
        [10, 0], [10, 9], [90, 0], [90, 9],
    ]


def test_cancelled_label_resumes_centerline_and_can_finish_again(editor, monkeypatch):
    window, annotation = editor
    window._switch_canvas_mode(edit=False, create_mode="polyline_polygon")
    monkeypatch.setattr(window._label_dialog, "popup", lambda *args: (None, {}, None, ""))
    canvas = finish_polyline(window, [(10, 20), (30, 20)])
    assert not annotation.exists()
    assert canvas.shapes == []
    assert canvas._current.shape_type == "linestrip"
    assert [(p.x(), p.y()) for p in canvas._current.points] == [(10, 20), (30, 20)]
    assert canvas._line.points == [canvas._current.points[-1], canvas._current.points[0]]

    monkeypatch.setattr(window._label_dialog, "popup", lambda *args: ("track", {}, None, ""))
    canvas._finalize()
    assert json.loads(annotation.read_text())["shapes"][0]["shape_type"] == "polygon"


def test_switching_back_to_normal_polyline_preserves_linestrip(editor):
    window, annotation = editor
    window._switch_canvas_mode(edit=False, create_mode="polyline_polygon")
    window._actions.create_line_strip_mode.trigger()
    finish_polyline(window, [(10, 20), (30, 20)])
    assert json.loads(annotation.read_text())["shapes"][0]["shape_type"] == "linestrip"
    window.close_file()
    assert not dict(window._actions.draw)["polyline_polygon"].isEnabled()


@pytest.mark.parametrize("provider,title", [("custom", "Custom Annotate"), ("yolo26x", "YOLO26x Annotate")])
def test_auto_annotation_button_appends_saves_and_undoes_predictions(editor, provider, title):
    from PyQt5 import QtCore, QtWidgets

    window, annotation = editor
    window._switch_canvas_mode(edit=False, create_mode="polyline_polygon")
    canvas = finish_polyline(window, [(10, 20), (30, 20)])
    original = json.loads(annotation.read_text())["shapes"]
    predicted_label = "other" if provider == "yolo26x" else "track"

    def predict(image, labels):
        assert QtCore.QThread.currentThread() != window.thread()
        assert image.mode == "RGB" and image.size == (100, 100)
        assert labels == ["track"]
        return [{"label": predicted_label, "points": [[10, 10], [90, 10], [50, 90]]}]

    annotator_attribute = "_backend_annotator" if provider == "custom" else "_yolo26x_annotator"
    setattr(window, annotator_attribute, SimpleNamespace(predict=predict, model_name="test-model"))
    action = getattr(window, f"_{provider}_annotate_action")
    assert action.text() == title
    assert action.isEnabled()
    assert action in window._menus.edit.actions()
    assert any(action in toolbar.actions() for toolbar in window.findChildren(QtWidgets.QToolBar))
    action.trigger()

    saved = json.loads(annotation.read_text())["shapes"]
    assert saved[:1] == original
    assert saved[1]["label"] == predicted_label
    assert saved[1]["shape_type"] == "polygon"
    assert saved[1]["points"] == [[10, 10], [90, 10], [50, 90]]
    assert len(canvas.shapes) == 2
    assert window._actions.undo.isEnabled()
    window.undo_shape_edit()
    assert len(canvas.shapes) == 1
    assert canvas.shapes[0].points == canvas.shape_backups[-1][0].points
    window.close_file()
    assert not action.isEnabled()


def test_yolo26x_other_regions_can_be_reopened_and_manually_relabeled(editor):
    window, annotation = editor
    predictions = [
        {"label": "other", "points": [[10, 10], [40, 10], [25, 40]]},
        {"label": "other", "points": [[50, 50], [90, 50], [70, 90]]},
    ]
    window._yolo26x_annotator = SimpleNamespace(
        predict=MagicMock(return_value=predictions), model_name="YOLO26x",
    )

    window._yolo26x_annotate_action.trigger()

    saved = json.loads(annotation.read_text())["shapes"]
    assert [shape["label"] for shape in saved] == ["other", "other"]
    assert window._config["labels"] == ["track"]
    assert window._docks.unique_label_list.find_label_item("other") is not None
    assert window._docks.unique_label_list.find_label_item("person") is None
    assert window._docks.unique_label_list.find_label_item("car") is None

    window.close_file()
    window._load_file(str(annotation))

    canvas = window._canvas_widgets.canvas
    assert [shape.label for shape in canvas.shapes] == ["other", "other"]
    canvas.select_shapes([canvas.shapes[0]])
    window._edit_label()

    relabeled = json.loads(annotation.read_text())["shapes"]
    assert [shape["label"] for shape in relabeled] == ["track", "other"]
    assert [shape["points"] for shape in relabeled] == [shape["points"] for shape in saved]


@pytest.mark.parametrize("failure", [None, RuntimeError("Backend unavailable")])
@pytest.mark.parametrize("provider,title", [("custom", "Custom Annotate"), ("yolo26x", "YOLO26x Annotate")])
def test_empty_or_failed_prediction_preserves_annotations(editor, monkeypatch, failure, provider, title):
    from PyQt5 import QtWidgets

    window, annotation = editor
    window._switch_canvas_mode(edit=False, create_mode="polyline_polygon")
    canvas = finish_polyline(window, [(10, 20), (30, 20)])
    saved = annotation.read_bytes()
    backups = len(canvas.shape_backups)
    warning = MagicMock()
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", warning)
    annotator_attribute = "_backend_annotator" if provider == "custom" else "_yolo26x_annotator"
    setattr(window, annotator_attribute, SimpleNamespace(
        predict=MagicMock(return_value=[], side_effect=failure), model_name="test-model",
    ))
    getattr(window, f"_{provider}_annotate_action").trigger()

    assert annotation.read_bytes() == saved
    assert len(canvas.shape_backups) == backups
    assert len(canvas.shapes) == 1
    if failure:
        warning.assert_called_once_with(window, f"{title} Failed", "Backend unavailable")
    else:
        warning.assert_not_called()


@pytest.mark.parametrize("provider", ["custom", "yolo26x"])
def test_auto_annotation_is_disabled_while_drawing(editor, provider):
    window, _ = editor
    action = getattr(window, f"_{provider}_annotate_action")
    window._on_drawing_polygon_changed(True)
    assert not action.isEnabled()
    window._on_drawing_polygon_changed(False)
    assert action.isEnabled()
    window.close_file()
    window._on_drawing_polygon_changed(False)
    assert not action.isEnabled()


def test_position_window_follows_images_and_keeps_annotations_separate(editor):
    from PyQt5 import QtCore, QtWidgets

    window, annotation = editor
    images = [annotation.with_suffix(".png"), annotation.with_name("frame_2.png"), annotation.with_name("frame_10.png")]
    for index, image in enumerate(images):
        window._image.save(str(image))
        image.with_suffix(".position.json").write_text(json.dumps({
            "session_id": "session-a", "image": image.name,
            "references": [[index * 10, 0, 2], [index * 10, 0, 6]],
            "target": [[0, 0, 2], [0, 0, 6]],
            "driver_position": [index * 10, 0, 0],
        }))
    original_positions = [image.with_suffix(".position.json").read_bytes() for image in images]
    window._load_file(str(images[0]))
    panel = window._position_panel
    floating = window._position_window
    action = floating.toggleViewAction()
    assert action in window._menus.view.actions()
    assert not action.isChecked()
    action.trigger()
    assert floating.isVisible() and floating.isFloating()
    assert floating.allowedAreas() == QtCore.Qt.NoDockWidgetArea
    assert panel.radius.value() == 100
    assert len(panel.context.frames) == 3
    assert panel.context.current_index == 0
    assert len(panel.map.scene().items()) == 6  # Three paths and three current markers.
    assert "Centerline: X=0.000, Y=0.000, Z=6.000" in panel.status.text()
    assert "Reference lap: X=0.000, Y=0.000, Z=2.000" in panel.status.text()
    assert "Driver: X=0.000, Y=0.000, Z=0.000" in panel.status.text()
    markers = [item for item in panel.map.scene().items() if isinstance(item, QtWidgets.QGraphicsEllipseItem)]
    assert sorted((item.pos().x(), item.pos().y()) for item in markers) == [(0, -6), (0, -2), (0, 0)]
    assert window._canvas_widgets.canvas.shapes == []
    assert not annotation.exists()

    # Saved Labelme annotations can be reopened alongside the position sidecars.
    window._switch_canvas_mode(edit=False, create_mode="polyline_polygon")
    finish_polyline(window, [(10, 20), (30, 20)])
    saved = annotation.read_bytes()
    window._load_file(str(annotation))
    assert len(window._canvas_widgets.canvas.shapes) == 1
    assert panel.context.current_index == 0
    window._load_file(str(images[1]))
    assert panel.context.current_index == 1
    assert panel.context.frames[1].driver == (10, 0, 0)
    assert "frame_2.png" in panel.status.text()
    assert "Centerline: X=10.000, Y=0.000, Z=6.000" in panel.status.text()
    assert "Reference lap: X=10.000, Y=0.000, Z=2.000" in panel.status.text()
    assert "Driver: X=10.000, Y=0.000, Z=0.000" in panel.status.text()

    coordinates = panel.status.text()
    panel.radius.setValue(0)
    assert len(panel.context.frames) == 1
    assert panel.context.current_index == 0
    panel.axes.setCurrentIndex(1)
    assert len(panel.map.scene().items()) == 6
    assert panel.status.text().splitlines()[1:] == coordinates.splitlines()[1:]
    floating.close()
    assert not action.isChecked()
    action.trigger()
    window.close_file()
    assert panel.context is None
    assert panel.map.scene().items() == []
    assert "X=" not in panel.status.text()
    assert annotation.read_bytes() == saved
    assert [image.with_suffix(".position.json").read_bytes() for image in images] == original_positions


@pytest.mark.parametrize("position_contents", [None, "{broken", '{"session_id":"a"}'])
def test_position_window_clears_stale_paths_when_data_is_unavailable(editor, position_contents):
    window, annotation = editor
    image = annotation.with_suffix(".png")
    position = image.with_suffix(".position.json")
    position.write_text(json.dumps({
        "session_id": "a", "image": image.name,
        "references": [[0, 0, 0], [0, 0, 0]], "target": [[0, 0, 0], [0, 0, 0]],
        "driver_position": [0, 0, 0],
    }))
    window._load_file(str(image))
    assert window._position_panel.context is not None
    if position_contents is None:
        position.unlink()
    else:
        position.write_text(position_contents)
    window._load_file(str(image))
    assert window._position_panel.context is None
    assert window._position_panel.map.scene().items() == []
    assert "position data" in window._position_panel.status.text()
    assert "X=" not in window._position_panel.status.text()
    assert window._canvas_widgets.canvas.isEnabled()


def test_position_window_visibility_and_floating_layout_are_restored(editor):
    window, _ = editor
    window._position_window.toggleViewAction().trigger()
    window.close()

    reopened = type(window)(
        config_file=PACKAGE_DIR / "labelme.yaml", config_overrides={"labels": ["track"]},
    )
    try:
        assert reopened._position_window.toggleViewAction().isChecked()
        assert reopened._position_window.isFloating()
        reopened._position_window.close()
    finally:
        reopened.close()
        reopened.deleteLater()
