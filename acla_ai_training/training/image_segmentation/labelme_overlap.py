"""Circular brush for moving Labelme vertices out of other visible regions."""

from weakref import WeakSet

import numpy as np
from labelme import _shape, utils
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import QEvent, QPointF, Qt


def _visible_areas(canvas, target):
    for shape in canvas.shapes:
        if shape is target or not shape.visible:
            continue
        if shape.shape_type in ("polygon", "rectangle", "oriented_rectangle", "circle"):
            path = _shape._build_path(shape=shape)
            path.closeSubpath()
        elif shape.mask is not None:
            path = QtGui.QPainterPath()
            # Labelme pads the mask by one pixel before tracing its contours.
            _shape._build_shape_mask_contour_path(
                path=path, mask=shape.mask, origin=shape.points[0] - QPointF(1, 1), scale=1,
            )
        else:
            continue
        yield path


def _free_edges(canvas, areas):
    # Leave half a pixel of clearance. Subtract from the image so the closest
    # exit cannot be off the canvas or inside another overlapping annotation.
    stroke = QtGui.QPainterPathStroker()
    stroke.setWidth(1)
    free = QtGui.QPainterPath()
    free.addRect(0, 0, canvas.pixmap.width(), canvas.pixmap.height())
    for area in areas:
        free = free.subtracted(area.united(stroke.createStroke(area)))
    edges = []
    for polygon in free.simplified().toSubpathPolygons():
        for a, b in zip(polygon, polygon[1:]):
            if a != b:
                edges.append((a.x(), a.y(), b.x(), b.y()))
    return np.array(edges)


def _nearest_exit(point, edges):
    starts = edges[:, :2]
    directions = edges[:, 2:] - starts
    delta = (point.x(), point.y()) - starts
    t = (delta * directions).sum(axis=1) / (directions ** 2).sum(axis=1)
    offsets = directions * t.clip(0, 1)[:, None] - delta
    nearest = offsets[(offsets ** 2).sum(axis=1).argmin()]
    return point + QPointF(*nearest)


class OverlapBrush(QtWidgets.QWidget):
    def __init__(self, canvas, label_list):
        super().__init__(canvas)
        self.canvas = canvas
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.hide()
        self.action = utils.new_action(
            self, "Separate Overlaps", icon="phosphor/x-circle.svg", checkable=True, enabled=False,
            tip="Click or drag to move selected vertices out of other checked regions",
        )
        self.radius = QtWidgets.QSpinBox()
        self.radius.setRange(1, 5000)
        self.radius.setSuffix(" px")
        self.radius.setValue(30)
        self.radius.setToolTip("Overlap brush radius in image pixels")
        self.radius.valueChanged.connect(self.update)
        self._target = None
        # Labelme restores the backup objects themselves. Track only brush
        # edits, without keeping discarded backups alive.
        self.undo_targets = WeakSet()
        self.action.toggled.connect(self._toggle)
        canvas.selection_changed.connect(self._refresh)
        canvas.drawing_polygon.connect(self._refresh)
        label_list.item_changed.connect(self._refresh)
        # Labelme clears selection without emitting selection_changed on undo and delete.
        label_list.model().modelReset.connect(self._disable)
        label_list.model().rowsRemoved.connect(self._refresh)

    def _disable(self):
        self.action.setChecked(False)
        self.action.setEnabled(False)

    def _refresh(self):
        selected = self.canvas.selected_shapes
        if (
            len(selected) == 1 and selected[0].visible
            and selected[0].mask is None and not self.canvas.is_drawing
        ):
            self.action.setEnabled(True)
        else:
            self._disable()

    def _toggle(self, enabled):
        if enabled:
            self.resize(self.canvas.size())
            self.canvas.installEventFilter(self)
            self.canvas.setCursor(Qt.CrossCursor)
        else:
            # An interrupted drag has not been committed to Labelme's history.
            if self._target is not None:
                self._target.points = self._original_points
                self._target = None
                self.canvas.update()
            self.canvas.removeEventFilter(self)
            self.canvas.unsetCursor()
            self.hide()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        radius = self.radius.value() * self.canvas.scale
        for color, width in ((Qt.black, 3), (Qt.white, 1)):
            painter.setPen(QtGui.QPen(color, width))
            painter.drawEllipse(self._center, radius, radius)

    def eventFilter(self, canvas, event):
        kind = event.type()
        if kind == QEvent.Leave:
            self.hide()
        elif kind == QEvent.Resize:
            self.resize(canvas.size())
        elif kind == QEvent.KeyPress and event.key() == Qt.Key_Escape:
            self.action.setChecked(False)
            return True
        if kind == QEvent.MouseMove:
            if event.buttons() & (Qt.MiddleButton | Qt.RightButton):
                return False
        elif kind not in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick, QEvent.MouseButtonRelease):
            return False
        elif event.button() != Qt.LeftButton:
            return False

        self._center = event.localPos()
        self.show()
        self.update()
        point = canvas._transform_point_widget_to_image(self._center)
        canvas.mouse_moved.emit(point)
        if kind in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick):
            self._target = canvas.selected_shapes[0]
            self._original_points = list(self._target.points)
            self._areas = list(_visible_areas(canvas, self._target))
            self._edges = None
            self._previous = point
        if self._target is not None:
            self._apply(point)
            if kind == QEvent.MouseButtonRelease:
                self._finish()
        return True

    def _apply(self, center):
        for index, point in enumerate(self._target.points):
            # Sweep the circle between events, even during a fast drag.
            if utils.distance_to_line(point, (self._previous, center)) > self.radius.value():
                continue
            # Qt counts some boundary points as inside. Require a strict interior.
            probe = QtCore.QRectF(point.x() - 1e-6, point.y() - 1e-6, 2e-6, 2e-6)
            if not any(area.contains(probe) for area in self._areas):
                continue
            if self._edges is None:
                self._edges = _free_edges(self.canvas, self._areas)
            if not self._edges.size:
                break
            self.canvas._bounded_move_vertex(self._target, index, _nearest_exit(point, self._edges), False)
            self.canvas.update()
        self._previous = center

    def _finish(self):
        target = self._target
        self._target = None
        if target.points != self._original_points:
            self.undo_targets.add(self.canvas.shape_backups[-1][self.canvas.shapes.index(target)])
            self.canvas.backup_shapes()
            self.canvas.shape_moved.emit()
