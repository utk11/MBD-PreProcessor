"""Three-view modeless joint creation workspace.

While joint creation is active, the central 3D viewer area splits into:
- Left (~60%): the existing main assembly viewer (`MainWindow.viewer_3d`)
- Right (~40%): two stacked independent `SelectableViewer3d` views, one for
  Body 1 and one for Body 2, hosted alongside a non-modal right-docked
  `JointCreationDialog`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from OCC.Core.AIS import AIS_Shape
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeSphere
from OCC.Core.gp import gp_Pnt
from OCC.Core.Aspect import Aspect_TOTP_LEFT_LOWER
from OCC.Core.Quantity import Quantity_Color, Quantity_NOC_BLACK, Quantity_TOC_RGB
from OCC.Core.V3d import V3d_ZBUFFER
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QHBoxLayout,
    QFrame,
    QLabel,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.data_structures import Frame, RigidBody
from core.joint_factory import JointFrameOption
from core.transforms import attachment_reference_frame
from gui.joint_dialog import JointCreationDialog
from gui.viewer_3d import SelectableViewer3d
from visualization.body_renderer import BodyRenderer
from visualization.edge_renderer import EdgeRenderer
from visualization.face_renderer import FaceRenderer
from visualization.frame_renderer import FrameRenderer
from visualization.vertex_renderer import VertexRenderer


class _JointWorkspaceDock(QDockWidget):
    """Right-docked container for the modeless joint creation panel."""

    closed = Signal()

    def __init__(self, parent=None):
        super().__init__("Create Joint", parent)
        self.setObjectName("jointCreationDock")
        self.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.setFeatures(
            QDockWidget.DockWidgetClosable
            | QDockWidget.DockWidgetMovable
            | QDockWidget.DockWidgetFloatable
        )

        container = QWidget(self)
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(0)

        # The Properties panel is hidden while the workspace is open, so its
        # Selection Mode control is mirrored here.
        mode_row = QWidget(container)
        mode_layout = QHBoxLayout(mode_row)
        mode_layout.setContentsMargins(10, 8, 10, 4)
        mode_layout.addWidget(QLabel("Selection Mode:", mode_row))
        self.mode_combo = QComboBox(mode_row)
        self.mode_combo.addItems(["Body", "Face", "Edge", "Vertex"])
        mode_layout.addWidget(self.mode_combo, 1)
        container_layout.addWidget(mode_row, 0)

        self.scroll_area = QScrollArea(container)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        container_layout.addWidget(self.scroll_area, 1)

        # Action buttons live outside the scroll area so they are always visible.
        self.actions_area = QWidget(container)
        self.actions_layout = QVBoxLayout(self.actions_area)
        self.actions_layout.setContentsMargins(10, 4, 10, 8)
        self.actions_layout.setSpacing(4)
        container_layout.addWidget(self.actions_area, 0)
        self.setWidget(container)

    def adopt_actions(self, *widgets) -> None:
        for widget in widgets:
            self.actions_layout.addWidget(widget)

    def release_actions(self) -> None:
        while self.actions_layout.count():
            item = self.actions_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def closeEvent(self, event) -> None:
        super().closeEvent(event)
        self.closed.emit()


class _BodyViewer(SelectableViewer3d):
    """SelectableViewer3d that defers camera fitting until the GL view exists at its real size.

    pythonocc creates the OpenGL view lazily on the first paint, so a FitAll issued
    right after showing the widget runs against a view with no (or a stale) size and
    leaves the body as a speck. ``request_fit`` marks the camera dirty; the fit is
    applied on the next paint or resize once the driver is initialised.
    """

    TRIEDRON_SCALE = 0.12

    def __init__(self, parent=None):
        super().__init__(parent)
        self._fit_pending = False
        self._display.View.TriedronDisplay(
            Aspect_TOTP_LEFT_LOWER, Quantity_Color(Quantity_NOC_BLACK), self.TRIEDRON_SCALE, V3d_ZBUFFER
        )

    def request_fit(self) -> None:
        self._fit_pending = True
        if self._inited and self.isVisible() and self.width() > 1 and self.height() > 1:
            self._apply_pending_fit()
        else:
            self.update()

    def _apply_pending_fit(self) -> None:
        if not self._fit_pending:
            return
        self._fit_pending = False
        self._display.View.MustBeResized()
        self._display.FitAll()
        self._display.Context.UpdateCurrentViewer()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self._fit_pending and self._inited and self.width() > 1 and self.height() > 1:
            self._apply_pending_fit()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fit_pending and self._inited:
            QTimer.singleShot(0, self._apply_pending_fit)


class BodyInspectionView(QWidget):
    """Independent 3D viewport displaying one body, its frames, and highlights."""

    SELECTED_FRAME_MARKER_COLOR = Quantity_Color(1.0, 0.9, 0.0, Quantity_TOC_RGB)

    def __init__(self, side: int, parent=None):
        super().__init__(parent)
        self.side = int(side)
        self.current_body_id: Optional[int] = None
        self.current_body: Optional[RigidBody] = None
        self.body_ais: Optional[AIS_Shape] = None
        self._selected_marker_ais: Optional[AIS_Shape] = None
        self._selected_marker_attached_to_body: bool = False
        self._axis_scale: float = 0.05
        self._unit_scale: float = 1.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.title_label = QLabel(f"Body {self.side}", self)
        self.title_label.setStyleSheet(
            "QLabel {"
            " background-color: #e9eef5;"
            " color: #1f2937;"
            " border-bottom: 1px solid #cbd5e1;"
            " padding: 3px 8px;"
            " font-weight: bold;"
            " font-size: 9.5pt;"
            "}"
        )
        layout.addWidget(self.title_label, 0)

        self.viewer = _BodyViewer(self)
        self.viewer.dragging_enabled = False
        self.viewer.setMinimumSize(160, 120)
        layout.addWidget(self.viewer, 1)

        self.face_renderer = FaceRenderer(self.viewer._display)
        self.edge_renderer = EdgeRenderer(self.viewer._display)
        self.vertex_renderer = VertexRenderer(self.viewer._display)
        self.frame_renderer = FrameRenderer(self.viewer._display)

    @staticmethod
    def _compute_body_axis_scale(shape, fallback: float) -> float:
        try:
            bbox = Bnd_Box()
            brepbndlib.Add(shape, bbox)
            if not bbox.IsVoid():
                xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()
                max_dim = max(xmax - xmin, ymax - ymin, zmax - zmin)
                if max_dim > 1e-6:
                    return float(max_dim) * 0.14
        except Exception:
            pass
        return max(float(fallback), 1e-4)

    def _clear_scene(self) -> None:
        self.face_renderer.clear_highlight(update_viewer=False)
        self.edge_renderer.clear_highlight(update_viewer=False)
        self.vertex_renderer.clear_highlight(update_viewer=False)
        self.frame_renderer.frame_shapes.clear()
        self.frame_renderer.frame_visible.clear()
        self.frame_renderer.frame_highlighted.clear()
        self.frame_renderer.frame_original_colors.clear()
        self.frame_renderer.frame_local_trsf.clear()
        self.body_ais = None
        self._selected_marker_ais = None
        self._selected_marker_attached_to_body = False
        self.viewer.clear_mappings()
        self.viewer.bodies_dict = {}
        self.viewer._display.EraseAll()

    def _clear_selected_marker(self) -> None:
        if self._selected_marker_ais is not None:
            try:
                self.viewer._display.Context.Erase(self._selected_marker_ais, False)
            except Exception:
                pass
            self._selected_marker_ais = None
            self._selected_marker_attached_to_body = False

    def _render_frames(
        self,
        frames_spec: List[Tuple[Frame, object, bool]],
        *,
        update_viewer: bool = True,
    ) -> None:
        for fname in list(self.frame_renderer.frame_shapes.keys()):
            self.frame_renderer.remove_frame(fname, update_viewer=False)
        self._clear_selected_marker()

        base_scale = max(float(self._axis_scale), 1e-4)
        scale_div = self._unit_scale if self._unit_scale and abs(self._unit_scale) > 1e-30 else 1.0
        ctx = self.viewer._display.Context

        for ref_frame, local_trsf, is_selected in frames_spec:
            self.frame_renderer.set_axis_scale(base_scale * 1.35 if is_selected else base_scale)
            self.frame_renderer.render_frame(
                ref_frame,
                visible=True,
                local_trsf=local_trsf,
                update_viewer=False,
            )
            if is_selected:
                try:
                    origin_model = np.asarray(ref_frame.origin, dtype=float) / scale_div
                    radius = max(base_scale * 0.12, 1e-5)
                    sphere = BRepPrimAPI_MakeSphere(
                        gp_Pnt(float(origin_model[0]), float(origin_model[1]), float(origin_model[2])),
                        radius,
                    ).Shape()
                    marker = AIS_Shape(sphere)
                    ctx.Display(marker, False)
                    ctx.SetColor(marker, self.SELECTED_FRAME_MARKER_COLOR, False)
                    if local_trsf is not None:
                        marker.SetLocalTransformation(local_trsf)
                        ctx.Redisplay(marker, False)
                    self._selected_marker_ais = marker
                    self._selected_marker_attached_to_body = local_trsf is not None
                except Exception:
                    pass

        self.frame_renderer.set_axis_scale(base_scale)
        if update_viewer:
            ctx.UpdateCurrentViewer()

    def show_body(
        self,
        body: Optional[RigidBody],
        *,
        local_trsf,
        unit_scale: float,
        fallback_axis_scale: float,
        frames_spec: List[Tuple[Frame, object, bool]],
        selection_highlights: Tuple[list, list, list],
        fit_camera: bool = True,
    ) -> None:
        """Display ``body`` (or Ground) at its current assembly pose with frames and highlights."""
        self._clear_scene()
        self._unit_scale = float(unit_scale) if unit_scale else 1.0
        self.viewer.set_unit_scale(self._unit_scale)
        self.vertex_renderer.set_unit_scale(self._unit_scale)
        self.frame_renderer.set_unit_scale(self._unit_scale)

        if body is None:
            self.current_body_id = None
            self.current_body = None
            self.title_label.setText(f"Body {self.side}: click a body in the assembly view")
            self.viewer._display.Context.UpdateCurrentViewer()
            return

        self.current_body_id = int(body.id)
        self.current_body = body

        if int(body.id) == -1:
            self.title_label.setText(f"Body {self.side}: Ground — uses the world frame")
            self._axis_scale = max(float(fallback_axis_scale), 1e-4)
            self.frame_renderer.set_axis_scale(self._axis_scale)
            self._render_frames(frames_spec, update_viewer=False)
            self.viewer._display.Context.UpdateCurrentViewer()
            if fit_camera:
                self.viewer.request_fit()
            return

        self.title_label.setText(f"Body {self.side}: {body.name}")
        if body.shape is not None:
            self._axis_scale = self._compute_body_axis_scale(body.shape, fallback_axis_scale)
            self.frame_renderer.set_axis_scale(self._axis_scale)

            ctx = self.viewer._display.Context
            ais_shape = AIS_Shape(body.shape)
            ctx.Display(ais_shape, False)
            ctx.SetColor(ais_shape, BodyRenderer.NORMAL_COLOR, False)
            if local_trsf is not None:
                ais_shape.SetLocalTransformation(local_trsf)
                ctx.Redisplay(ais_shape, False)
            self.body_ais = ais_shape
            # Share the exact RigidBody object so sub-shape indices match the main viewer.
            self.viewer.set_body_mapping({int(body.id): ais_shape}, {int(body.id): body})
        else:
            self._axis_scale = max(float(fallback_axis_scale), 1e-4)
            self.frame_renderer.set_axis_scale(self._axis_scale)

        self._render_frames(frames_spec, update_viewer=False)
        self.sync_selection_highlights(*selection_highlights)
        self.viewer._display.Context.UpdateCurrentViewer()
        if fit_camera:
            self.viewer.request_fit()

    def update_frames(self, frames_spec: List[Tuple[Frame, object, bool]]) -> None:
        """Re-render frames on the currently shown body without disturbing the camera."""
        self._render_frames(frames_spec, update_viewer=True)

    def update_body_transform(self, local_trsf, frame_transforms: Dict[str, object]) -> None:
        """Apply updated assembly pose transform to body, attached frames, and highlights."""
        if self.current_body_id is None or self.current_body_id == -1:
            return
        ctx = self.viewer._display.Context
        if self.body_ais is not None and local_trsf is not None:
            try:
                self.body_ais.SetLocalTransformation(local_trsf)
                ctx.Redisplay(self.body_ais, False)
            except Exception:
                pass
        for fname, f_trsf in frame_transforms.items():
            if fname in self.frame_renderer.frame_shapes:
                self.frame_renderer.update_frame_local_trsf(fname, f_trsf, update_viewer=False)
        if self._selected_marker_ais is not None and self._selected_marker_attached_to_body and local_trsf is not None:
            try:
                self._selected_marker_ais.SetLocalTransformation(local_trsf)
                ctx.Redisplay(self._selected_marker_ais, False)
            except Exception:
                pass
        if local_trsf is not None:
            self.face_renderer.update_body_transform(self.current_body_id, local_trsf)
            self.edge_renderer.update_body_transform(self.current_body_id, local_trsf)
            self.vertex_renderer.update_body_transform(self.current_body_id, local_trsf)
        ctx.UpdateCurrentViewer()

    def sync_selection_highlights(self, face_items: list, edge_items: list, vertex_items: list) -> None:
        """Highlight any selected faces/edges/vertices belonging to this view's body."""
        bid = self.current_body_id
        if bid is None or bid == -1:
            self.clear_highlights()
            return
        f_items = [item for item in face_items if len(item) >= 3 and item[2] == bid]
        e_items = [item for item in edge_items if len(item) >= 3 and item[2] == bid]
        v_items = [item for item in vertex_items if len(item) >= 3 and item[2] == bid]
        self.face_renderer.highlight_faces(f_items)
        self.edge_renderer.highlight_edges(e_items)
        self.vertex_renderer.highlight_vertices(v_items)

    def clear_highlights(self, kind: Optional[str] = None) -> None:
        if kind in (None, "face"):
            self.face_renderer.clear_highlight(update_viewer=(kind == "face"))
        if kind in (None, "edge"):
            self.edge_renderer.clear_highlight(update_viewer=(kind == "edge"))
        if kind in (None, "vertex"):
            self.vertex_renderer.clear_highlight(update_viewer=True)

    def set_selection_mode(self, mode: str) -> None:
        self.viewer.set_selection_mode(mode)


class JointWorkspace(QObject):
    """Coordinates the three-view layout and modeless joint creation dock."""

    def __init__(self, main_window, viewer_splitter: QSplitter):
        super().__init__(main_window)
        self.main_window = main_window
        self.viewer_splitter = viewer_splitter

        self.right_splitter: Optional[QSplitter] = None
        self.body1_view: Optional[BodyInspectionView] = None
        self.body2_view: Optional[BodyInspectionView] = None
        self.dock: Optional[_JointWorkspaceDock] = None
        self.dialog: Optional[JointCreationDialog] = None

        self._active: bool = False
        self._closing: bool = False
        self._cached_selection_highlights: Tuple[list, list, list] = ([], [], [])
        self._saved_assembly_callbacks: Optional[Dict[str, object]] = None

    @property
    def is_active(self) -> bool:
        return self._active

    def _ensure_widgets(self) -> None:
        """Lazily create the two body viewers and dock once, then reuse them."""
        if self.right_splitter is None:
            self.right_splitter = QSplitter(Qt.Vertical, self.viewer_splitter)
            self.right_splitter.setChildrenCollapsible(False)

            self.body1_view = BodyInspectionView(side=1, parent=self.right_splitter)
            self.body2_view = BodyInspectionView(side=2, parent=self.right_splitter)
            self.right_splitter.addWidget(self.body1_view)
            self.right_splitter.addWidget(self.body2_view)
            self.right_splitter.setStretchFactor(0, 1)
            self.right_splitter.setStretchFactor(1, 1)

            for pane in (self.body1_view, self.body2_view):
                viewer = pane.viewer
                viewer.dragging_enabled = False
                viewer.on_face_clicked = self.main_window.on_face_clicked_in_viewer
                viewer.on_edge_clicked = self.main_window.on_edge_clicked_in_viewer
                viewer.on_vertex_clicked = self.main_window.on_vertex_clicked_in_viewer
                viewer.on_body_clicked = self.main_window.on_body_clicked_in_viewer

            self.viewer_splitter.addWidget(self.right_splitter)
            self.viewer_splitter.setStretchFactor(0, 3)
            self.viewer_splitter.setStretchFactor(1, 2)
            self.right_splitter.setVisible(False)

        if self.dock is None:
            self.dock = _JointWorkspaceDock(self.main_window)
            self.dock.closed.connect(self._on_dock_closed)
            self.dock.mode_combo.currentTextChanged.connect(self._on_dock_mode_changed)
            self.main_window.addDockWidget(Qt.RightDockWidgetArea, self.dock)
            self.dock.setMinimumWidth(340)
            self.dock.hide()

    def _body_views(self) -> Tuple[BodyInspectionView, ...]:
        if self.body1_view is None or self.body2_view is None:
            return ()
        return (self.body1_view, self.body2_view)

    def open(
        self,
        all_bodies: List[RigidBody],
        frame_options: Dict[int, List[JointFrameOption]],
        *,
        model_size: float = 1.0,
    ) -> None:
        """Open the three-view joint creation workspace, or focus it if already open."""
        if self._active:
            self.focus()
            return

        self._ensure_widgets()
        assert self.right_splitter is not None
        assert self.body1_view is not None
        assert self.body2_view is not None
        assert self.dock is not None

        self.dialog = JointCreationDialog(
            all_bodies,
            frame_options,
            parent=self.dock,
            model_size=model_size,
            embedded=True,
        )
        self.dialog.preview_changed.connect(self.main_window._preview_joint_frames)
        self.dialog.body_selection_changed.connect(self._on_body_selection_changed)
        self.dialog.frame_selection_changed.connect(self._on_frame_selection_changed)
        self.dialog.create_frame_requested.connect(self._on_create_frame_requested)
        self.dialog.submitted.connect(self._on_dialog_submitted)
        self.dialog.cancelled.connect(self.close)

        self.dock.scroll_area.setWidget(self.dialog)
        self.dock.adopt_actions(self.dialog.assemble_button, self.dialog.button_box)

        self._active = True
        self._hook_assembly_view()
        panel = getattr(self.main_window, "property_panel", None)
        self._property_panel_was_visible = bool(panel is not None and panel.isVisible())
        if panel is not None:
            panel.setVisible(False)
        self.main_window.viewer_3d.setMinimumWidth(220)
        self.right_splitter.setVisible(True)
        self.body1_view.setVisible(True)
        self.body2_view.setVisible(True)
        self.dock.show()
        self.dock.raise_()
        # Size the dock to the panel's content so nothing is clipped, without
        # taking more room from the views than it needs.
        # Keep the panel as narrow as its controls allow; the views need the room.
        dock_w = self.dialog.minimumSizeHint().width() + 24
        self.dock.setMinimumWidth(dock_w)
        self.main_window.resizeDocks([self.dock], [dock_w], Qt.Horizontal)

        # Sync current selection mode and cached selection highlights.
        current_mode = getattr(self.main_window.viewer_3d, "selection_mode", "Body")
        if current_mode == "Body" and panel is not None:
            # Joints attach to faces/edges/vertices; start in Face mode. Going through the
            # Properties dropdown runs MainWindow.on_selection_mode_changed for every viewer.
            panel.mode_dropdown.setCurrentText("Face")
            current_mode = "Face"
        self.set_selection_mode(current_mode)
        self._cached_selection_highlights = self._collect_selection_highlights()

        self._apply_splitter_proportions()
        QTimer.singleShot(0, self._finish_open_layout)

        b1_id = self.dialog.body1_combo.currentData()
        b2_id = self.dialog.body2_combo.currentData()
        self._show_body_on_side(1, b1_id, fit_camera=True)
        self._show_body_on_side(2, b2_id, fit_camera=True)

        self.main_window._preview_joint_frames(
            self.dialog.frame1_combo.currentData(),
            self.dialog.frame2_combo.currentData(),
        )
        self.focus()

    def _finish_open_layout(self) -> None:
        """Apply splitter ratios and fit body cameras once widgets have real sizes."""
        if not self._active:
            return
        self._apply_splitter_proportions()
        for pane in self._body_views():
            pane.viewer.request_fit()
        self._refit_main_view()

    def _refit_main_view(self) -> None:
        """The assembly view changes width when the workspace opens or closes; refit it."""
        display = self.main_window.display
        display.View.MustBeResized()
        display.FitAll()
        display.Context.UpdateCurrentViewer()

    def focus(self) -> None:
        """Focus the active joint creation dock and dialog."""
        if not self._active or self.dock is None:
            return
        self.dock.show()
        self.dock.raise_()
        if self.dialog is not None:
            self.dialog.name_input.setFocus()

    def close(self) -> None:
        """Tear down the three-view layout, clear previews, and restore the single view."""
        if not self._active or self._closing:
            return
        self._closing = True
        try:
            self._active = False
            self._unhook_assembly_view()
            self.main_window.joint_renderer.clear_preview()
            for pane in self._body_views():
                pane.clear_highlights()
            if self.right_splitter is not None:
                self.right_splitter.setVisible(False)
            self.main_window.viewer_3d.setMinimumWidth(320)
            panel = getattr(self.main_window, "property_panel", None)
            if panel is not None and getattr(self, "_property_panel_was_visible", True):
                panel.setVisible(True)
            if self.dock is not None:
                self.dock.hide()
                self.dock.release_actions()
                old_widget = self.dock.scroll_area.takeWidget()
                if old_widget is not None:
                    old_widget.deleteLater()
            self.dialog = None
            QTimer.singleShot(0, self._refit_main_view)
        finally:
            self._closing = False

    _ASSEMBLY_CALLBACKS = ("on_body_clicked", "on_face_clicked", "on_edge_clicked", "on_vertex_clicked")

    def _hook_assembly_view(self) -> None:
        """While open, a click on a body in the assembly view fills the next empty slot.

        Only the assembly (main) viewer is wrapped: clicks inside the two body views
        select geometry but never reassign which body a slot shows.
        """
        if self._saved_assembly_callbacks is not None:
            return
        viewer = self.main_window.viewer_3d
        saved = {name: getattr(viewer, name, None) for name in self._ASSEMBLY_CALLBACKS}
        self._saved_assembly_callbacks = saved

        def wrap(original):
            def wrapped(body_id, *args):
                self.assign_from_assembly(body_id)
                if original is not None:
                    return original(body_id, *args)
                return None
            return wrapped

        for name, original in saved.items():
            setattr(viewer, name, wrap(original))

    def _unhook_assembly_view(self) -> None:
        saved = self._saved_assembly_callbacks
        if saved is None:
            return
        viewer = self.main_window.viewer_3d
        for name, original in saved.items():
            setattr(viewer, name, original)
        self._saved_assembly_callbacks = None

    def assign_from_assembly(self, body_id) -> int:
        """Fill the first empty Body slot with a body clicked in the assembly view."""
        if not self._active or self.dialog is None or body_id is None:
            return 0
        try:
            bid = int(body_id)
        except (TypeError, ValueError):
            return 0
        if bid < 0 or self.main_window.document.body_by_id(bid) is None:
            return 0
        return self.dialog.assign_body(bid)

    def _on_dock_closed(self) -> None:
        if self._active and not self._closing:
            self.close()

    def _apply_splitter_proportions(self) -> None:
        if not self._active or self.right_splitter is None:
            return
        total_w = max(self.viewer_splitter.width(), 500)
        left_w = int(round(total_w * 0.6))
        right_w = max(160, total_w - left_w)
        self.viewer_splitter.setSizes([left_w, right_w])

        total_h = max(self.right_splitter.height(), 300)
        top_h = total_h // 2
        self.right_splitter.setSizes([top_h, max(120, total_h - top_h)])

    def _body_by_id(self, body_id: Optional[int]) -> Optional[RigidBody]:
        if body_id is None:
            return None
        bid = int(body_id)
        if bid == -1:
            return self.main_window.ground_body
        return self.main_window.document.body_by_id(bid)

    def _selected_frame_option(self, side: int) -> Optional[JointFrameOption]:
        if self.dialog is None:
            return None
        combo = self.dialog.frame1_combo if side == 1 else self.dialog.frame2_combo
        return combo.currentData()

    def _build_frames_spec(
        self,
        body_id: Optional[int],
        selected_option: Optional[JointFrameOption],
    ) -> List[Tuple[Frame, object, bool]]:
        if body_id is None:
            return []
        bid = int(body_id)
        mw = self.main_window
        selected_name = getattr(selected_option, "name", None)
        selected_key = getattr(selected_option, "key", None)

        entries: List[Tuple[Frame, object, bool]] = []
        seen_names = set()

        def _is_selected(name: str) -> bool:
            return selected_name is not None and (name == selected_name or name == selected_key)

        if bid == -1:
            wf = mw.world_frame
            entries.append((wf, None, _is_selected(wf.name)))
            seen_names.add(wf.name)
        else:
            body = mw.document.body_by_id(bid)
            body_trsf = mw._body_ais_local_trsf(bid)
            if body is not None and body.local_frame is not None:
                lf = body.local_frame
                entries.append((lf, body_trsf, _is_selected(lf.name)))
                seen_names.add(lf.name)

        owner_body = mw.ground_body if bid == -1 else mw.document.body_by_id(bid)
        for fname, parent_id in list(mw.frame_to_body_map.items()):
            if int(parent_id) != bid or fname not in mw.created_frames:
                continue
            if fname in seen_names:
                continue
            frame = mw.created_frames[fname]
            coords = mw.document.frame_coordinates.get(fname, "world")
            ref_frame = attachment_reference_frame(frame, owner_body, coords)
            f_trsf = None if coords == "world" else mw._body_ais_local_trsf(bid)
            entries.append((ref_frame, f_trsf, _is_selected(fname)))
            seen_names.add(fname)

        if selected_option is not None and selected_option.name not in seen_names:
            coords = selected_option.coordinates
            ref_frame = attachment_reference_frame(selected_option.frame, owner_body, coords)
            f_trsf = None if (bid == -1 or coords == "world") else mw._body_ais_local_trsf(bid)
            entries.append((ref_frame, f_trsf, True))

        return entries

    def _collect_selection_highlights(self) -> Tuple[list, list, list]:
        mw = self.main_window
        face_items = []
        edge_items = []
        vertex_items = []
        for entry in mw.user_selection:
            kind = entry["kind"]
            bid = int(entry["body_id"])
            idx = int(entry["index"])
            trsf = mw._body_trsf(bid)
            if kind == "face":
                flist = mw.face_properties_map.get(bid, [])
                if 0 <= idx < len(flist):
                    face_items.append((flist[idx].face, trsf, bid))
            elif kind == "edge":
                elist = mw.edge_properties_map.get(bid, [])
                if 0 <= idx < len(elist):
                    edge_items.append((elist[idx].edge, trsf, bid))
            elif kind == "vertex":
                vlist = mw.vertex_properties_map.get(bid, [])
                if 0 <= idx < len(vlist):
                    vertex_items.append((vlist[idx].vertex, trsf, bid))
        return face_items, edge_items, vertex_items

    def _pane_for_side(self, side: int) -> Optional[BodyInspectionView]:
        return self.body1_view if int(side) == 1 else self.body2_view

    def _show_body_on_side(self, side: int, body_id: Optional[int], *, fit_camera: bool = True) -> None:
        pane = self._pane_for_side(side)
        if pane is None:
            return
        body = self._body_by_id(body_id)
        local_trsf = None if (body is None or int(body.id) == -1) else self.main_window._body_ais_local_trsf(int(body.id))
        selected_opt = self._selected_frame_option(side)
        frames_spec = self._build_frames_spec(body_id, selected_opt)
        pane.show_body(
            body,
            local_trsf=local_trsf,
            unit_scale=self.main_window.unit_scale,
            fallback_axis_scale=self.main_window.frame_renderer.axis_length,
            frames_spec=frames_spec,
            selection_highlights=self._cached_selection_highlights,
            fit_camera=fit_camera,
        )

    def _on_body_selection_changed(self, side: int, body_id: int) -> None:
        if not self._active:
            return
        self._show_body_on_side(side, body_id, fit_camera=True)

    def _on_frame_selection_changed(self, side: int, option) -> None:
        if not self._active:
            return
        pane = self._pane_for_side(side)
        if pane is None or pane.current_body_id is None:
            return
        frames_spec = self._build_frames_spec(pane.current_body_id, option)
        pane.update_frames(frames_spec)

    def _on_create_frame_requested(self, side: int) -> None:
        if not self._active or self.dialog is None:
            return
        body_combo = self.dialog.body1_combo if side == 1 else self.dialog.body2_combo
        body_id = body_combo.currentData()
        if body_id is None:
            self.dialog.set_side_feedback(side, f"Choose Body {side} first: click a body in the assembly view")
            return
        body_id = int(body_id)
        if body_id == -1:
            self.dialog.set_side_feedback(side, "Ground — uses the world frame")
            return

        body = self.main_window.document.body_by_id(body_id)
        body_name = body.name if body is not None else f"Body_{body_id}"

        sel = self.main_window.user_selection
        latest = sel[-1] if sel else None
        if latest is None or int(latest["body_id"]) != body_id:
            mode = str(getattr(self.main_window.viewer_3d, "selection_mode", "Face") or "Face").lower()
            noun = mode if mode in ("face", "edge", "vertex") else "face"
            article = "an" if noun == "edge" else "a"
            self.dialog.set_side_feedback(side, f"Select {article} {noun} on {body_name} first")
            return

        try:
            frame = self.main_window.create_frame_from_feature(
                latest["kind"],
                body_id,
                int(latest["index"]),
                created_by="user",
            )
        except Exception as exc:
            self.dialog.set_side_feedback(side, str(exc))
            return

        self.dialog.clear_feedback(side)
        self.refresh_frames(select_frame_on_side=(side, frame.name))

    def _on_dialog_submitted(self, request: dict) -> None:
        if not self._active:
            return
        if self.main_window._finalize_joint_creation(request):
            self.close()

    def refresh_frames(self, *, select_frame_on_side: Optional[Tuple[int, str]] = None) -> None:
        """Refresh dialog frame combos and rendered frames in both body views."""
        if not self._active or self.dialog is None:
            return
        all_bodies = [self.main_window.ground_body] + self.main_window.bodies
        frame_options = {
            int(body.id): self.main_window._joint_frames_for_body(int(body.id))
            for body in all_bodies
        }
        # set_frames_by_body emits frame_selection_changed for both sides,
        # which updates the rendered frames in each body view.
        self.dialog.set_frames_by_body(frame_options, select_frame_on_side=select_frame_on_side)

    def refresh_bodies(self) -> None:
        """Handle body additions/deletions while the workspace is open."""
        if not self._active or self.dialog is None:
            return
        all_bodies = [self.main_window.ground_body] + self.main_window.bodies
        if len(all_bodies) < 2:
            self.close()
            return
        frame_options = {
            int(body.id): self.main_window._joint_frames_for_body(int(body.id))
            for body in all_bodies
        }
        self.dialog.set_bodies_and_frames(all_bodies, frame_options)

    def sync_selection_highlights(self, face_items: list, edge_items: list, vertex_items: list) -> None:
        """Mirror main-viewer selection highlights onto whichever body view(s) show those bodies."""
        self._cached_selection_highlights = (list(face_items), list(edge_items), list(vertex_items))
        if not self._active:
            return
        for pane in self._body_views():
            pane.sync_selection_highlights(face_items, edge_items, vertex_items)
        # Clear any stale "Select a face on ... first" feedback if the latest pick matches that side's body.
        if self.dialog is not None and self.main_window.user_selection:
            latest_bid = int(self.main_window.user_selection[-1]["body_id"])
            if self.dialog.body1_combo.currentData() == latest_bid:
                self.dialog.clear_feedback(1)
            if self.dialog.body2_combo.currentData() == latest_bid:
                self.dialog.clear_feedback(2)

    def clear_selection_highlights(self, kind: Optional[str] = None) -> None:
        if kind is None:
            self._cached_selection_highlights = ([], [], [])
        elif kind == "face":
            self._cached_selection_highlights = ([], self._cached_selection_highlights[1], self._cached_selection_highlights[2])
        elif kind == "edge":
            self._cached_selection_highlights = (self._cached_selection_highlights[0], [], self._cached_selection_highlights[2])
        elif kind == "vertex":
            self._cached_selection_highlights = (self._cached_selection_highlights[0], self._cached_selection_highlights[1], [])
        if not self._active:
            return
        for pane in self._body_views():
            pane.clear_highlights(kind)

    def _on_dock_mode_changed(self, mode: str) -> None:
        panel = getattr(self.main_window, "property_panel", None)
        if panel is not None and panel.mode_dropdown.currentText() != mode:
            panel.mode_dropdown.setCurrentText(mode)

    def set_selection_mode(self, mode: str) -> None:
        if self.dock is not None and self.dock.mode_combo.currentText() != mode:
            self.dock.mode_combo.blockSignals(True)
            self.dock.mode_combo.setCurrentText(mode)
            self.dock.mode_combo.blockSignals(False)
        if not self._active:
            return
        for pane in self._body_views():
            pane.set_selection_mode(mode)

    def on_body_pose_changed(self, body_id: int) -> None:
        """Keep body views aligned when a body moves in the assembly view."""
        if not self._active:
            return
        bid = int(body_id)
        local_trsf = self.main_window._body_ais_local_trsf(bid)
        mw = self.main_window
        frame_transforms: Dict[str, object] = {}
        body = mw.document.body_by_id(bid)
        if body is not None and body.local_frame is not None:
            frame_transforms[body.local_frame.name] = local_trsf
        for fname, parent_id in list(mw.frame_to_body_map.items()):
            if int(parent_id) == bid and fname in mw.created_frames:
                if mw.document.frame_coordinates.get(fname, "world") != "world":
                    frame_transforms[fname] = local_trsf
        for pane in self._body_views():
            if pane.current_body_id == bid:
                pane.update_body_transform(local_trsf, frame_transforms)
