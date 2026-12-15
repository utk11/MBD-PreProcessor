"""Dialogs for creating and editing Springs, Dampers, and Bushings.

Modelled on ``JointCreationDialog``: body dropdowns (including Ground), frame
options from ``_joint_frames_for_body``, live frame preview signals, and clear
inline validation.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from core.data_structures import RigidBody
from core.force_elements import (
    VALID_AXES,
    Bushing,
    SpringDamper,
    TorsionalSpringDamper,
)
from core.joint_factory import JointFrameOption


def _make_nonneg_spin(default: float, suffix: str = "", decimals: int = 4, maximum: float = 1e12) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(0.0, maximum)
    spin.setDecimals(decimals)
    spin.setValue(float(default))
    if suffix:
        spin.setSuffix(suffix)
    return spin


def _make_signed_spin(default: float, suffix: str = "", decimals: int = 4, limit: float = 1e12) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(-limit, limit)
    spin.setDecimals(decimals)
    spin.setValue(float(default))
    if suffix:
        spin.setSuffix(suffix)
    return spin


def _unique_default_name(prefix: str, existing_names: Iterable[str]) -> str:
    existing = set(existing_names)
    idx = 1
    while f"{prefix}_{idx}" in existing:
        idx += 1
    return f"{prefix}_{idx}"


class _BaseForceElementDialog(QDialog):
    """Common body selection, validation banner, and button box."""

    preview_changed = Signal(object, object)

    def __init__(
        self,
        title: str,
        bodies: List[RigidBody],
        frames_by_body: Dict[int, List[JointFrameOption]],
        existing_names: Iterable[str] = (),
        editing_name: Optional[str] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.bodies = list(bodies)
        self.frames_by_body = frames_by_body
        self.existing_names = set(existing_names)
        self.editing_name = editing_name
        self.validation_error: str = ""

        self._root_layout = QVBoxLayout(self)
        self.form = QFormLayout()
        self._root_layout.addLayout(self.form)

        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Enter element name")
        self.form.addRow("Name:", self.name_input)

        self.body1_combo = self._body_combo(0)
        self.body2_combo = self._body_combo(1 if len(self.bodies) > 1 else 0)

        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #c62828;")
        self.error_label.setVisible(False)

        self.button_box = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.ok_button = QPushButton("Save" if editing_name else "Create")
        self.button_box.addButton(self.ok_button, QDialogButtonBox.AcceptRole)
        self.button_box.rejected.connect(self.reject)
        self.ok_button.clicked.connect(self.accept)

    def _finish_layout(self) -> None:
        self._root_layout.addWidget(self.error_label)
        self._root_layout.addWidget(self.button_box)

    def _body_combo(self, initial_index: int) -> QComboBox:
        combo = QComboBox()
        for body in self.bodies:
            combo.addItem(f"{body.name} (ID: {body.id})", int(body.id))
        if combo.count():
            combo.setCurrentIndex(min(initial_index, combo.count() - 1))
        return combo

    @staticmethod
    def _select_combo_by_data(combo: QComboBox, value) -> bool:
        for i in range(combo.count()):
            if combo.itemData(i) == value:
                combo.setCurrentIndex(i)
                return True
        return False

    @staticmethod
    def _select_frame_combo_by_name(combo: QComboBox, frame_name: Optional[str]) -> bool:
        if not frame_name:
            return False
        for i in range(combo.count()):
            opt = combo.itemData(i)
            if opt is not None and getattr(opt, "name", None) == frame_name:
                combo.setCurrentIndex(i)
                return True
        return False

    def _validate_common(self) -> Optional[str]:
        name = self.name_input.text().strip()
        if not name:
            return "Element name cannot be empty."
        if name in self.existing_names and name != self.editing_name:
            return f"Force element '{name}' already exists."
        b1 = self.body1_combo.currentData()
        b2 = self.body2_combo.currentData()
        if b1 is None or b2 is None:
            return "Both Body 1 and Body 2 must be selected."
        if int(b1) == int(b2):
            return "Body 1 and Body 2 must be distinct bodies."
        if int(b1) == -1 and int(b2) == -1:
            return "At least one endpoint must be a movable body (not Ground)."
        return None

    def _validate(self) -> Optional[str]:
        return self._validate_common()

    def _update_validation_ui(self) -> bool:
        err = self._validate()
        self.validation_error = err or ""
        self.error_label.setText(self.validation_error)
        self.error_label.setVisible(bool(err))
        self.ok_button.setEnabled(err is None)
        return err is None

    def accept(self) -> None:
        if not self._update_validation_ui():
            return
        super().accept()


class SpringDamperDialog(_BaseForceElementDialog):
    """Create or edit a point-to-point translational spring-damper (TSDA)."""

    def __init__(
        self,
        bodies: List[RigidBody],
        frames_by_body: Dict[int, List[JointFrameOption]],
        *,
        existing_names: Iterable[str] = (),
        existing: Optional[SpringDamper] = None,
        length_provider: Optional[Callable[[JointFrameOption, JointFrameOption], Optional[float]]] = None,
        parent=None,
    ):
        title = f"Edit Spring-Damper — {existing.name}" if existing else "Add Spring-Damper"
        super().__init__(
            title,
            bodies,
            frames_by_body,
            existing_names=existing_names,
            editing_name=existing.name if existing else None,
            parent=parent,
        )
        self.resize(500, 440)
        self._length_provider = length_provider
        self._current_length: Optional[float] = None

        self.name_input.setText(
            existing.name if existing else _unique_default_name("Spring", existing_names)
        )

        self.form.addRow("Body 1:", self.body1_combo)
        self.frame1_combo = QComboBox()
        self.form.addRow("Frame 1:", self.frame1_combo)

        self.form.addRow("Body 2:", self.body2_combo)
        self.frame2_combo = QComboBox()
        self.form.addRow("Frame 2:", self.frame2_combo)

        self.stiffness_spin = _make_nonneg_spin(existing.stiffness if existing else 100.0, " N/m")
        self.damping_spin = _make_nonneg_spin(existing.damping if existing else 1.0, " N·s/m")
        self.form.addRow("Stiffness (k):", self.stiffness_spin)
        self.form.addRow("Damping (c):", self.damping_spin)

        fl_row = QHBoxLayout()
        self.use_current_length_check = QCheckBox("Use current length")
        self.use_current_length_check.setChecked(existing is None)
        self.free_length_spin = _make_nonneg_spin(
            existing.free_length if existing else 0.0, " m", decimals=6
        )
        self.free_length_spin.setEnabled(existing is not None)
        fl_row.addWidget(self.free_length_spin, 1)
        fl_row.addWidget(self.use_current_length_check)
        self.form.addRow("Free length (L₀):", fl_row)

        self.current_length_label = QLabel("Current length: —")
        self.current_length_label.setStyleSheet("color: gray;")
        self.form.addRow("", self.current_length_label)

        self.preload_spin = _make_signed_spin(existing.preload if existing else 0.0, " N")
        self.form.addRow("Preload (f₀):", self.preload_spin)

        self._finish_layout()

        # Signals
        self.body1_combo.currentIndexChanged.connect(lambda _i: self._refresh_frames(1))
        self.body2_combo.currentIndexChanged.connect(lambda _i: self._refresh_frames(2))
        self.frame1_combo.currentIndexChanged.connect(self._on_selection_changed)
        self.frame2_combo.currentIndexChanged.connect(self._on_selection_changed)
        self.use_current_length_check.toggled.connect(self._on_use_current_toggled)
        self.name_input.textChanged.connect(self._update_validation_ui)
        for spin in (self.stiffness_spin, self.damping_spin, self.free_length_spin, self.preload_spin):
            spin.valueChanged.connect(self._update_validation_ui)

        if existing is not None:
            self._select_combo_by_data(self.body1_combo, int(existing.body1_id))
            self._select_combo_by_data(self.body2_combo, int(existing.body2_id))
        self._refresh_frames(1)
        self._refresh_frames(2)
        if existing is not None:
            self._select_frame_combo_by_name(self.frame1_combo, existing.marker1_source or existing.frame1.name)
            self._select_frame_combo_by_name(self.frame2_combo, existing.marker2_source or existing.frame2.name)
        self._on_selection_changed()

    def _refresh_frames(self, side: int) -> None:
        body_combo = self.body1_combo if side == 1 else self.body2_combo
        frame_combo = self.frame1_combo if side == 1 else self.frame2_combo
        bid = body_combo.currentData()
        prev = frame_combo.currentData()
        frame_combo.blockSignals(True)
        frame_combo.clear()
        if bid is not None:
            for opt in self.frames_by_body.get(int(bid), []):
                frame_combo.addItem(opt.label, opt)
                if opt.key == getattr(prev, "key", None):
                    frame_combo.setCurrentIndex(frame_combo.count() - 1)
        frame_combo.blockSignals(False)
        self._on_selection_changed()

    def _on_use_current_toggled(self, checked: bool) -> None:
        self.free_length_spin.setEnabled(not checked)
        if checked and self._current_length is not None and np.isfinite(self._current_length):
            self.free_length_spin.blockSignals(True)
            self.free_length_spin.setValue(float(self._current_length))
            self.free_length_spin.blockSignals(False)
        self._update_validation_ui()

    def _on_selection_changed(self, *_args) -> None:
        f1 = self.frame1_combo.currentData()
        f2 = self.frame2_combo.currentData()
        length = None
        if f1 is not None and f2 is not None and self._length_provider is not None:
            try:
                length = self._length_provider(f1, f2)
            except Exception:
                length = None
        self._current_length = length
        if length is not None and np.isfinite(length):
            self.current_length_label.setText(f"Current length: {length:.6f} m")
            if self.use_current_length_check.isChecked():
                self.free_length_spin.blockSignals(True)
                self.free_length_spin.setValue(float(length))
                self.free_length_spin.blockSignals(False)
        else:
            self.current_length_label.setText("Current length: —")
        self.preview_changed.emit(f1, f2)
        self._update_validation_ui()

    def _validate(self) -> Optional[str]:
        err = self._validate_common()
        if err:
            return err
        if self.frame1_combo.currentData() is None:
            return "Select Frame 1 on Body 1."
        if self.frame2_combo.currentData() is None:
            return "Select Frame 2 on Body 2."
        for label, val in (
            ("Stiffness", self.stiffness_spin.value()),
            ("Damping", self.damping_spin.value()),
            ("Free length", self.free_length_spin.value()),
        ):
            if not (np.isfinite(val) and val >= 0.0):
                return f"{label} must be finite and non-negative."
        if not np.isfinite(self.preload_spin.value()):
            return "Preload must be finite."
        return None

    def get_data(self) -> dict:
        f1 = self.frame1_combo.currentData()
        f2 = self.frame2_combo.currentData()
        return {
            "name": self.name_input.text().strip(),
            "body1_id": int(self.body1_combo.currentData()),
            "body2_id": int(self.body2_combo.currentData()),
            "frame1_name": f1.name if f1 is not None else "",
            "frame2_name": f2.name if f2 is not None else "",
            "stiffness": float(self.stiffness_spin.value()),
            "damping": float(self.damping_spin.value()),
            "free_length": None if self.use_current_length_check.isChecked() else float(self.free_length_spin.value()),
            "preload": float(self.preload_spin.value()),
        }


class _SingleFrameElementDialog(_BaseForceElementDialog):
    """Shared frame dropdown for single-frame elements (Torsional Spring, Bushing)."""

    def _init_single_frame_controls(self) -> None:
        self.form.addRow("Body 1:", self.body1_combo)
        self.form.addRow("Body 2:", self.body2_combo)
        self.frame_combo = QComboBox()
        self.form.addRow("Frame:", self.frame_combo)

        self.body1_combo.currentIndexChanged.connect(self._refresh_single_frame_options)
        self.body2_combo.currentIndexChanged.connect(self._refresh_single_frame_options)
        self.frame_combo.currentIndexChanged.connect(self._emit_single_preview)

    def _refresh_single_frame_options(self, *_args) -> None:
        b1 = self.body1_combo.currentData()
        b2 = self.body2_combo.currentData()
        prev = self.frame_combo.currentData()
        prev_name = getattr(prev, "name", None)
        self.frame_combo.blockSignals(True)
        self.frame_combo.clear()
        seen_names = set()
        candidate_bodies = []
        for bid in (b1, b2, -1):
            if bid is not None and int(bid) not in candidate_bodies:
                candidate_bodies.append(int(bid))
        for bid in candidate_bodies:
            for opt in self.frames_by_body.get(bid, []):
                if opt.name in seen_names:
                    continue
                seen_names.add(opt.name)
                self.frame_combo.addItem(opt.label, opt)
                if opt.name == prev_name:
                    self.frame_combo.setCurrentIndex(self.frame_combo.count() - 1)
        self.frame_combo.blockSignals(False)
        self._emit_single_preview()

    def _emit_single_preview(self, *_args) -> None:
        opt = self.frame_combo.currentData()
        self.preview_changed.emit(opt, opt)
        self._update_validation_ui()


class TorsionalSpringDialog(_SingleFrameElementDialog):
    """Create or edit a single-axis torsional spring-damper (RSDA)."""

    def __init__(
        self,
        bodies: List[RigidBody],
        frames_by_body: Dict[int, List[JointFrameOption]],
        *,
        existing_names: Iterable[str] = (),
        existing: Optional[TorsionalSpringDamper] = None,
        parent=None,
    ):
        title = f"Edit Torsional Spring — {existing.name}" if existing else "Add Torsional Spring"
        super().__init__(
            title,
            bodies,
            frames_by_body,
            existing_names=existing_names,
            editing_name=existing.name if existing else None,
            parent=parent,
        )
        self.resize(480, 420)
        self.name_input.setText(
            existing.name if existing else _unique_default_name("TorsionalSpring", existing_names)
        )
        self._init_single_frame_controls()

        self.axis_combo = QComboBox()
        self.axis_combo.addItems(list(VALID_AXES))
        self.axis_combo.setCurrentText(existing.axis if existing else "+Z")
        self.form.addRow("Axis:", self.axis_combo)

        self.stiffness_spin = _make_nonneg_spin(existing.stiffness if existing else 10.0, " N·m/rad")
        self.damping_spin = _make_nonneg_spin(existing.damping if existing else 0.5, " N·m·s/rad")
        self.free_angle_spin = _make_signed_spin(
            math.degrees(existing.free_angle) if existing else 0.0, " °", decimals=3, limit=36000.0
        )
        self.preload_spin = _make_signed_spin(existing.preload if existing else 0.0, " N·m")

        self.form.addRow("Stiffness (k):", self.stiffness_spin)
        self.form.addRow("Damping (c):", self.damping_spin)
        self.form.addRow("Free angle (θ₀):", self.free_angle_spin)
        self.form.addRow("Preload (τ₀):", self.preload_spin)

        self._finish_layout()

        self.name_input.textChanged.connect(self._update_validation_ui)
        for spin in (self.stiffness_spin, self.damping_spin, self.free_angle_spin, self.preload_spin):
            spin.valueChanged.connect(self._update_validation_ui)

        if existing is not None:
            self._select_combo_by_data(self.body1_combo, int(existing.body1_id))
            self._select_combo_by_data(self.body2_combo, int(existing.body2_id))
        self._refresh_single_frame_options()
        if existing is not None:
            self._select_frame_combo_by_name(self.frame_combo, existing.marker1_source or existing.frame.name)
        self._emit_single_preview()

    def _validate(self) -> Optional[str]:
        err = self._validate_common()
        if err:
            return err
        if self.frame_combo.currentData() is None:
            return "Select an attachment frame."
        if self.axis_combo.currentText() not in VALID_AXES:
            return f"Axis must be one of {VALID_AXES}."
        for label, val in (
            ("Stiffness", self.stiffness_spin.value()),
            ("Damping", self.damping_spin.value()),
        ):
            if not (np.isfinite(val) and val >= 0.0):
                return f"{label} must be finite and non-negative."
        if not np.isfinite(self.free_angle_spin.value()) or not np.isfinite(self.preload_spin.value()):
            return "Free angle and preload must be finite."
        return None

    def get_data(self) -> dict:
        opt = self.frame_combo.currentData()
        return {
            "name": self.name_input.text().strip(),
            "body1_id": int(self.body1_combo.currentData()),
            "body2_id": int(self.body2_combo.currentData()),
            "frame_name": opt.name if opt is not None else "",
            "axis": self.axis_combo.currentText(),
            "stiffness": float(self.stiffness_spin.value()),
            "damping": float(self.damping_spin.value()),
            "free_angle": math.radians(float(self.free_angle_spin.value())),
            "preload": float(self.preload_spin.value()),
        }


class _AxisTripleWidget(QGroupBox):
    """Three non-negative axis spinboxes with an optional 'Same for all axes' toggle."""

    value_changed = Signal()

    def __init__(self, title: str, values: Tuple[float, float, float], suffix: str, parent=None):
        super().__init__(title, parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        isotropic = (
            abs(values[0] - values[1]) <= 1e-12 and abs(values[0] - values[2]) <= 1e-12
        )
        self.same_checkbox = QCheckBox("Same for all axes")
        self.same_checkbox.setChecked(isotropic)
        layout.addWidget(self.same_checkbox)

        row = QHBoxLayout()
        self.x_spin = _make_nonneg_spin(values[0], suffix, decimals=4)
        self.y_spin = _make_nonneg_spin(values[1], suffix, decimals=4)
        self.z_spin = _make_nonneg_spin(values[2], suffix, decimals=4)
        self.x_spin.setPrefix("X: ")
        self.y_spin.setPrefix("Y: ")
        self.z_spin.setPrefix("Z: ")
        for spin in (self.x_spin, self.y_spin, self.z_spin):
            row.addWidget(spin)
        layout.addLayout(row)

        self.same_checkbox.toggled.connect(self._on_same_toggled)
        self.x_spin.valueChanged.connect(self._on_x_changed)
        self.y_spin.valueChanged.connect(self._emit)
        self.z_spin.valueChanged.connect(self._emit)
        self._on_same_toggled(isotropic)

    def _on_same_toggled(self, checked: bool) -> None:
        self.y_spin.setEnabled(not checked)
        self.z_spin.setEnabled(not checked)
        if checked:
            v = self.x_spin.value()
            for s in (self.y_spin, self.z_spin):
                s.blockSignals(True)
                s.setValue(v)
                s.blockSignals(False)
        self._emit()

    def _on_x_changed(self, value: float) -> None:
        if self.same_checkbox.isChecked():
            for s in (self.y_spin, self.z_spin):
                s.blockSignals(True)
                s.setValue(value)
                s.blockSignals(False)
        self._emit()

    def _emit(self, *_args) -> None:
        self.value_changed.emit()

    def values(self) -> List[float]:
        if self.same_checkbox.isChecked():
            v = float(self.x_spin.value())
            return [v, v, v]
        return [float(self.x_spin.value()), float(self.y_spin.value()), float(self.z_spin.value())]

    def set_values(self, vals: Tuple[float, float, float]) -> None:
        v0, v1, v2 = float(vals[0]), float(vals[1]), float(vals[2])
        isotropic = abs(v0 - v1) <= 1e-12 and abs(v0 - v2) <= 1e-12
        self.same_checkbox.setChecked(isotropic)
        self.x_spin.setValue(v0)
        if not isotropic:
            self.y_spin.setValue(v1)
            self.z_spin.setValue(v2)


class BushingDialog(_SingleFrameElementDialog):
    """Create or edit a 6-DOF compliant bushing."""

    def __init__(
        self,
        bodies: List[RigidBody],
        frames_by_body: Dict[int, List[JointFrameOption]],
        *,
        existing_names: Iterable[str] = (),
        existing: Optional[Bushing] = None,
        parent=None,
    ):
        title = f"Edit Bushing — {existing.name}" if existing else "Add Bushing"
        super().__init__(
            title,
            bodies,
            frames_by_body,
            existing_names=existing_names,
            editing_name=existing.name if existing else None,
            parent=parent,
        )
        self.resize(560, 560)
        self._preserved_preload_force = (
            existing.preload_force.tolist() if existing is not None else None
        )
        self._preserved_preload_torque = (
            existing.preload_torque.tolist() if existing is not None else None
        )

        self.name_input.setText(
            existing.name if existing else _unique_default_name("Bushing", existing_names)
        )
        self._init_single_frame_controls()

        kt = tuple(existing.translational_stiffness.tolist()) if existing else (1000.0, 1000.0, 1000.0)
        ct = tuple(existing.translational_damping.tolist()) if existing else (10.0, 10.0, 10.0)
        kr = tuple(existing.rotational_stiffness.tolist()) if existing else (100.0, 100.0, 100.0)
        cr = tuple(existing.rotational_damping.tolist()) if existing else (1.0, 1.0, 1.0)

        self.kt_group = _AxisTripleWidget("Translational Stiffness", kt, " N/m")
        self.ct_group = _AxisTripleWidget("Translational Damping", ct, " N·s/m")
        self.kr_group = _AxisTripleWidget("Rotational Stiffness", kr, " N·m/rad")
        self.cr_group = _AxisTripleWidget("Rotational Damping", cr, " N·m·s/rad")

        for grp in (self.kt_group, self.ct_group, self.kr_group, self.cr_group):
            self._root_layout.addWidget(grp)
            grp.value_changed.connect(self._update_validation_ui)

        self._finish_layout()

        self.name_input.textChanged.connect(self._update_validation_ui)
        if existing is not None:
            self._select_combo_by_data(self.body1_combo, int(existing.body1_id))
            self._select_combo_by_data(self.body2_combo, int(existing.body2_id))
        self._refresh_single_frame_options()
        if existing is not None:
            self._select_frame_combo_by_name(self.frame_combo, existing.marker1_source or existing.frame.name)
        self._emit_single_preview()

    def _validate(self) -> Optional[str]:
        err = self._validate_common()
        if err:
            return err
        if self.frame_combo.currentData() is None:
            return "Select an attachment frame."
        for label, vals in (
            ("Translational stiffness", self.kt_group.values()),
            ("Translational damping", self.ct_group.values()),
            ("Rotational stiffness", self.kr_group.values()),
            ("Rotational damping", self.cr_group.values()),
        ):
            if any(not (np.isfinite(v) and v >= 0.0) for v in vals):
                return f"{label} entries must be finite and non-negative."
        return None

    def get_data(self) -> dict:
        opt = self.frame_combo.currentData()
        data = {
            "name": self.name_input.text().strip(),
            "body1_id": int(self.body1_combo.currentData()),
            "body2_id": int(self.body2_combo.currentData()),
            "frame_name": opt.name if opt is not None else "",
            "translational_stiffness": self.kt_group.values(),
            "translational_damping": self.ct_group.values(),
            "rotational_stiffness": self.kr_group.values(),
            "rotational_damping": self.cr_group.values(),
        }
        if self._preserved_preload_force is not None:
            data["preload_force"] = self._preserved_preload_force
        if self._preserved_preload_torque is not None:
            data["preload_torque"] = self._preserved_preload_torque
        return data
