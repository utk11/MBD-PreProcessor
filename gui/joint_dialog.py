"""Joint editor for choosing one attachment frame on each connected body."""

from typing import Dict, List, Optional

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel, QLineEdit,
    QPushButton, QVBoxLayout,
)

from core.data_structures import Frame, JointType, RigidBody
from core.joint_factory import (
    AXES, AXIAL_JOINTS, JointFrameOption, axis_alignment, resolve_frame, resolve_joint_markers,
)


class JointCreationDialog(QDialog):
    preview_changed = Signal(object, object)

    def __init__(self, bodies: List[RigidBody], frames_by_body: Dict[int, List[JointFrameOption]], parent=None, *, model_size: float = 1.0):
        super().__init__(parent)
        self.setWindowTitle("Create Joint")
        self.resize(540, 680)
        self.bodies = list(bodies)
        self._body_by_id = {int(b.id): b for b in self.bodies}
        self.frames_by_body = frames_by_body
        self._model_size = float(model_size)
        self.assemble_after_create = False
        self._user_edited_length = False

        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)

        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Enter joint name")
        form.addRow("Joint Name:", self.name_input)

        self.type_combo = QComboBox()
        for joint_type in JointType:
            self.type_combo.addItem(joint_type.name, joint_type)
        form.addRow("Joint Type:", self.type_combo)

        self.body1_combo = self._body_combo(0)
        self.body2_combo = self._body_combo(1 if len(self.bodies) > 1 else 0)
        form.addRow("Body 1:", self.body1_combo)
        self.frame1_combo = QComboBox()
        form.addRow("Frame on Body 1:", self.frame1_combo)
        self.axis1_combo = self._axis_combo()
        form.addRow("Axis on Body 1:", self.axis1_combo)
        self.flip1_checkbox = QCheckBox("Flip frame 180°")
        form.addRow("Body 1 Orientation:", self.flip1_checkbox)

        form.addRow(QLabel("Connect to"))
        form.addRow("Body 2:", self.body2_combo)
        self.frame2_combo = QComboBox()
        form.addRow("Frame on Body 2:", self.frame2_combo)
        self.axis2_combo = self._axis_combo()
        form.addRow("Axis on Body 2:", self.axis2_combo)
        self.flip2_checkbox = QCheckBox("Flip frame 180°")
        form.addRow("Body 2 Orientation:", self.flip2_checkbox)

        self.length_label = QLabel("Distance Length:")
        self.length_spin = QDoubleSpinBox()
        self.length_spin.setDecimals(3)
        self.length_spin.setRange(0.0, 1e7)
        self.length_spin.setSuffix(" mm")
        form.addRow(self.length_label, self.length_spin)

        self.keep_offset_checkbox = QCheckBox("Keep current offset")
        form.addRow(self.keep_offset_checkbox)

        self.auto_align_checkbox = QCheckBox("Auto-align frames")
        self.auto_align_checkbox.setChecked(True)
        form.addRow(self.auto_align_checkbox)

        self.adjustments_label = QLabel()
        self.adjustments_label.setWordWrap(True)
        self.adjustments_label.setStyleSheet("color: #3a5a8c; font-size: 9pt;")
        form.addRow(self.adjustments_label)

        self.help_label = QLabel()
        self.help_label.setWordWrap(True)
        form.addRow(self.help_label)
        self.reference_body_checkbox = QCheckBox("Keep Body 1 fixed during assembly")
        form.addRow(self.reference_body_checkbox)

        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.create_button = QPushButton("Create")
        self.assemble_button = QPushButton("Create & Assemble")
        buttons.addButton(self.create_button, QDialogButtonBox.AcceptRole)
        buttons.addButton(self.assemble_button, QDialogButtonBox.AcceptRole)
        buttons.rejected.connect(self.reject)
        self.create_button.clicked.connect(self._accept_without_assembly)
        self.assemble_button.clicked.connect(self._accept_with_assembly)
        layout.addWidget(buttons)

        self.type_combo.currentIndexChanged.connect(self._update_type_controls)
        self.type_combo.currentIndexChanged.connect(self._preview)
        self.body1_combo.currentIndexChanged.connect(lambda _index: self._refresh_frames(1))
        self.body2_combo.currentIndexChanged.connect(lambda _index: self._refresh_frames(2))
        self.body1_combo.currentIndexChanged.connect(self._update_reference_control)
        for combo in (self.frame1_combo, self.frame2_combo):
            combo.currentIndexChanged.connect(self._on_frame_selection_changed)
        for combo in (self.axis1_combo, self.axis2_combo):
            combo.currentIndexChanged.connect(self._preview)
        self.flip1_checkbox.toggled.connect(self._preview)
        self.flip2_checkbox.toggled.connect(self._preview)
        self.keep_offset_checkbox.toggled.connect(self._update_type_controls)
        self.keep_offset_checkbox.toggled.connect(self._preview)
        self.auto_align_checkbox.toggled.connect(self._preview)
        self.length_spin.valueChanged.connect(self._on_length_edited)
        self.name_input.textChanged.connect(self._update_buttons)
        self._refresh_frames(1)
        self._refresh_frames(2)
        self._update_type_controls()
        self._update_reference_control()
        self._update_buttons()
        self._preview()

    def _body_combo(self, initial_index: int) -> QComboBox:
        combo = QComboBox()
        for body in self.bodies:
            combo.addItem(f"{body.name} (ID: {body.id})", int(body.id))
        if combo.count():
            combo.setCurrentIndex(min(initial_index, combo.count() - 1))
        return combo

    @staticmethod
    def _axis_combo() -> QComboBox:
        combo = QComboBox()
        combo.addItems(AXES)
        combo.setCurrentText("+Z")
        return combo

    def _refresh_frames(self, side: int) -> None:
        body_combo = self.body1_combo if side == 1 else self.body2_combo
        frame_combo = self.frame1_combo if side == 1 else self.frame2_combo
        selected_body = body_combo.currentData()
        previous_key = frame_combo.currentData()
        frame_combo.blockSignals(True)
        frame_combo.clear()
        for option in self.frames_by_body.get(int(selected_body), []):
            frame_combo.addItem(option.label, option)
            if option.key == getattr(previous_key, "key", None):
                frame_combo.setCurrentIndex(frame_combo.count() - 1)
        frame_combo.blockSignals(False)
        self._user_edited_length = False
        self._update_buttons()
        self._update_measured_distance()
        self._preview()

    def _on_frame_selection_changed(self, *_args) -> None:
        self._user_edited_length = False
        self._update_measured_distance()
        self._preview()

    def _on_length_edited(self, *_args) -> None:
        self._user_edited_length = True
        self._update_buttons()

    def _resolve_world_pair(self):
        opt1 = self.frame1_combo.currentData()
        opt2 = self.frame2_combo.currentData()
        if opt1 is None or opt2 is None:
            return None, None
        b1 = self._body_by_id.get(int(opt1.owner_body_id))
        b2 = self._body_by_id.get(int(opt2.owner_body_id))
        try:
            w1 = resolve_frame(opt1, b1)
            w2 = resolve_frame(opt2, b2)
        except Exception:
            return None, None
        return w1, w2

    def _update_measured_distance(self) -> None:
        if self._user_edited_length:
            return
        w1, w2 = self._resolve_world_pair()
        if w1 is None or w2 is None:
            return
        dist_mm = float(np.linalg.norm(w2.origin - w1.origin)) * 1000.0
        self.length_spin.blockSignals(True)
        self.length_spin.setValue(dist_mm)
        self.length_spin.blockSignals(False)

    def _update_type_controls(self) -> None:
        joint_type = self.type_combo.currentData()
        enabled = joint_type in AXIAL_JOINTS
        self.axis1_combo.setEnabled(enabled)
        self.axis2_combo.setEnabled(enabled)
        is_distance = joint_type == JointType.DISTANCE
        is_fixed = joint_type == JointType.FIXED
        self.length_label.setVisible(is_distance)
        self.length_spin.setVisible(is_distance)
        self.keep_offset_checkbox.setVisible(is_fixed)
        can_align = joint_type not in (JointType.SPHERICAL, JointType.DISTANCE) and not (
            is_fixed and self.keep_offset_checkbox.isChecked()
        )
        self.auto_align_checkbox.setEnabled(can_align)
        if is_distance:
            self._update_measured_distance()
        self.help_label.setText(
            "Each selected frame stays attached to its body. Create stores the joint; "
            "Create & Assemble also asks the solver to bring the assembly into position."
        )
        self._update_default_name()
        self._update_buttons()

    def _update_default_name(self) -> None:
        if not self.name_input.text() or self.name_input.text().startswith("Joint_"):
            self.name_input.setText(f"Joint_{self.type_combo.currentText()}")

    def _update_buttons(self) -> None:
        joint_type = self.type_combo.currentData()
        length_ok = (joint_type != JointType.DISTANCE) or (self.length_spin.value() > 1e-6)
        complete = (
            bool(self.name_input.text().strip())
            and self.body1_combo.currentData() is not None
            and self.body2_combo.currentData() is not None
            and self.body1_combo.currentData() != self.body2_combo.currentData()
            and self.frame1_combo.currentData() is not None
            and self.frame2_combo.currentData() is not None
            and length_ok
        )
        self.create_button.setEnabled(complete)
        self.assemble_button.setEnabled(complete)

    def _update_reference_control(self, *_args) -> None:
        self.reference_body_checkbox.setVisible(self.body1_combo.currentData() != -1)

    def _preview(self, *_args) -> None:
        self._update_adjustments_label()
        self.preview_changed.emit(self.frame1_combo.currentData(), self.frame2_combo.currentData())

    def _update_adjustments_label(self) -> None:
        w1, w2 = self._resolve_world_pair()
        joint_type = self.type_combo.currentData()
        if w1 is None or w2 is None or joint_type is None:
            self.adjustments_label.setText("")
            return
        if joint_type in AXIAL_JOINTS:
            w1.rotation_matrix = w1.rotation_matrix @ axis_alignment(self.axis1_combo.currentText())
            w2.rotation_matrix = w2.rotation_matrix @ axis_alignment(self.axis2_combo.currentText())
        flip_rot = np.diag([1.0, -1.0, -1.0])
        if self.flip1_checkbox.isChecked():
            w1.rotation_matrix = w1.rotation_matrix @ flip_rot
        if self.flip2_checkbox.isChecked():
            w2.rotation_matrix = w2.rotation_matrix @ flip_rot
        if joint_type == JointType.FIXED and self.keep_offset_checkbox.isChecked():
            self.adjustments_label.setText("Capturing current relative offset between bodies.")
            return
        align = "auto" if self.auto_align_checkbox.isChecked() else "none"
        _, _, adjustments = resolve_joint_markers(joint_type, w1, w2, align=align, model_size=self._model_size)
        if adjustments:
            lines = ["Auto-align adjustments:"] + [f"• {a['detail']}" for a in adjustments]
            self.adjustments_label.setText("\n".join(lines))
        else:
            self.adjustments_label.setText("")

    def _accept_without_assembly(self) -> None:
        self.assemble_after_create = False
        self.accept()

    def _accept_with_assembly(self) -> None:
        self.assemble_after_create = True
        self.accept()

    def get_data(self):
        """Return both independently selected body attachments and their axes."""
        joint_type = self.type_combo.currentData()
        return {
            "name": self.name_input.text().strip(),
            "joint_type": joint_type,
            "body1_id": self.body1_combo.currentData(),
            "body2_id": self.body2_combo.currentData(),
            "frame1": self.frame1_combo.currentData(),
            "frame2": self.frame2_combo.currentData(),
            "axis1": self.axis1_combo.currentText(),
            "axis2": self.axis2_combo.currentText(),
            "flip1": self.flip1_checkbox.isChecked(),
            "flip2": self.flip2_checkbox.isChecked(),
            "align": "auto" if self.auto_align_checkbox.isChecked() else "none",
            "offset": (
                "capture"
                if (joint_type == JointType.FIXED and self.keep_offset_checkbox.isChecked())
                else "coincident"
            ),
            "length": (self.length_spin.value() / 1000.0) if joint_type == JointType.DISTANCE else None,
            "assemble": self.assemble_after_create,
            "reference_body_id": (
                self.body1_combo.currentData()
                if self.reference_body_checkbox.isChecked()
                and self.body1_combo.currentData() != -1
                else None
            ),
        }
