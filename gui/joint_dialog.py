"""Joint editor for choosing one attachment frame on each connected body."""

from typing import Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget,
)

from core.data_structures import Frame, JointType, RigidBody
from core.joint_factory import (
    AXES, AXIAL_JOINTS, JointFrameOption, axis_alignment, resolve_frame, resolve_joint_markers,
)


EMPTY_SLOT_TEXT = "— click a body —"


class JointCreationDialog(QDialog):
    preview_changed = Signal(object, object)
    body_selection_changed = Signal(int, object)    # side (1 or 2), body_id or None (empty slot)
    frame_selection_changed = Signal(int, object)   # side (1 or 2), JointFrameOption or None
    create_frame_requested = Signal(int)            # side (1 or 2)
    submitted = Signal(dict)
    cancelled = Signal()

    def __init__(
        self,
        bodies: List[RigidBody],
        frames_by_body: Dict[int, List[JointFrameOption]],
        parent=None,
        *,
        model_size: float = 1.0,
        embedded: bool = False,
    ):
        super().__init__(parent)
        self._embedded = bool(embedded)
        if self._embedded:
            self.setWindowFlags(Qt.Widget)
        self.setWindowTitle("Create Joint")
        if not self._embedded:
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

        # Embedded (workspace) mode starts with both slots empty: the user fills them by
        # clicking bodies in the assembly view, or picks from the drop-down.
        self.body1_combo = self._body_combo(0)
        self.body2_combo = self._body_combo(1 if len(self.bodies) > 1 else 0)

        if self._embedded:
            # Empty slots read "click a body" and the body views say where to click,
            # so no extra hint text is needed in the narrow side panel.
            self.clear_both_button = QPushButton("Clear both bodies")
            self.clear_both_button.setToolTip("Empty Body 1 and Body 2 so you can pick again.")
            self.clear_both_button.clicked.connect(self.clear_both)
            form.addRow(self.clear_both_button)
        else:
            self.clear_both_button = None

        self.create_frame1_button = QPushButton("From selection")
        self.create_frame1_button.setToolTip(
            "Create a frame on Body 1 from the latest selected face, edge, or vertex."
        )
        self.create_frame2_button = QPushButton("From selection")
        self.create_frame2_button.setToolTip(
            "Create a frame on Body 2 from the latest selected face, edge, or vertex."
        )
        self.frame1_combo = self._frame_combo()
        self.frame2_combo = self._frame_combo()
        self.frame1_feedback_label = self._feedback_label()
        self.frame2_feedback_label = self._feedback_label()
        self.axis1_combo = self._axis_combo()
        self.axis2_combo = self._axis_combo()
        self.flip1_checkbox = QCheckBox("Flip frame 180°")
        self.flip2_checkbox = QCheckBox("Flip frame 180°")
        self.clear1_button = QPushButton("Clear")
        self.clear2_button = QPushButton("Clear")
        self.clear1_button.setToolTip("Empty Body 1 so you can pick a different body.")
        self.clear2_button.setToolTip("Empty Body 2 so you can pick a different body.")
        self.clear1_button.clicked.connect(lambda: self.clear_side(1))
        self.clear2_button.clicked.connect(lambda: self.clear_side(2))
        self.clear1_button.setVisible(self._embedded)
        self.clear2_button.setVisible(self._embedded)

        for side in (1, 2):
            box = QGroupBox(f"Body {side}")
            box_form = QFormLayout(box)
            box_form.setContentsMargins(8, 6, 8, 6)
            box_form.setRowWrapPolicy(QFormLayout.WrapLongRows)
            body_combo = self.body1_combo if side == 1 else self.body2_combo
            clear_button = self.clear1_button if side == 1 else self.clear2_button
            box_form.addRow("Body:", self._frame_row(body_combo, clear_button))
            frame_combo = self.frame1_combo if side == 1 else self.frame2_combo
            frame_button = self.create_frame1_button if side == 1 else self.create_frame2_button
            box_form.addRow("Frame:", self._frame_row(frame_combo, frame_button))
            box_form.addRow("", self.frame1_feedback_label if side == 1 else self.frame2_feedback_label)
            box_form.addRow("Axis:", self.axis1_combo if side == 1 else self.axis2_combo)
            box_form.addRow("", self.flip1_checkbox if side == 1 else self.flip2_checkbox)
            form.addRow(box)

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
        # The side panel is narrow; button tooltips carry this text instead.
        self.help_label.setVisible(not self._embedded)
        self.reference_body_checkbox = QCheckBox("Keep Body 1 fixed during assembly")
        form.addRow(self.reference_body_checkbox)

        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.button_box = buttons
        self.cancel_button = buttons.button(QDialogButtonBox.Cancel)
        self.create_button = QPushButton("Create")
        self.assemble_button = QPushButton("Create && Assemble")
        self.create_button.setToolTip("Store the joint. Bodies stay where they are.")
        self.assemble_button.setToolTip("Store the joint and ask the solver to bring the assembly into position.")
        buttons.addButton(self.create_button, QDialogButtonBox.AcceptRole)
        if self._embedded:
            # Narrow side panel: the long button gets its own row.
            layout.addWidget(self.assemble_button)
        else:
            buttons.addButton(self.assemble_button, QDialogButtonBox.AcceptRole)
        buttons.rejected.connect(self._on_cancel_clicked)
        self.create_button.clicked.connect(self._accept_without_assembly)
        self.assemble_button.clicked.connect(self._accept_with_assembly)
        layout.addWidget(buttons)

        self.create_frame1_button.clicked.connect(lambda: self.create_frame_requested.emit(1))
        self.create_frame2_button.clicked.connect(lambda: self.create_frame_requested.emit(2))

        self.type_combo.currentIndexChanged.connect(self._update_type_controls)
        self.type_combo.currentIndexChanged.connect(self._preview)
        self.body1_combo.currentIndexChanged.connect(lambda _index: self._on_body_changed(1))
        self.body2_combo.currentIndexChanged.connect(lambda _index: self._on_body_changed(2))
        self.body1_combo.currentIndexChanged.connect(self._update_reference_control)
        self.frame1_combo.currentIndexChanged.connect(lambda _index: self._on_frame_selection_changed(1))
        self.frame2_combo.currentIndexChanged.connect(lambda _index: self._on_frame_selection_changed(2))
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
        combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(10)
        self._fill_body_combo(combo, None if self._embedded else initial_index)
        return combo

    def _fill_body_combo(self, combo: QComboBox, initial) -> None:
        """Fill a body combo. ``initial`` is an index, or None to leave the slot empty."""
        combo.clear()
        if self._embedded:
            combo.addItem(EMPTY_SLOT_TEXT, None)
        for body in self.bodies:
            combo.addItem(f"{body.name} (ID: {body.id})", int(body.id))
        if initial is None:
            combo.setCurrentIndex(0)
        elif combo.count():
            combo.setCurrentIndex(min(int(initial), combo.count() - 1))

    def _body_combo_for(self, side: int) -> QComboBox:
        return self.body1_combo if int(side) == 1 else self.body2_combo

    def set_side_body(self, side: int, body_id) -> bool:
        """Put ``body_id`` (or None to empty it) into one slot. Returns False if not listed."""
        combo = self._body_combo_for(side)
        idx = combo.findData(None if body_id is None else int(body_id))
        if body_id is None and idx < 0:
            idx = 0 if self._embedded else -1
        if idx < 0:
            return False
        combo.setCurrentIndex(idx)
        return True

    def clear_side(self, side: int) -> None:
        self.set_side_body(side, None)

    def clear_both(self) -> None:
        self.clear_side(1)
        self.clear_side(2)

    def assign_body(self, body_id: int) -> int:
        """Fill the first empty slot with ``body_id``; returns the side filled, or 0.

        A body already in a slot, or a click when both slots are full, changes nothing:
        the user clears a slot first to pick a different body.
        """
        if body_id is None:
            return 0
        bid = int(body_id)
        current = (self.body1_combo.currentData(), self.body2_combo.currentData())
        if bid in [c for c in current if c is not None]:
            return 0
        for side, value in ((1, current[0]), (2, current[1])):
            if value is None:
                return side if self.set_side_body(side, bid) else 0
        return 0

    @staticmethod
    def _frame_combo() -> QComboBox:
        combo = QComboBox()
        combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(6)
        return combo

    @staticmethod
    def _frame_row(combo: QComboBox, button: QPushButton) -> QWidget:
        row = QWidget()
        hbox = QHBoxLayout(row)
        hbox.setContentsMargins(0, 0, 0, 0)
        hbox.setSpacing(6)
        hbox.addWidget(combo, 1)
        hbox.addWidget(button, 0)
        return row

    @staticmethod
    def _feedback_label() -> QLabel:
        label = QLabel("")
        label.setWordWrap(True)
        label.setStyleSheet("color: #b45309; font-size: 9pt;")
        label.setVisible(False)
        return label

    @staticmethod
    def _axis_combo() -> QComboBox:
        combo = QComboBox()
        combo.addItems(AXES)
        combo.setCurrentText("+Z")
        return combo

    def set_side_feedback(self, side: int, message: str) -> None:
        label = self.frame1_feedback_label if side == 1 else self.frame2_feedback_label
        text = str(message or "").strip()
        label.setText(text)
        label.setVisible(bool(text))

    def clear_feedback(self, side: Optional[int] = None) -> None:
        if side in (None, 1):
            self.set_side_feedback(1, "")
        if side in (None, 2):
            self.set_side_feedback(2, "")

    def set_frames_by_body(
        self,
        frames_by_body: Dict[int, List[JointFrameOption]],
        *,
        select_frame_on_side: Optional[Tuple[int, str]] = None,
    ) -> None:
        """Replace available frame options and refresh both frame combos."""
        self.frames_by_body = frames_by_body
        select_map = {}
        if select_frame_on_side is not None:
            select_map[int(select_frame_on_side[0])] = str(select_frame_on_side[1])
        self._refresh_frames(1, select_frame_name=select_map.get(1))
        self._refresh_frames(2, select_frame_name=select_map.get(2))

    def set_bodies_and_frames(
        self,
        bodies: List[RigidBody],
        frames_by_body: Dict[int, List[JointFrameOption]],
    ) -> None:
        """Refresh body lists and frame lists while preserving selections where possible."""
        prev1 = self.body1_combo.currentData()
        prev2 = self.body2_combo.currentData()
        self.bodies = list(bodies)
        self._body_by_id = {int(b.id): b for b in self.bodies}
        self.frames_by_body = frames_by_body

        for side, combo, prev in ((1, self.body1_combo, prev1), (2, self.body2_combo, prev2)):
            combo.blockSignals(True)
            self._fill_body_combo(combo, None if self._embedded else (0 if side == 1 else 1))
            if prev is not None:
                idx = combo.findData(int(prev))
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            combo.blockSignals(False)

        self._update_reference_control()
        self._refresh_frames(1)
        self._refresh_frames(2)
        for side in (1, 2):
            value = self._body_combo_for(side).currentData()
            self.body_selection_changed.emit(side, None if value is None else int(value))

    def _on_body_changed(self, side: int) -> None:
        self.clear_feedback(side)
        self._refresh_frames(side)
        body_id = self._body_combo_for(side).currentData()
        self.body_selection_changed.emit(side, None if body_id is None else int(body_id))

    def _refresh_frames(self, side: int, *, select_frame_name: Optional[str] = None) -> None:
        body_combo = self.body1_combo if side == 1 else self.body2_combo
        frame_combo = self.frame1_combo if side == 1 else self.frame2_combo
        selected_body = body_combo.currentData()
        previous_opt = frame_combo.currentData()
        previous_key = getattr(previous_opt, "key", None)
        frame_combo.blockSignals(True)
        frame_combo.clear()
        if selected_body is not None:
            for option in self.frames_by_body.get(int(selected_body), []):
                frame_combo.addItem(option.label, option)
                if select_frame_name is not None:
                    if option.name == select_frame_name or option.key == select_frame_name:
                        frame_combo.setCurrentIndex(frame_combo.count() - 1)
                elif previous_key is not None and option.key == previous_key:
                    frame_combo.setCurrentIndex(frame_combo.count() - 1)
        frame_combo.blockSignals(False)
        self._user_edited_length = False
        self._update_buttons()
        self._update_measured_distance()
        self.frame_selection_changed.emit(side, frame_combo.currentData())
        self._preview()

    def _on_frame_selection_changed(self, side: int = 1, *_args) -> None:
        self._user_edited_length = False
        self._update_buttons()
        self._update_measured_distance()
        frame_combo = self.frame1_combo if side == 1 else self.frame2_combo
        self.frame_selection_changed.emit(side, frame_combo.currentData())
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
        value = self.body1_combo.currentData()
        self.reference_body_checkbox.setVisible(value is not None and value != -1)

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
        if self._embedded:
            self.submitted.emit(self.get_data())
        else:
            self.accept()

    def _accept_with_assembly(self) -> None:
        self.assemble_after_create = True
        if self._embedded:
            self.submitted.emit(self.get_data())
        else:
            self.accept()

    def _on_cancel_clicked(self) -> None:
        if self._embedded:
            self.cancelled.emit()
        else:
            self.reject()

    def accept(self) -> None:
        if self._embedded:
            self.submitted.emit(self.get_data())
        else:
            super().accept()

    def reject(self) -> None:
        if self._embedded:
            self.cancelled.emit()
        else:
            super().reject()

    def keyPressEvent(self, event) -> None:
        if self._embedded and event.key() == Qt.Key_Escape:
            event.ignore()
            return
        super().keyPressEvent(event)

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
