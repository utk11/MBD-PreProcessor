"""Dock widget for forward-dynamics simulation settings."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from core.dynamics import DEFAULT_DENSITY


class SimulationSettingsDock(QDockWidget):
    """Configurable parameters for forward-dynamics playback."""

    settings_changed = Signal()

    def __init__(self, parent=None):
        super().__init__("Simulation Settings", parent)
        self.setObjectName("simulationSettingsDock")
        self.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        container = QWidget()
        scroll.setWidget(container)
        self.setWidget(scroll)

        root = QVBoxLayout(container)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # --- Integration & playback ---
        integ_group = QGroupBox("Integration && Playback")
        integ_form = QFormLayout(integ_group)

        self.dt_spin = QDoubleSpinBox()
        self.dt_spin.setRange(0.01, 50.0)
        self.dt_spin.setDecimals(3)
        self.dt_spin.setSingleStep(0.1)
        self.dt_spin.setValue(0.5)
        self.dt_spin.setSuffix(" ms")
        self.dt_spin.setToolTip("Integration time step in milliseconds (default 0.5 ms).")
        integ_form.addRow("Time step:", self.dt_spin)

        self.rate_spin = QDoubleSpinBox()
        self.rate_spin.setRange(0.01, 10.0)
        self.rate_spin.setDecimals(2)
        self.rate_spin.setSingleStep(0.1)
        self.rate_spin.setValue(1.0)
        self.rate_spin.setSuffix(" ×")
        self.rate_spin.setToolTip("Target playback speed relative to real time.")
        integ_form.addRow("Playback speed:", self.rate_spin)

        self.solver_combo = QComboBox()
        self.solver_combo.addItem("Sparse (CHOLMOD)", "sparse")
        self.solver_combo.addItem("Dense (LAPACK)", "dense")
        self.solver_combo.setCurrentIndex(0)
        integ_form.addRow("Linear solver:", self.solver_combo)

        self.damping_spin = QDoubleSpinBox()
        self.damping_spin.setRange(0.0, 1e6)
        self.damping_spin.setDecimals(4)
        self.damping_spin.setSingleStep(0.1)
        self.damping_spin.setValue(0.0)
        self.damping_spin.setToolTip("Global linear and angular viscous damping.")
        integ_form.addRow("Global damping:", self.damping_spin)

        self.theta_spin = QDoubleSpinBox()
        self.theta_spin.setRange(0.5, 1.0)
        self.theta_spin.setDecimals(3)
        self.theta_spin.setSingleStep(0.05)
        self.theta_spin.setValue(0.5)
        self.theta_spin.setToolTip(
            "Implicit integration parameter θ ∈ [0.5, 1.0].\n"
            "• 0.5: conservative (energy-preserving for resolved springs).\n"
            "• > 0.5 to 1.0: dissipative (1.0 = backward Euler, damps stiff/high-frequency modes)."
        )
        integ_form.addRow("Implicit θ:", self.theta_spin)

        self.density_spin = QDoubleSpinBox()
        self.density_spin.setRange(1.0, 1e6)
        self.density_spin.setDecimals(1)
        self.density_spin.setSingleStep(100.0)
        self.density_spin.setValue(float(DEFAULT_DENSITY))
        self.density_spin.setSuffix(" kg/m³")
        self.density_spin.setToolTip("Default density used for bodies without an explicit density.")
        integ_form.addRow("Default density:", self.density_spin)

        stop_row = QHBoxLayout()
        self.stop_time_check = QCheckBox("Enable")
        self.stop_time_check.setChecked(False)
        self.stop_time_spin = QDoubleSpinBox()
        self.stop_time_spin.setRange(0.01, 1e5)
        self.stop_time_spin.setDecimals(2)
        self.stop_time_spin.setSingleStep(1.0)
        self.stop_time_spin.setValue(10.0)
        self.stop_time_spin.setSuffix(" s")
        self.stop_time_spin.setEnabled(False)
        self.stop_time_check.toggled.connect(self.stop_time_spin.setEnabled)
        stop_row.addWidget(self.stop_time_check)
        stop_row.addWidget(self.stop_time_spin, 1)
        integ_form.addRow("Stop time:", stop_row)

        root.addWidget(integ_group)

        # --- Gravity ---
        grav_group = QGroupBox("Gravity (m/s²)")
        grav_layout = QVBoxLayout(grav_group)

        grav_form = QFormLayout()
        self.gx_spin = self._gravity_spin(0.0)
        self.gy_spin = self._gravity_spin(0.0)
        self.gz_spin = self._gravity_spin(-9.81)
        grav_form.addRow("X:", self.gx_spin)
        grav_form.addRow("Y:", self.gy_spin)
        grav_form.addRow("Z:", self.gz_spin)
        grav_layout.addLayout(grav_form)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Presets:"))
        self.preset_neg_z_btn = QPushButton("−Z")
        self.preset_neg_y_btn = QPushButton("−Y")
        self.preset_off_btn = QPushButton("Off")
        self.preset_neg_z_btn.clicked.connect(lambda: self.set_gravity(0.0, 0.0, -9.81))
        self.preset_neg_y_btn.clicked.connect(lambda: self.set_gravity(0.0, -9.81, 0.0))
        self.preset_off_btn.clicked.connect(lambda: self.set_gravity(0.0, 0.0, 0.0))
        for btn in (self.preset_neg_z_btn, self.preset_neg_y_btn, self.preset_off_btn):
            preset_row.addWidget(btn)
        grav_layout.addLayout(preset_row)

        root.addWidget(grav_group)

        note = QLabel(
            "Settings apply on the next Play from Reset; changing settings while paused "
            "restarts the session from the current poses."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: gray; font-size: 9pt;")
        root.addWidget(note)
        root.addStretch()

        # Connect change signals
        for spin in (
            self.dt_spin,
            self.rate_spin,
            self.damping_spin,
            self.theta_spin,
            self.density_spin,
            self.stop_time_spin,
            self.gx_spin,
            self.gy_spin,
            self.gz_spin,
        ):
            spin.valueChanged.connect(self._emit_changed)
        self.solver_combo.currentIndexChanged.connect(self._emit_changed)
        self.stop_time_check.toggled.connect(self._emit_changed)

    @staticmethod
    def _gravity_spin(initial: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(-1000.0, 1000.0)
        spin.setDecimals(3)
        spin.setSingleStep(0.5)
        spin.setValue(initial)
        return spin

    def _emit_changed(self, *_args) -> None:
        self.settings_changed.emit()

    def set_gravity(self, gx: float, gy: float, gz: float) -> None:
        for spin, val in ((self.gx_spin, gx), (self.gy_spin, gy), (self.gz_spin, gz)):
            spin.blockSignals(True)
            spin.setValue(float(val))
            spin.blockSignals(False)
        self._emit_changed()

    def get_settings(self) -> dict:
        return {
            "dt": float(self.dt_spin.value()) * 1e-3,
            "rate": float(self.rate_spin.value()),
            "gravity": (
                float(self.gx_spin.value()),
                float(self.gy_spin.value()),
                float(self.gz_spin.value()),
            ),
            "linear_solver": str(self.solver_combo.currentData()),
            "damping": float(self.damping_spin.value()),
            "implicit_theta": float(self.theta_spin.value()),
            "default_density": float(self.density_spin.value()),
            "duration_s": float(self.stop_time_spin.value()) if self.stop_time_check.isChecked() else None,
        }
