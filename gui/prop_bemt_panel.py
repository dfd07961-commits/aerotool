"""
BEMT 螺旋桨分析面板 (Propeller BEMT Panel)
============================================
单点分析 + 前进比扫掠，展示性能曲线、径向载荷、迎角分布。

严格遵守：
  - GUI 不做任何气动计算，所有物理公式只在 solver 层
  - 用户可见文本全走 tr(key)
  - 不破坏分层
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QFormLayout, QFrame, QScrollArea,
    QLabel, QPushButton, QLineEdit,
    QDoubleSpinBox, QSpinBox, QCheckBox,
    QMessageBox, QApplication,
)
from PySide6.QtCore import Qt

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from gui.lang import tr


class PropBEMTPanel(QWidget):
    """BEMT 螺旋桨分析面板。"""

    def __init__(self):
        super().__init__()
        self._prop = None           # PropellerGeometry
        self._result = None         # dict — 单点 solve 结果
        self._sweep_results = None  # list[dict] — 扫掠结果

        self._build_ui()

    # ============================================================
    # UI 构建
    # ============================================================

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.NoFrame)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(8, 8, 8, 8)
        content_layout.setSpacing(8)

        # ============================================================
        # 1. 参数区（水平四栏）
        # ============================================================
        params_row = QHBoxLayout()
        params_row.setSpacing(6)

        # ---- 左栏：螺旋桨几何 ----
        self.geom_group = QGroupBox(tr("group_prop_geom"))
        geom_form = QFormLayout(self.geom_group)

        self.radius_sb = self._dspin(0.05, 5, 0.5, 0.05, 2, " m")
        geom_form.addRow(tr("prop_radius"), self.radius_sb)

        self.hub_sb = self._dspin(0.005, 1.0, 0.05, 0.005, 3, " m")
        geom_form.addRow(tr("prop_hub_radius"), self.hub_sb)

        self.blades_sb = QSpinBox()
        self.blades_sb.setRange(1, 8); self.blades_sb.setValue(2)
        geom_form.addRow(tr("prop_blades"), self.blades_sb)

        self.chord_root_sb = self._dspin(0.005, 0.5, 0.05, 0.005, 3, " m")
        geom_form.addRow(tr("prop_chord_root"), self.chord_root_sb)

        self.chord_tip_sb = self._dspin(0.005, 0.3, 0.02, 0.005, 3, " m")
        geom_form.addRow(tr("prop_chord_tip"), self.chord_tip_sb)

        self.pitch_root_sb = self._dspin(5, 80, 48, 1, 1, "°")
        geom_form.addRow(tr("prop_pitch_root"), self.pitch_root_sb)

        self.pitch_tip_sb = self._dspin(1, 60, 8, 1, 1, "°")
        geom_form.addRow(tr("prop_pitch_tip"), self.pitch_tip_sb)

        self.n_elem_sb = QSpinBox()
        self.n_elem_sb.setRange(5, 100); self.n_elem_sb.setValue(20)
        geom_form.addRow(tr("prop_n_elements"), self.n_elem_sb)

        geom_form.setVerticalSpacing(3)
        geom_form.setContentsMargins(6, 6, 6, 6)
        params_row.addWidget(self.geom_group, stretch=1)

        # ---- 中左栏：翼型 + 物理 ----
        self.phys_group = QGroupBox(tr("group_prop_airfoil"))
        phys_form = QFormLayout(self.phys_group)

        self.naca_edit = QLineEdit("0012")
        phys_form.addRow(tr("prop_naca"), self.naca_edit)

        self.rho_sb = self._dspin(0.1, 2.0, 1.225, 0.001, 4, " kg/m³")
        phys_form.addRow(tr("strip_rho"), self.rho_sb)

        self.mu_sb = self._dspin(0.5, 5.0, 1.789, 0.1, 3)
        phys_form.addRow(tr("strip_mu"), self.mu_sb)

        phys_form.setVerticalSpacing(3)
        phys_form.setContentsMargins(6, 6, 6, 6)
        params_row.addWidget(self.phys_group, stretch=1)

        # ---- 中右栏：工况参数 ----
        self.op_group = QGroupBox(tr("group_prop_op"))
        op_form = QFormLayout(self.op_group)

        self.vinf_sb = self._dspin(0, 500, 25.0, 1, 1, " m/s")
        op_form.addRow(tr("prop_vinf"), self.vinf_sb)

        self.rpm_sb = QDoubleSpinBox()
        self.rpm_sb.setRange(100, 50000); self.rpm_sb.setValue(8000)
        self.rpm_sb.setSingleStep(100); self.rpm_sb.setDecimals(0)
        op_form.addRow(tr("prop_rpm"), self.rpm_sb)

        op_form.setVerticalSpacing(3)
        op_form.setContentsMargins(6, 6, 6, 6)
        params_row.addWidget(self.op_group, stretch=1)

        # ---- 右栏：扫掠设置 ----
        self.sweep_group = QGroupBox(tr("group_prop_sweep"))
        sweep_form = QFormLayout(self.sweep_group)

        self.sweep_cb = QCheckBox(tr("prop_sweep_mode"))
        self.sweep_cb.toggled.connect(self._on_sweep_toggled)
        sweep_form.addRow(self.sweep_cb)

        self.vmax_sb = self._dspin(1, 500, 60, 1, 1, " m/s")
        self.vmax_sb.setEnabled(False)
        sweep_form.addRow(tr("prop_vmax"), self.vmax_sb)

        self.vsteps_sb = QSpinBox()
        self.vsteps_sb.setRange(5, 100); self.vsteps_sb.setValue(20)
        self.vsteps_sb.setEnabled(False)
        sweep_form.addRow(tr("prop_v_steps"), self.vsteps_sb)

        sweep_form.setVerticalSpacing(3)
        sweep_form.setContentsMargins(6, 6, 6, 6)
        params_row.addWidget(self.sweep_group, stretch=1)

        content_layout.addLayout(params_row)

        # ============================================================
        # 2. [分析] 按钮
        # ============================================================
        self.analyze_btn = QPushButton(tr("btn_analyze"))
        self.analyze_btn.setMinimumHeight(36)
        self.analyze_btn.clicked.connect(self._on_analyze)
        content_layout.addWidget(self.analyze_btn)

        # ============================================================
        # 3. 标量结果行
        # ============================================================
        sep_top = QFrame(); sep_top.setFrameShape(QFrame.HLine)
        sep_top.setStyleSheet("color: #3A4550;")
        content_layout.addWidget(sep_top)

        results_row = QHBoxLayout()
        results_row.setSpacing(10)

        bold = "font-weight:bold; font-size:12pt;"
        title_style = "color: #8B98A5; font-size:9pt;"

        self.t_label, self.t_val = self._make_result_pair(tr("prop_thrust"), bold, title_style)
        results_row.addLayout(self.t_label); results_row.addWidget(self.t_val)
        results_row.addWidget(self._vsep())

        self.q_label, self.q_val = self._make_result_pair(tr("prop_torque"), bold, title_style)
        results_row.addLayout(self.q_label); results_row.addWidget(self.q_val)
        results_row.addWidget(self._vsep())

        self.p_label, self.p_val = self._make_result_pair(tr("prop_power"), bold, title_style)
        results_row.addLayout(self.p_label); results_row.addWidget(self.p_val)
        results_row.addWidget(self._vsep())

        self.ct_label, self.ct_val = self._make_result_pair(tr("prop_ct"), bold, title_style)
        results_row.addLayout(self.ct_label); results_row.addWidget(self.ct_val)
        results_row.addWidget(self._vsep())

        self.cp_label, self.cp_val = self._make_result_pair(tr("prop_cp"), bold, title_style)
        results_row.addLayout(self.cp_label); results_row.addWidget(self.cp_val)
        results_row.addWidget(self._vsep())

        self.j_label, self.j_val = self._make_result_pair(tr("prop_j"), bold, title_style)
        results_row.addLayout(self.j_label); results_row.addWidget(self.j_val)
        results_row.addWidget(self._vsep())

        self.eta_label, self.eta_val = self._make_result_pair(tr("prop_eta"), bold, title_style)
        results_row.addLayout(self.eta_label); results_row.addWidget(self.eta_val)

        # 选定 V SpinBox（扫掠模式）
        self.v_sel_title = QLabel(tr("prop_v_selected"))
        self.v_sel_title.setStyleSheet(title_style)
        self.v_sel_sb = QDoubleSpinBox()
        self.v_sel_sb.setRange(0, 500); self.v_sel_sb.setValue(25)
        self.v_sel_sb.setDecimals(1); self.v_sel_sb.setSuffix(" m/s")
        self.v_sel_sb.valueChanged.connect(self._on_v_selected)
        self.v_sel_sb.setVisible(False)
        self.v_sel_title.setVisible(False)
        results_row.addWidget(self.v_sel_title)
        results_row.addWidget(self.v_sel_sb)

        results_row.addStretch()
        content_layout.addLayout(results_row)

        sep_bot = QFrame(); sep_bot.setFrameShape(QFrame.HLine)
        sep_bot.setStyleSheet("color: #3A4550;")
        content_layout.addWidget(sep_bot)

        # ============================================================
        # 4. 性能曲线图 CT/CP/η vs J（扫掠模式显示）
        # ============================================================
        self.fig_perf = Figure(figsize=(10, 4), dpi=100)
        self.canvas_perf = FigureCanvasQTAgg(self.fig_perf)
        self.canvas_perf.setMinimumHeight(380)
        self.canvas_perf.setVisible(False)
        content_layout.addWidget(self.canvas_perf)

        # ============================================================
        # 5. 径向载荷图 dT/dr
        # ============================================================
        self.fig_radial = Figure(figsize=(10, 4.5), dpi=100)
        self.canvas_radial = FigureCanvasQTAgg(self.fig_radial)
        self.canvas_radial.setMinimumHeight(400)
        content_layout.addWidget(self.canvas_radial)

        # ============================================================
        # 6. 迎角分布图 α(r)
        # ============================================================
        self.fig_alpha = Figure(figsize=(8, 4), dpi=100)
        self.canvas_alpha = FigureCanvasQTAgg(self.fig_alpha)
        self.canvas_alpha.setMinimumHeight(350)
        content_layout.addWidget(self.canvas_alpha)

        content_layout.addStretch()
        scroll.setWidget(content)
        root.addWidget(scroll)

    # ============================================================
    # 工具方法
    # ============================================================

    @staticmethod
    def _dspin(lo, hi, val, step, decimals, suffix=""):
        sb = QDoubleSpinBox()
        sb.setRange(lo, hi); sb.setValue(val)
        sb.setSingleStep(step); sb.setDecimals(decimals)
        if suffix: sb.setSuffix(suffix)
        return sb

    @staticmethod
    def _make_result_pair(title_text, val_style, title_style):
        title_lbl = QLabel(title_text)
        title_lbl.setStyleSheet(title_style)
        val_lbl = QLabel("—")
        val_lbl.setStyleSheet(val_style)
        pair = QVBoxLayout()
        pair.setSpacing(1)
        pair.addWidget(title_lbl)
        pair.addWidget(val_lbl)
        return pair, val_lbl

    @staticmethod
    def _vsep():
        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setStyleSheet("color: #3A4550;")
        return sep

    # ============================================================
    # 扫掠模式联动
    # ============================================================

    def _on_sweep_toggled(self, checked):
        self.vmax_sb.setEnabled(checked)
        self.vsteps_sb.setEnabled(checked)
        self.v_sel_sb.setVisible(checked)
        self.v_sel_title.setVisible(checked)
        self.canvas_perf.setVisible(checked)

    # ============================================================
    # 分析流程
    # ============================================================

    def _on_analyze(self):
        naca_str = self.naca_edit.text().strip()
        if not naca_str:
            QMessageBox.warning(self, "Error", tr("input_naca_err"))
            return
        from geometry.airfoil import naca_airfoil
        try:
            af = naca_airfoil(naca_str)
        except Exception as e:
            QMessageBox.warning(self, tr("naca_error_title"),
                                tr("naca_error_msg").format(str(e)))
            return

        from geometry.propeller import PropellerGeometry
        from solver.bemt_solver import BEMTSolver

        rho = self.rho_sb.value()
        mu = self.mu_sb.value() * 1e-5

        prop = PropellerGeometry(
            radius=self.radius_sb.value(),
            hub_radius=self.hub_sb.value(),
            n_blades=self.blades_sb.value(),
            chord_root=self.chord_root_sb.value(),
            chord_tip=self.chord_tip_sb.value(),
            pitch_root_deg=self.pitch_root_sb.value(),
            pitch_tip_deg=self.pitch_tip_sb.value(),
            n_elements=self.n_elem_sb.value(),
            airfoil=af,
        )
        solver = BEMTSolver(prop, rho=rho, mu=mu, nf_model_size="large")

        self.analyze_btn.setText(tr("btn_analyzing"))
        self.analyze_btn.setEnabled(False)
        QApplication.processEvents()

        try:
            if self.sweep_cb.isChecked():
                self._run_sweep(solver, prop)
            else:
                self._run_single(solver, prop)
        except Exception as e:
            QMessageBox.critical(self, tr("session_error"), str(e))
        finally:
            self.analyze_btn.setText(tr("btn_analyze"))
            self.analyze_btn.setEnabled(True)

    def _run_single(self, solver, prop):
        V_inf = self.vinf_sb.value()
        rpm = self.rpm_sb.value()

        result = solver.solve(V=V_inf, rpm=rpm)

        self._prop = prop
        self._result = result
        self._sweep_results = None

        base_fs = getattr(self.window(), 'current_base_pt', 14)

        # 径向载荷图
        from visualization.plot_propeller import plot_radial_load
        plot_radial_load(result, save_path=None,
                         fig=self.fig_radial, base_fontsize=base_fs)
        self.canvas_radial.draw()

        # 迎角分布图
        from visualization.plot_propeller import plot_alpha_distribution
        plot_alpha_distribution(result, save_path=None,
                                fig=self.fig_alpha, base_fontsize=base_fs)
        self.canvas_alpha.draw()

        # 性能曲线图清空（扫掠才有数据）
        self.fig_perf.clear()
        self.canvas_perf.draw()

        self._update_scalars(result)

    def _run_sweep(self, solver, prop):
        rpm = self.rpm_sb.value()
        V_max = self.vmax_sb.value()
        n_steps = self.vsteps_sb.value()

        V_list = np.linspace(0, V_max, n_steps).tolist()
        sweep_results = solver.sweep_advance_ratio(V_list=V_list, rpm=rpm)

        self._prop = prop
        self._sweep_results = sweep_results
        self._result = None

        base_fs = getattr(self.window(), 'current_base_pt', 14)

        # 性能曲线图
        from visualization.plot_propeller import plot_performance_curves
        plot_performance_curves(sweep_results, save_path=None,
                                fig=self.fig_perf, base_fontsize=base_fs)
        self.canvas_perf.draw()

        # 设置"选定 V" SpinBox
        self.v_sel_sb.blockSignals(True)
        self.v_sel_sb.setRange(0, V_max)
        mid_i = len(sweep_results) // 2
        mid_V = float(sweep_results[mid_i]["V"])
        self.v_sel_sb.setValue(mid_V)
        self.v_sel_sb.blockSignals(False)

        # 触发选定 V → 径向+迎角图
        self._on_v_selected()

    # ============================================================
    # 扫掠模式下选定 V 回调
    # ============================================================

    def _on_v_selected(self):
        if self._sweep_results is None:
            return

        V_sel = self.v_sel_sb.value()
        # 找最近 V 的 result
        V_vals = [r["V"] for r in self._sweep_results]
        i = int(np.argmin(np.abs(np.array(V_vals) - V_sel)))
        result = self._sweep_results[i]

        base_fs = getattr(self.window(), 'current_base_pt', 14)

        from visualization.plot_propeller import plot_radial_load, plot_alpha_distribution
        plot_radial_load(result, save_path=None,
                         fig=self.fig_radial, base_fontsize=base_fs)
        self.canvas_radial.draw()

        plot_alpha_distribution(result, save_path=None,
                                fig=self.fig_alpha, base_fontsize=base_fs)
        self.canvas_alpha.draw()

        self._update_scalars(result)

    # ============================================================
    # 更新标量行
    # ============================================================

    def _update_scalars(self, result):
        self.t_val.setText(f"{result['Thrust_N']:.1f} N")
        self.q_val.setText(f"{result['Torque_Nm']:.2f} N·m")
        self.p_val.setText(f"{result['Power_W']:.1f} W")
        self.ct_val.setText(f"{result['CT']:.4f}")
        self.cp_val.setText(f"{result['CP']:.4f}")
        self.j_val.setText(f"{result['J']:.3f}")
        self.eta_val.setText(f"{result['efficiency']*100:.1f}%")

    # ============================================================
    # 语言切换
    # ============================================================

    def _retranslate(self):
        self.geom_group.setTitle(tr("group_prop_geom"))
        self.phys_group.setTitle(tr("group_prop_airfoil"))
        self.op_group.setTitle(tr("group_prop_op"))
        self.sweep_group.setTitle(tr("group_prop_sweep"))

        self.analyze_btn.setText(tr("btn_analyze"))

        self._relabel_form(self.geom_group, [
            (tr("prop_radius"),     self.radius_sb),
            (tr("prop_hub_radius"), self.hub_sb),
            (tr("prop_blades"),     self.blades_sb),
            (tr("prop_chord_root"), self.chord_root_sb),
            (tr("prop_chord_tip"),  self.chord_tip_sb),
            (tr("prop_pitch_root"), self.pitch_root_sb),
            (tr("prop_pitch_tip"),  self.pitch_tip_sb),
            (tr("prop_n_elements"), self.n_elem_sb),
        ])
        self._relabel_form(self.phys_group, [
            (tr("prop_naca"),   self.naca_edit),
            (tr("strip_rho"),   self.rho_sb),
            (tr("strip_mu"),    self.mu_sb),
        ])
        self._relabel_form(self.op_group, [
            (tr("prop_vinf"),   self.vinf_sb),
            (tr("prop_rpm"),    self.rpm_sb),
        ])
        self._relabel_form(self.sweep_group, [
            (tr("prop_vmax"),   self.vmax_sb),
            (tr("prop_v_steps"), self.vsteps_sb),
        ])

        self.sweep_cb.setText(tr("prop_sweep_mode"))

        self._update_pair_title(self.t_label, tr("prop_thrust"))
        self._update_pair_title(self.q_label, tr("prop_torque"))
        self._update_pair_title(self.p_label, tr("prop_power"))
        self._update_pair_title(self.ct_label, tr("prop_ct"))
        self._update_pair_title(self.cp_label, tr("prop_cp"))
        self._update_pair_title(self.j_label, tr("prop_j"))
        self._update_pair_title(self.eta_label, tr("prop_eta"))
        self.v_sel_title.setText(tr("prop_v_selected"))

    @staticmethod
    def _relabel_form(group_box, pairs):
        layout = group_box.layout()
        for text, field_widget in pairs:
            label = layout.labelForField(field_widget)
            if label is not None:
                label.setText(text)

    @staticmethod
    def _update_pair_title(pair_layout, text):
        if pair_layout.count() > 0:
            title_item = pair_layout.itemAt(0)
            if title_item and title_item.widget():
                title_item.widget().setText(text)
