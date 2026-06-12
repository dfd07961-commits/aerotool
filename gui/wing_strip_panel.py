"""
Strip Theory 粘性修正分析面板
=============================
接入主窗口的 Wing Strip tab：几何 + 翼型 + 物理参数输入
→ 迎角扫掠（for 循环，StripTheory 仅支持单 α）→ 全宽图片 + 标量行。

布局：垂直滚动（QScrollArea）
  参数区（三栏） → 按钮 → 标量行 → CL-α 图 → 四合一图

严格遵守：
  - GUI 不做任何气动计算，所有物理公式只在 solver 层
  - 用户可见文本全走 tr(key)
  - 选定迎角变化时从已有扫掠结果取用，不重新 solve()
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QFormLayout, QFrame, QScrollArea,
    QLabel, QPushButton, QLineEdit,
    QDoubleSpinBox, QSpinBox, QMessageBox,
)
from PySide6.QtCore import Qt

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from gui.lang import tr


class WingStripPanel(QWidget):
    """Strip Theory 粘性修正面板 —— VLM + NeuralFoil 条带积分。"""

    def __init__(self):
        super().__init__()
        self._sweep_results = None
        self._sweep_for_plot = None
        self._wing_geom = None
        self._alphas = None

        self._build_ui()

    # ============================================================
    # UI 构建
    # ============================================================

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        # ---- QScrollArea 包裹全部内容 ----
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.NoFrame)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(8, 8, 8, 8)
        content_layout.setSpacing(8)

        # ============================================================
        # 1. 参数区（三栏水平排列）
        # ============================================================
        params_row = QHBoxLayout()
        params_row.setSpacing(8)

        # 左栏：几何参数
        self.geom_group = QGroupBox(tr("group_geometry"))
        geom_form = QFormLayout(self.geom_group)
        self.span_sb = self._make_dspin(0.5, 100, 10.0, 0.5, 1, " m")
        geom_form.addRow(tr("wing_span"), self.span_sb)
        self.chord_sb = self._make_dspin(0.05, 20, 1.0, 0.1, 3, " m")
        geom_form.addRow(tr("wing_chord"), self.chord_sb)
        self.n_sb = QSpinBox(); self.n_sb.setRange(4, 200); self.n_sb.setValue(20)
        geom_form.addRow(tr("wing_panels"), self.n_sb)
        self.sweep_sb = self._make_dspin(-45, 45, 0.0, 1, 1, "°")
        geom_form.addRow(tr("wing_sweep"), self.sweep_sb)
        self.taper_sb = self._make_dspin(0.1, 1.0, 1.0, 0.05, 2); self.taper_sb.setSuffix("")
        geom_form.addRow(tr("wing_taper"), self.taper_sb)
        self.twist_sb = self._make_dspin(-15, 15, 0.0, 1, 1, "°")
        geom_form.addRow(tr("wing_twist"), self.twist_sb)
        params_row.addWidget(self.geom_group, stretch=1)

        # 中栏：翼型 + 物理参数
        self.phys_group = QGroupBox(tr("group_airfoil_physics"))
        phys_form = QFormLayout(self.phys_group)
        self.naca_edit = QLineEdit("2412")
        phys_form.addRow(tr("strip_naca"), self.naca_edit)
        self.re_sb = self._make_dspin(0.01, 50, 1.0, 0.1, 2); self.re_sb.setSuffix("")
        phys_form.addRow(tr("strip_Re"), self.re_sb)
        self.vinf_sb = self._make_dspin(1, 500, 30.0, 1, 1, " m/s")
        phys_form.addRow(tr("strip_Vinf"), self.vinf_sb)
        self.rho_sb = self._make_dspin(0.1, 2.0, 1.225, 0.001, 4, " kg/m³")
        phys_form.addRow(tr("strip_rho"), self.rho_sb)
        self.mu_sb = self._make_dspin(0.5, 5.0, 1.789, 0.1, 3); self.mu_sb.setSuffix("")
        phys_form.addRow(tr("strip_mu"), self.mu_sb)
        params_row.addWidget(self.phys_group, stretch=1)

        # 右栏：分析参数（α min/max/step，不放 selected α）
        self.analysis_group = QGroupBox(tr("group_analysis"))
        anal_form = QFormLayout(self.analysis_group)
        self.amin_sb = self._make_dspin(-20, 20, -2.0, 1, 1, "°")
        anal_form.addRow(tr("alpha_min"), self.amin_sb)
        self.amax_sb = self._make_dspin(-10, 30, 12.0, 1, 1, "°")
        anal_form.addRow(tr("alpha_max"), self.amax_sb)
        self.astep_sb = self._make_dspin(0.1, 5.0, 1.0, 0.1, 2, "°")
        anal_form.addRow(tr("alpha_step"), self.astep_sb)
        params_row.addWidget(self.analysis_group, stretch=1)

        content_layout.addLayout(params_row)

        # ============================================================
        # 2. 分析按钮 + 3D 查看
        # ============================================================
        btn_row_strip = QHBoxLayout()
        self.analyze_btn = QPushButton(tr("btn_analyze"))
        self.analyze_btn.setMinimumHeight(36)
        self.analyze_btn.clicked.connect(self._on_analyze)
        btn_row_strip.addWidget(self.analyze_btn, stretch=1)

        self.view3d_btn = QPushButton(tr("btn_view_3d"))
        self.view3d_btn.setEnabled(False)
        self.view3d_btn.setMinimumHeight(36)
        self.view3d_btn.clicked.connect(self._on_view_3d)
        btn_row_strip.addWidget(self.view3d_btn, stretch=0)
        content_layout.addLayout(btn_row_strip)

        # ============================================================
        # 3. 标量结果行（水平一行卡片）
        # ============================================================
        # 上下分隔线
        sep_top = QFrame(); sep_top.setFrameShape(QFrame.HLine)
        sep_top.setStyleSheet("color: #3A4550;")
        content_layout.addWidget(sep_top)

        results_row = QHBoxLayout()
        results_row.setSpacing(12)

        bold = "font-weight:bold; font-size:12pt;"
        title_style = "color: #8B98A5; font-size:9pt;"

        self.ar_label, self.ar_val = self._make_result_pair(tr("aspect_ratio"), bold, title_style)
        results_row.addLayout(self.ar_label)
        results_row.addWidget(self.ar_val)

        results_row.addWidget(self._vsep())

        self.cl_label, self.cl_val = self._make_result_pair(tr("lift_coeff"), bold, title_style)
        results_row.addLayout(self.cl_label)
        results_row.addWidget(self.cl_val)

        results_row.addWidget(self._vsep())

        self.cdi_label, self.cdi_val = self._make_result_pair(tr("drag_coeff_induced"), bold, title_style)
        results_row.addLayout(self.cdi_label)
        results_row.addWidget(self.cdi_val)

        results_row.addWidget(self._vsep())

        self.cdv_label, self.cdv_val = self._make_result_pair(tr("visc_drag_coeff"), bold, title_style)
        results_row.addLayout(self.cdv_label)
        results_row.addWidget(self.cdv_val)

        results_row.addWidget(self._vsep())

        self.cd_label, self.cd_val = self._make_result_pair(tr("total_drag_coeff"), bold, title_style)
        results_row.addLayout(self.cd_label)
        results_row.addWidget(self.cd_val)

        results_row.addWidget(self._vsep())

        self.stall_label, self.stall_val = self._make_result_pair(tr("stall_strips"), bold, title_style)
        results_row.addLayout(self.stall_label)
        results_row.addWidget(self.stall_val)

        results_row.addWidget(self._vsep())

        # 选定 α SpinBox 放在标量行最右
        self.asel_title = QLabel(tr("alpha_selected"))
        self.asel_title.setStyleSheet(title_style)
        self.asel_sb = QDoubleSpinBox()
        self.asel_sb.setRange(-20.0, 30.0); self.asel_sb.setValue(5.0)
        self.asel_sb.setDecimals(2); self.asel_sb.setSuffix("°")
        self.asel_sb.valueChanged.connect(self._on_alpha_selected)
        results_row.addWidget(self.asel_title)
        results_row.addWidget(self.asel_sb)

        results_row.addStretch()
        content_layout.addLayout(results_row)

        sep_bot = QFrame(); sep_bot.setFrameShape(QFrame.HLine)
        sep_bot.setStyleSheet("color: #3A4550;")
        content_layout.addWidget(sep_bot)

        # ============================================================
        # 4. CL-α 图（全宽）
        # ============================================================
        self.fig_cl_alpha = Figure(figsize=(10, 4), dpi=100)
        self.canvas_cl_alpha = FigureCanvasQTAgg(self.fig_cl_alpha)
        self.canvas_cl_alpha.setMinimumHeight(380)
        content_layout.addWidget(self.canvas_cl_alpha)

        # ============================================================
        # 5. 四合一图（全宽）
        # ============================================================
        self.fig_strip = Figure(figsize=(12, 7), dpi=100)
        self.canvas_strip = FigureCanvasQTAgg(self.fig_strip)
        self.canvas_strip.setMinimumHeight(500)
        content_layout.addWidget(self.canvas_strip)

        # 底部弹簧
        content_layout.addStretch()

        scroll.setWidget(content)
        root.addWidget(scroll)

    @staticmethod
    def _make_dspin(lo, hi, val, step, decimals, suffix=""):
        sb = QDoubleSpinBox()
        sb.setRange(lo, hi); sb.setValue(val)
        sb.setSingleStep(step); sb.setDecimals(decimals)
        if suffix: sb.setSuffix(suffix)
        return sb

    @staticmethod
    def _make_result_pair(title_text, val_style, title_style):
        """创建 title+value 的竖直 pair，返回 (vbox_layout, val_label)。"""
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
    # 分析流程（逻辑不动，只改 UI 引用）
    # ============================================================

    def _on_analyze(self):
        from geometry.wing import WingGeometry
        from geometry.airfoil import naca_airfoil
        from solver.strip_theory_solver import StripTheorySolver
        from visualization.plot_wing import plot_CL_alpha

        naca_str = self.naca_edit.text().strip()
        if not naca_str:
            QMessageBox.warning(self, tr("naca_error_title"), tr("naca_error_msg").format("(empty)"))
            return
        try:
            airfoil = naca_airfoil(naca_str)
        except Exception as e:
            QMessageBox.warning(self, tr("naca_error_title"), tr("naca_error_msg").format(str(e)))
            return

        span = self.span_sb.value()
        chord = self.chord_sb.value()
        n_spanwise = self.n_sb.value()
        sweep_deg = self.sweep_sb.value()
        taper_ratio = self.taper_sb.value()
        twist_deg = self.twist_sb.value()

        alpha_min = self.amin_sb.value()
        alpha_max = self.amax_sb.value()
        alpha_step = self.astep_sb.value()
        if alpha_min >= alpha_max:
            return

        Re_ref = self.re_sb.value() * 1e6
        V_inf = self.vinf_sb.value()
        rho = self.rho_sb.value()
        mu = self.mu_sb.value() * 1e-5

        wing = WingGeometry(
            span=span, chord=chord, n_spanwise=n_spanwise,
            sweep_deg=sweep_deg, taper_ratio=taper_ratio, twist_deg=twist_deg,
            airfoil=airfoil,
        )
        solver = StripTheorySolver(wing, Re_ref=Re_ref, rho=rho, mu=mu)

        self.analyze_btn.setText(tr("btn_analyzing"))
        self.analyze_btn.setEnabled(False)

        n_pts = max(int(np.round((alpha_max - alpha_min) / alpha_step)) + 1, 2)
        alphas = np.linspace(alpha_min, alpha_max, n_pts)

        sweep_results = []
        sweep_CL = []
        try:
            for a in alphas:
                r = solver.solve(alpha=float(a), V_inf=V_inf)
                sweep_results.append(r)
                sweep_CL.append(r["CL"])
        finally:
            self.analyze_btn.setText(tr("btn_analyze"))
            self.analyze_btn.setEnabled(True)

        sweep_for_plot = {"alpha": alphas, "CL": np.array(sweep_CL)}
        self._sweep_results = sweep_results
        self._sweep_for_plot = sweep_for_plot
        self._wing_geom = wing
        self._alphas = alphas

        base_fs = getattr(self.window(), 'current_base_pt', 15)
        plot_CL_alpha(
            sweep_for_plot, wing, save_path=None,
            fig=self.fig_cl_alpha, base_fontsize=base_fs,
        )
        self.canvas_cl_alpha.draw()

        self.asel_sb.blockSignals(True)
        self.asel_sb.setRange(alpha_min, alpha_max)
        self.asel_sb.setValue(float(alphas[len(alphas) // 2]))
        self.asel_sb.blockSignals(False)

        self._on_alpha_selected()

        # 启用 3D 查看按钮
        self.view3d_btn.setEnabled(True)

    def _on_view_3d(self):
        if self._sweep_results is None or self._wing_geom is None:
            return

        from visualization.plot_wing_3d import plot_wing_3d

        alpha_sel = self.asel_sb.value()
        alphas = self._alphas
        i = int(np.argmin(np.abs(alphas - alpha_sel)))
        result = self._sweep_results[i]

        try:
            plot_wing_3d(self._wing_geom, result, interactive=True, solid=True)
        except Exception as ex:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(self, tr("3d_error_title"),
                                f"{tr('3d_error_msg')}\n{ex}")

    def _on_alpha_selected(self):
        if self._sweep_results is None or self._wing_geom is None or self._alphas is None:
            return

        from visualization.plot_wing import plot_strip_theory_spanwise

        wing = self._wing_geom
        alpha_sel = self.asel_sb.value()
        i = int(np.argmin(np.abs(self._alphas - alpha_sel)))
        result = self._sweep_results[i]

        base_fs = getattr(self.window(), 'current_base_pt', 15)
        plot_strip_theory_spanwise(
            result, wing, save_path=None,
            fig=self.fig_strip, base_fontsize=base_fs,
        )
        self.canvas_strip.draw()

        AR = wing.aspect_ratio
        CL = result["CL"]
        CDi = result["CDi"]
        CDv = result["CDv"]
        CD = result["CD"]
        n_stall = int(np.sum(result["is_near_stall"]))

        self.ar_val.setText(f"{AR:.2f}")
        self.cl_val.setText(f"{CL:.4f}")
        self.cdi_val.setText(f"{CDi:.5f}")
        self.cdv_val.setText(f"{CDv:.5f}")
        self.cd_val.setText(f"{CD:.5f}")
        self.stall_val.setText(
            f"{n_stall}/{wing.n_spanwise}  OK"
            if n_stall == 0 else
            f"{n_stall}/{wing.n_spanwise}  ⚠"
        )

    # ============================================================
    # 语言切换
    # ============================================================

    def _retranslate(self):
        self.geom_group.setTitle(tr("group_geometry"))
        self.phys_group.setTitle(tr("group_airfoil_physics"))
        self.analysis_group.setTitle(tr("group_analysis"))
        self.analyze_btn.setText(tr("btn_analyze"))
        self.view3d_btn.setText(tr("btn_view_3d"))

        # Form labels（QFormLayout 内的 label）
        self._relabel_form(self.geom_group, [
            (tr("wing_span"), self.span_sb), (tr("wing_chord"), self.chord_sb),
            (tr("wing_panels"), self.n_sb), (tr("wing_sweep"), self.sweep_sb),
            (tr("wing_taper"), self.taper_sb), (tr("wing_twist"), self.twist_sb),
        ])
        self._relabel_form(self.phys_group, [
            (tr("strip_naca"), self.naca_edit), (tr("strip_Re"), self.re_sb),
            (tr("strip_Vinf"), self.vinf_sb), (tr("strip_rho"), self.rho_sb),
            (tr("strip_mu"), self.mu_sb),
        ])
        self._relabel_form(self.analysis_group, [
            (tr("alpha_min"), self.amin_sb), (tr("alpha_max"), self.amax_sb),
            (tr("alpha_step"), self.astep_sb),
        ])

        # 标量行标题（直接更新 QLabel 文本）
        self._update_pair_title(self.ar_label, tr("aspect_ratio"))
        self._update_pair_title(self.cl_label, tr("lift_coeff"))
        self._update_pair_title(self.cdi_label, tr("drag_coeff_induced"))
        self._update_pair_title(self.cdv_label, tr("visc_drag_coeff"))
        self._update_pair_title(self.cd_label, tr("total_drag_coeff"))
        self._update_pair_title(self.stall_label, tr("stall_strips"))
        self.asel_title.setText(tr("alpha_selected"))

    @staticmethod
    def _relabel_form(group_box, pairs):
        layout = group_box.layout()
        for text, field_widget in pairs:
            label = layout.labelForField(field_widget)
            if label is not None:
                label.setText(text)

    @staticmethod
    def _update_pair_title(pair_layout, text):
        """更新 _make_result_pair 创建的 VBox 中标题 QLabel 的文本。"""
        if pair_layout.count() > 0:
            title_item = pair_layout.itemAt(0)
            if title_item and title_item.widget():
                title_item.widget().setText(text)
