"""
VLM 机翼分析面板
================
接入主窗口的 Wing VLM tab：几何参数输入 → 迎角扫掠 → 两张图 + 标量结果。

严格遵守：
  - GUI 不做任何气动计算，所有物理公式只在 solver 层
  - 用户可见文本全走 tr(key)
  - 选定迎角变化时从已有扫掠结果切片，不重新 solve()
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QFormLayout,
    QLabel, QPushButton,
    QDoubleSpinBox, QSpinBox,
)
from PySide6.QtCore import Qt

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from gui.lang import tr


class WingVLMPanel(QWidget):
    """VLM 机翼分析面板 —— 输入几何参数，查看 CL-α 和展向升力分布。"""

    def __init__(self):
        super().__init__()
        self._sweep_result = None   # VLMSolver.solve(alpha=array) 的返回
        self._wing_geom = None      # WingGeometry 实例

        self._build_ui()

    # ============================================================
    # UI 构建
    # ============================================================

    def _build_ui(self):
        root = QVBoxLayout(self)

        # ---- 上区：参数 + 结果（三栏网格）----
        upper = QGridLayout()
        upper.setColumnStretch(0, 1)
        upper.setColumnStretch(1, 1)
        upper.setColumnStretch(2, 1)

        # 左栏：几何参数
        self.geom_group = QGroupBox(tr("group_geometry"))
        geom_form = QFormLayout(self.geom_group)

        self.span_sb = QDoubleSpinBox()
        self.span_sb.setRange(0.5, 100.0); self.span_sb.setValue(10.0)
        self.span_sb.setSingleStep(0.5); self.span_sb.setDecimals(1)
        self.span_sb.setSuffix(" m")
        geom_form.addRow(tr("wing_span"), self.span_sb)

        self.chord_sb = QDoubleSpinBox()
        self.chord_sb.setRange(0.05, 20.0); self.chord_sb.setValue(1.0)
        self.chord_sb.setSingleStep(0.1); self.chord_sb.setDecimals(3)
        self.chord_sb.setSuffix(" m")
        geom_form.addRow(tr("wing_chord"), self.chord_sb)

        self.n_sb = QSpinBox()
        self.n_sb.setRange(4, 200); self.n_sb.setValue(20)
        geom_form.addRow(tr("wing_panels"), self.n_sb)

        self.sweep_sb = QDoubleSpinBox()
        self.sweep_sb.setRange(-45.0, 45.0); self.sweep_sb.setValue(0.0)
        self.sweep_sb.setDecimals(1); self.sweep_sb.setSuffix("°")
        geom_form.addRow(tr("wing_sweep"), self.sweep_sb)

        self.taper_sb = QDoubleSpinBox()
        self.taper_sb.setRange(0.1, 1.0); self.taper_sb.setValue(1.0)
        self.taper_sb.setSingleStep(0.05); self.taper_sb.setDecimals(2)
        geom_form.addRow(tr("wing_taper"), self.taper_sb)

        self.twist_sb = QDoubleSpinBox()
        self.twist_sb.setRange(-15.0, 15.0); self.twist_sb.setValue(0.0)
        self.twist_sb.setDecimals(1); self.twist_sb.setSuffix("°")
        geom_form.addRow(tr("wing_twist"), self.twist_sb)

        upper.addWidget(self.geom_group, 0, 0)

        # 中栏：分析参数
        self.analysis_group = QGroupBox(tr("group_analysis"))
        anal_form = QFormLayout(self.analysis_group)

        self.amin_sb = QDoubleSpinBox()
        self.amin_sb.setRange(-20.0, 20.0); self.amin_sb.setValue(-2.0)
        self.amin_sb.setDecimals(1); self.amin_sb.setSuffix("°")
        anal_form.addRow(tr("alpha_min"), self.amin_sb)

        self.amax_sb = QDoubleSpinBox()
        self.amax_sb.setRange(-10.0, 30.0); self.amax_sb.setValue(12.0)
        self.amax_sb.setDecimals(1); self.amax_sb.setSuffix("°")
        anal_form.addRow(tr("alpha_max"), self.amax_sb)

        self.astep_sb = QDoubleSpinBox()
        self.astep_sb.setRange(0.1, 5.0); self.astep_sb.setValue(1.0)
        self.astep_sb.setDecimals(2); self.astep_sb.setSuffix("°")
        anal_form.addRow(tr("alpha_step"), self.astep_sb)

        self.asel_sb = QDoubleSpinBox()
        self.asel_sb.setRange(-20.0, 30.0); self.asel_sb.setValue(5.0)
        self.asel_sb.setDecimals(2); self.asel_sb.setSuffix("°")
        self.asel_sb.valueChanged.connect(self._on_alpha_selected)
        anal_form.addRow(tr("alpha_selected"), self.asel_sb)

        upper.addWidget(self.analysis_group, 0, 1)

        # 右栏：标量结果
        self.results_group = QGroupBox(tr("group_results"))
        res_form = QFormLayout(self.results_group)

        self.ar_label = QLabel("—")
        self.ar_label.setStyleSheet("font-weight:bold; font-size:13pt;")
        res_form.addRow(tr("aspect_ratio"), self.ar_label)

        self.cl_label = QLabel("—")
        self.cl_label.setStyleSheet("font-weight:bold; font-size:13pt;")
        res_form.addRow(tr("lift_coeff"), self.cl_label)

        self.cdi_label = QLabel("—")
        self.cdi_label.setStyleSheet("font-weight:bold; font-size:13pt;")
        res_form.addRow(tr("drag_coeff_induced"), self.cdi_label)

        self.e_label = QLabel("—")
        self.e_label.setStyleSheet("font-weight:bold; font-size:13pt;")
        res_form.addRow(tr("oswald_efficiency"), self.e_label)

        # 3D 查看按钮（结果区底部）
        self.view3d_btn = QPushButton(tr("btn_view_3d"))
        self.view3d_btn.setEnabled(False)
        self.view3d_btn.clicked.connect(self._on_view_3d)

        upper.addWidget(self.results_group, 0, 2, 2, 1)  # rowspan=2
        upper.addWidget(self.view3d_btn, 2, 2)  # 结果区下方

        # 分析按钮（跨左+中两栏）
        self.analyze_btn = QPushButton(tr("btn_analyze"))
        self.analyze_btn.setMinimumHeight(36)
        self.analyze_btn.clicked.connect(self._on_analyze)
        upper.addWidget(self.analyze_btn, 1, 0, 1, 2)  # col_span=2

        root.addLayout(upper, stretch=0)

        # ---- 下区：两张图 ----
        figs_layout = QHBoxLayout()

        # 左图：CL-α
        self.fig_cl_alpha = Figure(figsize=(6, 4.5), dpi=100)
        self.canvas_cl_alpha = FigureCanvasQTAgg(self.fig_cl_alpha)
        self.canvas_cl_alpha.setMinimumSize(400, 300)
        figs_layout.addWidget(self.canvas_cl_alpha, stretch=1)

        # 右图：展向 Cl(y)
        self.fig_spanwise = Figure(figsize=(6, 4.5), dpi=100)
        self.canvas_spanwise = FigureCanvasQTAgg(self.fig_spanwise)
        self.canvas_spanwise.setMinimumSize(400, 300)
        figs_layout.addWidget(self.canvas_spanwise, stretch=1)

        root.addLayout(figs_layout, stretch=1)

    # ============================================================
    # 分析流程
    # ============================================================

    def _on_analyze(self):
        """点击 [分析] 按钮：构建几何 → VLM 扫掠 → 画左图 → 选默认迎角 → 更新右图+标量。"""
        from geometry.wing import WingGeometry
        from solver.vlm_solver import VLMSolver, oswald_efficiency
        from visualization.plot_wing import plot_CL_alpha, plot_spanwise_lift

        # 1. 读取几何参数
        span = self.span_sb.value()
        chord = self.chord_sb.value()
        n_spanwise = self.n_sb.value()
        sweep_deg = self.sweep_sb.value()
        taper_ratio = self.taper_sb.value()
        twist_deg = self.twist_sb.value()

        # 2. 读取分析参数
        alpha_min = self.amin_sb.value()
        alpha_max = self.amax_sb.value()
        alpha_step = self.astep_sb.value()

        if alpha_min >= alpha_max:
            return

        # 3. 构造 WingGeometry（参数名与 dataclass 字段完全一致）
        wing = WingGeometry(
            span=span, chord=chord, n_spanwise=n_spanwise,
            sweep_deg=sweep_deg, taper_ratio=taper_ratio, twist_deg=twist_deg,
        )

        # 4. VLM 扫掠（一次 solve，避免浮点 np.arange 端点漂移，用 linspace）
        n_pts = max(int(np.round((alpha_max - alpha_min) / alpha_step)) + 1, 2)
        alphas = np.linspace(alpha_min, alpha_max, n_pts)
        solver = VLMSolver(wing)
        sweep_result = solver.solve(alpha=alphas)

        self._sweep_result = sweep_result
        self._wing_geom = wing

        # 5. 画左图 CL-α
        base_fs = getattr(self.window(), 'current_base_pt', 15)
        plot_CL_alpha(
            sweep_result, wing, save_path=None,
            fig=self.fig_cl_alpha, base_fontsize=base_fs,
        )
        self.canvas_cl_alpha.draw()

        # 6. 设置"选定 α"范围并默认选中中间值
        self.asel_sb.blockSignals(True)
        self.asel_sb.setRange(alpha_min, alpha_max)
        mid_alpha = float(alphas[len(alphas) // 2])
        self.asel_sb.setValue(mid_alpha)
        self.asel_sb.blockSignals(False)

        # 7. 触发一次迎角选定 → 更新右图 + 标量
        self._on_alpha_selected()

        # 8. 启用 3D 查看按钮
        self.view3d_btn.setEnabled(True)

    def _on_alpha_selected(self):
        """选定 α 变化：从扫掠结果切片 → 画右图 + 更新标量。不重新 solve。"""
        if self._sweep_result is None or self._wing_geom is None:
            return

        from solver.vlm_solver import oswald_efficiency
        from visualization.plot_wing import plot_spanwise_lift

        sweep = self._sweep_result
        wing = self._wing_geom
        alpha_sel = self.asel_sb.value()

        # 找最近的索引
        i = int(np.argmin(np.abs(sweep["alpha"] - alpha_sel)))

        # 从扫掠结果切片构造单点 dict（不做任何气动计算）
        single = {
            "y_positions": sweep["y_positions"],
            "Cl_local":    sweep["Cl_local"][i],
            "CL":          float(sweep["CL"][i]),
            "CDi":         float(sweep["CDi"][i]),
            "alpha":       float(sweep["alpha"][i]),
        }

        # 画右图
        base_fs = getattr(self.window(), 'current_base_pt', 15)
        plot_spanwise_lift(
            single, wing, save_path=None,
            fig=self.fig_spanwise, base_fontsize=base_fs,
        )
        self.canvas_spanwise.draw()

        # 更新标量结果
        AR = wing.aspect_ratio
        CL = single["CL"]
        CDi = single["CDi"]
        e = oswald_efficiency(CL, CDi, AR)

        self.ar_label.setText(f"{AR:.2f}")
        self.cl_label.setText(f"{CL:.4f}")
        self.cdi_label.setText(f"{CDi:.5f}")
        self.e_label.setText(f"{e:.3f}")

    # ============================================================
    # 3D 查看
    # ============================================================

    def _on_view_3d(self):
        if self._sweep_result is None or self._wing_geom is None:
            return

        from visualization.plot_wing_3d import plot_wing_3d

        sweep = self._sweep_result
        alpha_sel = self.asel_sb.value()
        i = int(np.argmin(np.abs(sweep["alpha"] - alpha_sel)))

        single = {
            "y_positions": sweep["y_positions"],
            "Cl_local":    sweep["Cl_local"][i],
            "Gamma":       sweep["Gamma"][i],
            "CL":          float(sweep["CL"][i]),
            "alpha":       float(sweep["alpha"][i]),
        }

        try:
            plot_wing_3d(self._wing_geom, single, interactive=True, solid=False)
        except Exception as ex:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(self, tr("3d_error_title"),
                                f"{tr('3d_error_msg')}\n{ex}")

    # ============================================================
    # 语言切换
    # ============================================================

    def _retranslate(self):
        """重新设置所有用户可见文本（语言切换时 MainWindow 调用）。"""
        self.geom_group.setTitle(tr("group_geometry"))
        self.analysis_group.setTitle(tr("group_analysis"))
        self.results_group.setTitle(tr("group_results"))
        self.analyze_btn.setText(tr("btn_analyze"))
        self.view3d_btn.setText(tr("btn_view_3d"))
        # SpinBox form labels 由 QFormLayout 管理，重建 form 或遍历修改
        self._relabel_form(self.geom_group, [
            (tr("wing_span"),    self.span_sb),
            (tr("wing_chord"),   self.chord_sb),
            (tr("wing_panels"),  self.n_sb),
            (tr("wing_sweep"),   self.sweep_sb),
            (tr("wing_taper"),   self.taper_sb),
            (tr("wing_twist"),   self.twist_sb),
        ])
        self._relabel_form(self.analysis_group, [
            (tr("alpha_min"),      self.amin_sb),
            (tr("alpha_max"),      self.amax_sb),
            (tr("alpha_step"),     self.astep_sb),
            (tr("alpha_selected"), self.asel_sb),
        ])
        self._relabel_form(self.results_group, [
            (tr("aspect_ratio"),        self.ar_label),
            (tr("lift_coeff"),          self.cl_label),
            (tr("drag_coeff_induced"),  self.cdi_label),
            (tr("oswald_efficiency"),   self.e_label),
        ])

    @staticmethod
    def _relabel_form(group_box: QGroupBox, pairs: list):
        """替换 QFormLayout 中给定 widget 的 label 文本。"""
        layout = group_box.layout()
        for text, field_widget in pairs:
            label = layout.labelForField(field_widget)
            if label is not None:
                label.setText(text)
