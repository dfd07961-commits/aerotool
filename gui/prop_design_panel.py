"""
螺旋桨最优设计器面板 (Propeller Designer Panel)
================================================
给定 D/B/RPM/V/翼型 → 自动搜索最优弦长+轮毂比 → 设计最优扭转分布。

严格遵守：
  - GUI 不做任何气动计算（auto_design + BEMT 扫掠是用户请求的新分析）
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
    QDoubleSpinBox, QSpinBox, QComboBox,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QMessageBox, QApplication, QFileDialog,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from gui.lang import tr


class PropDesignPanel(QWidget):
    """螺旋桨最优设计器面板（自动搜索弦长+轮毂比）。"""

    def __init__(self):
        super().__init__()
        self._prop = None           # PropellerGeometry（最优设计）
        self._design_result = None  # dict
        self._candidates = []       # list[dict] — 所有候选摘要
        self._sweep = None          # BEMT 扫掠验证
        self._airfoil = None
        self._rho = 1.225
        self._mu = 1.789e-5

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
        # 1. 参数区（水平两栏）
        # ============================================================
        params_row = QHBoxLayout()
        params_row.setSpacing(8)

        # ---- 左栏：设计约束 ----
        left_group = QGroupBox(tr("group_design_blade"))
        left_form = QFormLayout(left_group)

        self.d_sb = self._dspin(0.1, 5, 0.5, 0.05, 2, " m")
        left_form.addRow(tr("design_diameter"), self.d_sb)

        self.blades_sb = QSpinBox()
        self.blades_sb.setRange(1, 8); self.blades_sb.setValue(2)
        left_form.addRow(tr("design_blades"), self.blades_sb)

        self.rpm_sb = QDoubleSpinBox()
        self.rpm_sb.setRange(100, 50000); self.rpm_sb.setValue(6000)
        self.rpm_sb.setSingleStep(100); self.rpm_sb.setDecimals(0)
        left_form.addRow(tr("design_rpm"), self.rpm_sb)

        self.v_sb = self._dspin(0, 500, 0.0, 1, 1, " m/s")
        left_form.addRow(tr("design_v"), self.v_sb)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems([tr("design_mode_eff"), tr("design_mode_thrust")])
        left_form.addRow(tr("design_mode"), self.mode_combo)

        self.nelem_sb = QSpinBox()
        self.nelem_sb.setRange(5, 100); self.nelem_sb.setValue(20)
        left_form.addRow(tr("prop_n_elements"), self.nelem_sb)

        left_form.setVerticalSpacing(4)
        left_form.setContentsMargins(8, 8, 8, 8)
        params_row.addWidget(left_group, stretch=1)

        # ---- 右栏：翼型 + 物理 ----
        right_group = QGroupBox(tr("group_prop_airfoil"))
        right_form = QFormLayout(right_group)

        self.naca_edit = QLineEdit("0012")
        right_form.addRow(tr("prop_naca"), self.naca_edit)

        self.rho_sb = self._dspin(0.1, 2.0, 1.225, 0.001, 4, " kg/m³")
        right_form.addRow(tr("strip_rho"), self.rho_sb)

        self.mu_sb = self._dspin(0.5, 5.0, 1.789, 0.1, 3)
        right_form.addRow(tr("strip_mu"), self.mu_sb)

        self.hole_dia_sb = self._dspin(0, 20, 5.0, 0.5, 1, " mm")
        right_form.addRow(tr("design_hole_dia"), self.hole_dia_sb)

        right_form.setVerticalSpacing(4)
        right_form.setContentsMargins(8, 8, 8, 8)
        params_row.addWidget(right_group, stretch=1)

        content_layout.addLayout(params_row)

        # ============================================================
        # 2. 按钮行：[自动设计] [3D 预览] [导出 STL]
        # ============================================================
        btn_row = QHBoxLayout()
        self.design_btn = QPushButton(tr("btn_auto_design"))
        self.design_btn.setMinimumHeight(36)
        self.design_btn.clicked.connect(self._on_design)
        btn_row.addWidget(self.design_btn, stretch=2)

        self.view3d_btn = QPushButton(tr("btn_view_3d_prop"))
        self.view3d_btn.setMinimumHeight(36)
        self.view3d_btn.setEnabled(False)
        self.view3d_btn.clicked.connect(self._on_view_3d)
        btn_row.addWidget(self.view3d_btn, stretch=1)

        self.stl_btn = QPushButton(tr("btn_export_stl"))
        self.stl_btn.setMinimumHeight(36)
        self.stl_btn.setEnabled(False)
        self.stl_btn.clicked.connect(self._on_export_stl)
        btn_row.addWidget(self.stl_btn, stretch=1)
        content_layout.addLayout(btn_row)

        # ============================================================
        # 3. 标量结果行
        # ============================================================
        sep_top = QFrame(); sep_top.setFrameShape(QFrame.HLine)
        sep_top.setStyleSheet("color: #3A4550;")
        content_layout.addWidget(sep_top)

        results_row = QHBoxLayout()
        results_row.setSpacing(8)

        bold = "font-weight:bold; font-size:12pt;"
        title_style = "color: #8B98A5; font-size:9pt;"

        pairs = [
            (tr("prop_thrust"), "t"),
            (tr("prop_torque"), "q"),
            (tr("prop_power"), "p"),
            (tr("prop_eta"), "eta"),
            (tr("design_fm"), "fm"),
            (tr("design_tip_mach"), "mtip"),
            (tr("design_best_chord_root"), "cr"),
            (tr("design_best_chord_tip"), "ct"),
            (tr("design_best_hub_frac"), "hf"),
        ]
        self._scalar_labels = {}
        for label_text, key in pairs:
            title_lbl = QLabel(label_text)
            title_lbl.setStyleSheet(title_style)
            val_lbl = QLabel("—")
            val_lbl.setStyleSheet(bold)
            pair = QVBoxLayout()
            pair.setSpacing(1)
            pair.addWidget(title_lbl)
            pair.addWidget(val_lbl)
            self._scalar_labels[key] = (pair, val_lbl)
            results_row.addLayout(pair)
            results_row.addWidget(self._vsep())

        results_row.addStretch()
        content_layout.addLayout(results_row)

        sep_bot = QFrame(); sep_bot.setFrameShape(QFrame.HLine)
        sep_bot.setStyleSheet("color: #3A4550;")
        content_layout.addWidget(sep_bot)

        # ============================================================
        # 4. 设计桨距分布图 β(r) + α_opt(r)
        # ============================================================
        self.fig_design = Figure(figsize=(8, 4), dpi=100)
        self.canvas_design = FigureCanvasQTAgg(self.fig_design)
        self.canvas_design.setMinimumHeight(350)
        content_layout.addWidget(self.canvas_design)

        # ============================================================
        # 5. 性能验证曲线 CT/CP/η vs J
        # ============================================================
        self.fig_perf = Figure(figsize=(10, 4), dpi=100)
        self.canvas_perf = FigureCanvasQTAgg(self.fig_perf)
        self.canvas_perf.setMinimumHeight(380)
        content_layout.addWidget(self.canvas_perf)

        # ============================================================
        # 6. 搜索结果表格
        # ============================================================
        self.table = QTableWidget(0, 10)
        self.table.setMinimumHeight(200)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        content_layout.addWidget(self.table)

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
    def _vsep():
        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setStyleSheet("color: #3A4550;")
        return sep

    # ============================================================
    # 分析流程
    # ============================================================

    def _on_design(self):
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

        D = self.d_sb.value()
        B = self.blades_sb.value()
        rpm = self.rpm_sb.value()
        V_design = self.v_sb.value()
        n_elements = self.nelem_sb.value()
        rho = self.rho_sb.value()
        mu = self.mu_sb.value() * 1e-5

        mode_idx = self.mode_combo.currentIndex()
        mode = "max_efficiency" if mode_idx == 0 else "max_thrust"

        self._rho = rho
        self._mu = mu

        self.design_btn.setText(tr("btn_auto_designing"))
        self.design_btn.setEnabled(False)
        QApplication.processEvents()

        try:
            from analysis.prop_optimizer import auto_design
            best_prop, best_result, all_candidates = auto_design(
                airfoil=af, D=D, B=B, rpm=rpm, V=V_design, mode=mode,
                n_elements=n_elements, rho=rho, mu=mu,
            )

            self._prop = best_prop
            self._design_result = best_result
            self._candidates = all_candidates
            self._airfoil = af

            base_fs = getattr(self.window(), 'current_base_pt', 14)

            # 画桨距分布图
            self._plot_design(base_fs)

            # 标量行
            self._update_scalars(best_result, best_prop)

            # BEMT 扫掠验证
            from solver.bemt_solver import BEMTSolver
            V_max = max(V_design * 2, 60)
            solver_verify = BEMTSolver(best_prop, rho=rho, mu=mu,
                                       nf_model_size="large")
            sweep = solver_verify.sweep_advance_ratio(
                V_list=np.linspace(0, V_max, 20).tolist(), rpm=rpm,
            )
            self._sweep = sweep

            from visualization.plot_propeller import plot_performance_curves
            plot_performance_curves(sweep, save_path=None,
                                    fig=self.fig_perf, base_fontsize=base_fs)
            self.canvas_perf.draw()

            # 搜索表格
            self._fill_table()

            # enable 3D 预览 + STL
            self.view3d_btn.setEnabled(True)
            self.stl_btn.setEnabled(True)

        except Exception as e:
            QMessageBox.critical(self, tr("session_error"), str(e))
        finally:
            self.design_btn.setText(tr("btn_auto_design"))
            self.design_btn.setEnabled(True)

    # ============================================================
    # 桨距分布图
    # ============================================================

    def _plot_design(self, base_fs=14):
        self.fig_design.clear()
        ax1 = self.fig_design.add_subplot(111)

        elements = self._prop.elements
        r = np.array([e.r_center for e in elements])
        beta = np.degrees([e.pitch_rad for e in elements])

        label_fs = max(base_fs - 1, 8)
        ax1.plot(r, beta, 'b-o', markersize=6, linewidth=1.5,
                 label=tr("design_beta"))
        ax1.set_xlabel(tr("design_radius_label"), fontsize=label_fs)
        ax1.set_ylabel(tr("design_beta_label"), fontsize=label_fs)
        ax1.set_title(tr("design_pitch_title"), fontsize=base_fs)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='upper right', fontsize=max(base_fs - 2, 7))

        dr = self._design_result
        if "design_alpha_opt" in dr:
            alpha_opt = dr["design_alpha_opt"]
            ax2 = ax1.twinx()
            ax2.plot(r, alpha_opt, 'r--s', markersize=5, linewidth=1.2,
                     label=tr("design_alpha_opt_label"))
            ax2.set_ylabel(tr("design_alpha_opt_ylabel"), fontsize=label_fs,
                           color='r')
            ax2.legend(loc='lower right', fontsize=max(base_fs - 2, 7))
            ax2.tick_params(axis='y', colors='r')

        self.fig_design.tight_layout()
        self.canvas_design.draw()

    # ============================================================
    # 标量行
    # ============================================================

    def _update_scalars(self, dr, prop):
        self._scalar_labels["t"][1].setText(f"{dr['Thrust_N']:.1f} N")
        self._scalar_labels["q"][1].setText(f"{dr['Torque_Nm']:.2f} N·m")
        self._scalar_labels["p"][1].setText(f"{dr['Power_W']:.1f} W")
        self._scalar_labels["eta"][1].setText(f"{dr['efficiency']*100:.1f}%")
        self._scalar_labels["fm"][1].setText(f"{dr.get('FM', 0):.3f}")
        self._scalar_labels["mtip"][1].setText(f"{dr.get('tip_mach', 0):.2f}")
        self._scalar_labels["cr"][1].setText(f"{prop.chord_root:.4f} m")
        self._scalar_labels["ct"][1].setText(f"{prop.chord_tip:.4f} m")
        self._scalar_labels["hf"][1].setText(f"{prop.hub_radius/prop.radius:.2f}")

    # ============================================================
    # 搜索结果表格
    # ============================================================

    def _fill_table(self):
        candidates = self._candidates
        self.table.setSortingEnabled(False)
        self.table.clear()

        headers = [
            tr("opt_rank"), tr("opt_chord_root"), tr("opt_chord_tip"),
            tr("opt_hub_frac"), tr("opt_thrust"), tr("opt_power"),
            tr("opt_eta"), tr("opt_tip_mach"), tr("opt_score"),
            tr("opt_feasible"),
        ]
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(candidates))

        bold_font = QFont()
        bold_font.setBold(True)

        for row, c in enumerate(candidates):
            if c["feasible"]:
                bg = QColor("#1A3540")
                score_str = f"{c['score']:.3f}"
                eta_str = f"{c['efficiency']*100:.1f}%"
                if c.get("FM", 0) > 0 and c["efficiency"] < 0.01:
                    eta_str = f"{c['FM']:.3f}"
                ok_str = "✓"
            else:
                bg = QColor("#3A1A1A")
                score_str = "FAIL"
                eta_str = "—"
                ok_str = "✗"

            items = [
                (str(row+1), row+1),
                (f"{c['chord_root']:.4f}", c['chord_root']),
                (f"{c['chord_tip']:.4f}", c['chord_tip']),
                (f"{c['hub_radius_frac']:.2f}", c['hub_radius_frac']),
                (f"{c['Thrust_N']:.1f}", c['Thrust_N']),
                (f"{c['Power_W']:.1f}", c['Power_W']),
                (eta_str, c['score']),
                (f"{c['tip_mach']:.2f}", c['tip_mach']),
                (score_str, c['score']),
                (ok_str, 1 if c['feasible'] else 0),
            ]
            for col, (text, sort_val) in enumerate(items):
                it = QTableWidgetItem(text)
                it.setData(Qt.UserRole, row)
                it.setData(Qt.EditRole, sort_val)
                it.setBackground(bg)
                if row == 0:
                    it.setFont(bold_font)
                self.table.setItem(row, col, it)

        self.table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeToContents)
        for c in range(1, len(headers)):
            self.table.horizontalHeader().setSectionResizeMode(
                c, QHeaderView.Stretch)
        self.table.setSortingEnabled(True)

    # ============================================================
    # 3D 预览
    # ============================================================

    def _on_view_3d(self):
        if self._prop is None:
            return
        try:
            import pyvista as pv
            from visualization.export_stl import build_propeller_mesh

            hole_r = self.hole_dia_sb.value() / 2 / 1000  # mm → m radius
            mesh = build_propeller_mesh(self._prop, hole_radius=hole_r)
            pv_mesh = pv.wrap(mesh)

            plotter = pv.Plotter()
            plotter.add_mesh(pv_mesh, color='silver', show_edges=False,
                             smooth_shading=True)
            plotter.add_text(
                f"D={self._prop.diameter:.2f}m  B={self._prop.n_blades}  "
                f"pitch={self._prop.pitch_root_deg:.0f}/{self._prop.pitch_tip_deg:.0f}°",
                font_size=10,
            )
            plotter.show_axes()
            plotter.show()
        except Exception as ex:
            QMessageBox.warning(self, tr("3d_error_title"),
                                f"{tr('3d_error_msg')}\n{ex}")

    # ============================================================
    # STL 导出
    # ============================================================

    def _on_export_stl(self):
        if self._prop is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("export_stl_title"), "propeller.stl", "STL (*.stl)",
        )
        if not path:
            return
        try:
            from visualization.export_stl import export_propeller_stl
            hole_r = self.hole_dia_sb.value() / 2 / 1000  # mm → m radius
            export_propeller_stl(self._prop, save_path=path, hole_radius=hole_r)
            QMessageBox.information(
                self, tr("export_stl_ok_title"),
                tr("export_stl_ok_msg").format(path),
            )
        except Exception as e:
            QMessageBox.warning(self, tr("export_stl_err_title"), str(e))

    # ============================================================
    # 语言切换
    # ============================================================

    def _retranslate(self):
        self.design_btn.setText(tr("btn_auto_design"))
        self.view3d_btn.setText(tr("btn_view_3d_prop"))
        self.stl_btn.setText(tr("btn_export_stl"))

        idx = self.mode_combo.currentIndex()
        self.mode_combo.blockSignals(True)
        self.mode_combo.clear()
        self.mode_combo.addItems([tr("design_mode_eff"), tr("design_mode_thrust")])
        self.mode_combo.setCurrentIndex(idx)
        self.mode_combo.blockSignals(False)

        for parent in self.findChildren(QGroupBox):
            layout = parent.layout()
            if layout is None:
                continue
            for i in range(layout.rowCount()):
                field_item = layout.itemAt(i, QFormLayout.FieldRole)
                if field_item is None:
                    continue
                w = field_item.widget()
                if w is None:
                    continue
                label_item = layout.itemAt(i, QFormLayout.LabelRole)
                if label_item is None:
                    continue
                label = label_item.widget()
                if label is None:
                    continue
                if w is self.d_sb:
                    label.setText(tr("design_diameter"))
                elif w is self.blades_sb:
                    label.setText(tr("design_blades"))
                elif w is self.rpm_sb:
                    label.setText(tr("design_rpm"))
                elif w is self.v_sb:
                    label.setText(tr("design_v"))
                elif w is self.mode_combo:
                    label.setText(tr("design_mode"))
                elif w is self.nelem_sb:
                    label.setText(tr("prop_n_elements"))
                elif w is self.naca_edit:
                    label.setText(tr("prop_naca"))
                elif w is self.rho_sb:
                    label.setText(tr("strip_rho"))
                elif w is self.mu_sb:
                    label.setText(tr("strip_mu"))
                elif w is self.hole_dia_sb:
                    label.setText(tr("design_hole_dia"))

        # 更新标量行标题
        key_map = {
            "t": tr("prop_thrust"), "q": tr("prop_torque"),
            "p": tr("prop_power"), "eta": tr("prop_eta"),
            "fm": tr("design_fm"), "mtip": tr("design_tip_mach"),
            "cr": tr("design_best_chord_root"),
            "ct": tr("design_best_chord_tip"),
            "hf": tr("design_best_hub_frac"),
        }
        for key, (pair_layout, _) in self._scalar_labels.items():
            if key in key_map and pair_layout.count() > 0:
                title_item = pair_layout.itemAt(0)
                if title_item and title_item.widget():
                    title_item.widget().setText(key_map[key])
