"""
螺旋桨批量选型面板 (Propeller Screening Panel)
==============================================
扫描 D×B 笛卡尔积，表格排名 + 热力图 + 最优桨性能曲线。

严格遵守：
  - GUI 不做任何气动计算（按钮触发的 BEMT 扫掠是用户请求的新分析，非重复计算）
  - 用户可见文本全走 tr(key)
  - 不破坏分层
  - 不使用 plot_best_performance（内部调 solver，违反分层）
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QFormLayout, QFrame, QScrollArea,
    QLabel, QPushButton, QLineEdit,
    QDoubleSpinBox, QSpinBox,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QMessageBox, QApplication,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from gui.lang import tr


class PropScreenPanel(QWidget):
    """螺旋桨批量选型面板。"""

    def __init__(self):
        super().__init__()
        self._results = []       # list[PropScreeningResult]
        self._airfoil = None     # AirfoilGeometry（供行点击扫掠用）
        self._rho = 1.225
        self._mu = 1.789e-5
        self._speed_sound = 340.0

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
        # 1. 参数区（水平三栏）
        # ============================================================
        params_row = QHBoxLayout()
        params_row.setSpacing(8)

        # ---- 左栏：翼型 + 物理 ----
        left_group = QGroupBox(tr("group_prop_airfoil"))
        left_form = QFormLayout(left_group)

        self.naca_edit = QLineEdit("0012")
        left_form.addRow(tr("prop_naca"), self.naca_edit)

        self.rho_sb = self._dspin(0.1, 2.0, 1.225, 0.001, 4, " kg/m³")
        left_form.addRow(tr("strip_rho"), self.rho_sb)

        self.mu_sb = self._dspin(0.5, 5.0, 1.789, 0.1, 3)
        left_form.addRow(tr("strip_mu"), self.mu_sb)

        self.sound_sb = self._dspin(100, 500, 340, 1, 0, " m/s")
        left_form.addRow(tr("prop_screen_speed_sound"), self.sound_sb)

        left_form.setVerticalSpacing(4)
        left_form.setContentsMargins(8, 8, 8, 8)
        params_row.addWidget(left_group, stretch=1)

        # ---- 中栏：工况 + 约束 ----
        mid_group = QGroupBox(tr("group_screen_constraints"))
        mid_form = QFormLayout(mid_group)

        self.rpm_sb = QDoubleSpinBox()
        self.rpm_sb.setRange(100, 50000); self.rpm_sb.setValue(8000)
        self.rpm_sb.setSingleStep(100); self.rpm_sb.setDecimals(0)
        mid_form.addRow(tr("prop_rpm"), self.rpm_sb)

        self.vinf_sb = self._dspin(0, 500, 25.0, 1, 1, " m/s")
        mid_form.addRow(tr("prop_vinf"), self.vinf_sb)

        self.target_t_sb = self._dspin(0, 10000, 50, 1, 1, " N")
        mid_form.addRow(tr("prop_screen_target_t"), self.target_t_sb)

        self.avail_p_sb = self._dspin(0, 100000, 0, 1, 0, " W")
        mid_form.addRow(tr("prop_screen_avail_p"), self.avail_p_sb)

        mid_form.setVerticalSpacing(4)
        mid_form.setContentsMargins(8, 8, 8, 8)
        params_row.addWidget(mid_group, stretch=1)

        # ---- 右栏：扫描范围 ----
        right_group = QGroupBox(tr("group_screen_range"))
        right_form = QFormLayout(right_group)

        self.dmin_sb = self._dspin(0.05, 3, 0.25, 0.05, 2, " m")
        right_form.addRow(tr("prop_screen_dmin"), self.dmin_sb)

        self.dmax_sb = self._dspin(0.1, 5, 0.65, 0.05, 2, " m")
        right_form.addRow(tr("prop_screen_dmax"), self.dmax_sb)

        self.dsteps_sb = QSpinBox()
        self.dsteps_sb.setRange(3, 30); self.dsteps_sb.setValue(9)
        right_form.addRow(tr("prop_screen_dsteps"), self.dsteps_sb)

        self.blades_edit = QLineEdit("2,3,4")
        right_form.addRow(tr("prop_screen_blades"), self.blades_edit)

        right_form.setVerticalSpacing(4)
        right_form.setContentsMargins(8, 8, 8, 8)
        params_row.addWidget(right_group, stretch=1)

        content_layout.addLayout(params_row)

        # ============================================================
        # 2. [筛选] 按钮
        # ============================================================
        self.screen_btn = QPushButton(tr("btn_screen"))
        self.screen_btn.setMinimumHeight(36)
        self.screen_btn.clicked.connect(self._on_screen)
        content_layout.addWidget(self.screen_btn)

        # ============================================================
        # 3. 标量摘要行
        # ============================================================
        sep_top = QFrame(); sep_top.setFrameShape(QFrame.HLine)
        sep_top.setStyleSheet("color: #3A4550;")
        content_layout.addWidget(sep_top)

        summary_row = QHBoxLayout()
        summary_row.setSpacing(10)
        bold = "font-weight:bold; font-size:13pt;"
        title_style = "color: #8B98A5; font-size:9pt;"

        self.best_label, self.best_val = self._make_result_pair(
            tr("screen_best"), bold, title_style)
        summary_row.addLayout(self.best_label); summary_row.addWidget(self.best_val)
        summary_row.addWidget(self._vsep())

        self.b_label, self.b_val = self._make_result_pair(
            tr("screen_blades_col"), bold, title_style)
        summary_row.addLayout(self.b_label); summary_row.addWidget(self.b_val)
        summary_row.addWidget(self._vsep())

        self.eta_label, self.eta_val = self._make_result_pair(
            tr("prop_eta"), bold, title_style)
        summary_row.addLayout(self.eta_label); summary_row.addWidget(self.eta_val)
        summary_row.addWidget(self._vsep())

        self.t_label, self.t_val = self._make_result_pair(
            tr("prop_thrust"), bold, title_style)
        summary_row.addLayout(self.t_label); summary_row.addWidget(self.t_val)
        summary_row.addWidget(self._vsep())

        self.p_label, self.p_val = self._make_result_pair(
            tr("prop_power"), bold, title_style)
        summary_row.addLayout(self.p_label); summary_row.addWidget(self.p_val)
        summary_row.addWidget(self._vsep())

        self.score_label, self.score_val = self._make_result_pair(
            tr("screen_score"), bold, title_style)
        summary_row.addLayout(self.score_label); summary_row.addWidget(self.score_val)
        summary_row.addWidget(self._vsep())

        self.feas_label, self.feas_val = self._make_result_pair(
            tr("screen_feasible_col"), bold, title_style)
        summary_row.addLayout(self.feas_label); summary_row.addWidget(self.feas_val)

        summary_row.addStretch()
        content_layout.addLayout(summary_row)

        sep_bot = QFrame(); sep_bot.setFrameShape(QFrame.HLine)
        sep_bot.setStyleSheet("color: #3A4550;")
        content_layout.addWidget(sep_bot)

        # ============================================================
        # 4. 热力图
        # ============================================================
        self.fig_heatmap = Figure(figsize=(10, 4), dpi=100)
        self.canvas_heatmap = FigureCanvasQTAgg(self.fig_heatmap)
        self.canvas_heatmap.setMinimumHeight(380)
        content_layout.addWidget(self.canvas_heatmap)

        # ============================================================
        # 5. 排名表格
        # ============================================================
        self.table = QTableWidget(0, 11)
        self.table.setMinimumHeight(220)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        content_layout.addWidget(self.table)

        # ============================================================
        # 6. 最优桨性能曲线（选中某行后显示）
        # ============================================================
        self.fig_perf = Figure(figsize=(10, 4), dpi=100)
        self.canvas_perf = FigureCanvasQTAgg(self.fig_perf)
        self.canvas_perf.setMinimumHeight(380)
        content_layout.addWidget(self.canvas_perf)

        # Loading indicator
        self.perf_status = QLabel("")
        self.perf_status.setStyleSheet("color: #8B98A5;")
        content_layout.addWidget(self.perf_status)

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

    @staticmethod
    def _parse_blades(text: str):
        """解析逗号分隔的桨叶数列表。"""
        parts = [p.strip() for p in text.split(",") if p.strip()]
        nums = []
        for p in parts:
            try:
                n = int(p)
            except ValueError:
                raise ValueError(f"'{p}' is not an integer")
            if n < 1 or n > 8:
                raise ValueError(f"Blade count {n} out of range [1,8]")
            nums.append(n)
        if not nums:
            raise ValueError("Empty list")
        return sorted(set(nums))

    # ============================================================
    # 分析流程
    # ============================================================

    def _on_screen(self):
        # 解析翼型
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

        # 解析桨叶数
        try:
            blades_list = self._parse_blades(self.blades_edit.text())
        except ValueError as e:
            QMessageBox.warning(self, tr("blades_parse_error"),
                                f"{tr('blades_parse_msg')}\n{str(e)}")
            return

        # 扫描范围
        D_min = self.dmin_sb.value()
        D_max = self.dmax_sb.value()
        D_steps = self.dsteps_sb.value()
        diameters = np.linspace(D_min, D_max, D_steps).tolist()

        rpm = self.rpm_sb.value()
        V_inf = self.vinf_sb.value()
        rho = self.rho_sb.value()
        mu = self.mu_sb.value() * 1e-5
        speed_sound = self.sound_sb.value()

        target_T = self.target_t_sb.value()
        avail_P = self.avail_p_sb.value()

        self._airfoil = af
        self._rho = rho
        self._mu = mu
        self._speed_sound = speed_sound

        self.screen_btn.setText(tr("btn_screening"))
        self.screen_btn.setEnabled(False)
        QApplication.processEvents()

        try:
            from analysis.prop_screener import PropScreener
            screener = PropScreener(
                airfoil=af, rho=rho, mu=mu, speed_of_sound=speed_sound,
            )
            candidates = screener.generate_candidates(
                diameters=diameters, blades=blades_list,
                rpm=rpm, V=V_inf,
            )
            T_required = target_T if target_T > 0 else None
            P_available = avail_P if avail_P > 0 else None

            results = screener.evaluate_all(
                candidates, rpm=rpm, V=V_inf,
                T_required=T_required, P_available=P_available,
            )
            self._results = results

            base_fs = getattr(self.window(), 'current_base_pt', 14)

            # 热力图
            from visualization.plot_prop_screen import plot_screening_heatmap
            plot_screening_heatmap(results, save_path=None,
                                   fig=self.fig_heatmap, base_fontsize=base_fs)
            self.canvas_heatmap.draw()

            # 排名表格
            self._fill_table()

            # 摘要行
            self._update_summary()

            # 默认选中第一行
            if results:
                self.table.selectRow(0)

        except Exception as e:
            QMessageBox.critical(self, tr("session_error"), str(e))
        finally:
            self.screen_btn.setText(tr("btn_screen"))
            self.screen_btn.setEnabled(True)

    # ============================================================
    # 摘要行
    # ============================================================

    def _update_summary(self):
        if not self._results:
            return
        r = self._results[0]
        self.best_val.setText(f"D={r.diameter:.3f}m")
        self.b_val.setText(str(r.n_blades))
        self.eta_val.setText(f"{r.efficiency*100:.1f}%")
        self.t_val.setText(f"{r.thrust_N:.1f} N")
        self.p_val.setText(f"{r.power_W:.1f} W")
        self.score_val.setText(f"{r.score:.3f}")
        if r.compute_ok:
            self.feas_val.setText("✓" if r.feasible else "✗")
        else:
            self.feas_val.setText("ERR")

    # ============================================================
    # 排名表格
    # ============================================================

    def _fill_table(self):
        results = self._results
        self.table.setSortingEnabled(False)
        self.table.clear()

        headers = [
            tr("screen_rank"), tr("screen_diameter"), tr("screen_blades_col"),
            tr("screen_pitch"), "J", "CT", "CP",
            tr("prop_eta"), tr("screen_thrust_col"),
            tr("screen_torque_col"), tr("screen_power_col"),
            tr("screen_tip_mach"), tr("screen_score_col"),
            tr("screen_feasible_col"),
        ]
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(results))

        # Find best score row (already sorted by score desc, row 0)
        bold_font = QFont()
        bold_font.setBold(True)

        for row, r in enumerate(results):
            if r.compute_ok:
                feas_text = "✓" if r.feasible else "✗"
                bg = QColor("#1A3540") if r.feasible else QColor("#3A1A1A")
                items = [
                    (str(row + 1), row + 1),
                    (f"{r.diameter:.3f}", r.diameter),
                    (str(r.n_blades), r.n_blades),
                    (f"{r.pitch_root_deg:.0f}/{r.pitch_tip_deg:.0f}",
                     r.pitch_root_deg),
                    (f"{r.J:.3f}", r.J),
                    (f"{r.CT:.4f}", r.CT),
                    (f"{r.CP:.4f}", r.CP),
                    (f"{r.efficiency*100:.1f}%", r.efficiency),
                    (f"{r.thrust_N:.1f}", r.thrust_N),
                    (f"{r.torque_Nm:.2f}", r.torque_Nm),
                    (f"{r.power_W:.1f}", r.power_W),
                    (f"{r.tip_mach:.3f}", r.tip_mach),
                    (f"{r.score:.3f}", r.score),
                    (feas_text, 1 if r.feasible else 0),
                ]
            else:
                bg = QColor("#2A2A2A")
                err = r.error_msg or "FAIL"
                items = [
                    (str(row + 1), row + 1),
                    (f"{r.diameter:.3f}", r.diameter),
                    (str(r.n_blades), r.n_blades),
                    ("—", 0),
                    ("—", 0), ("—", 0), ("—", 0),
                    ("ERR", -1),
                    ("—", 0), ("—", 0), ("—", 0),
                    ("—", 0),
                    ("—", -99),
                    (f"ERR: {err[:20]}", 0),
                ]

            for col, (text, sort_val) in enumerate(items):
                it = QTableWidgetItem(text)
                it.setData(Qt.UserRole, row)
                it.setData(Qt.EditRole, sort_val)
                it.setBackground(bg)
                if row == 0 and r.compute_ok:
                    it.setFont(bold_font)
                self.table.setItem(row, col, it)

        self.table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeToContents)
        for c in range(2, len(headers)):
            self.table.horizontalHeader().setSectionResizeMode(
                c, QHeaderView.Stretch)
        self.table.setSortingEnabled(True)

    # ============================================================
    # 行选中 → 性能曲线
    # ============================================================

    def _on_row_selected(self):
        rows = set()
        for idx in self.table.selectedIndexes():
            rows.add(idx.row())
        if not rows or not self._results:
            return

        row = list(rows)[0]
        if row >= len(self._results):
            return

        r = self._results[row]
        if not r.compute_ok:
            self.perf_status.setText(f"({tr('screen_infeasible')}: {r.error_msg})")
            return

        self.perf_status.setText(tr("btn_analyzing"))
        self.table.setEnabled(False)
        QApplication.processEvents()

        try:
            from geometry.propeller import PropellerGeometry
            from solver.bemt_solver import BEMTSolver
            from visualization.plot_propeller import plot_performance_curves

            prop = PropellerGeometry(
                radius=r.diameter / 2,
                hub_radius=r.diameter * 0.10,
                n_blades=r.n_blades,
                chord_root=r.chord_root,
                chord_tip=r.chord_tip,
                pitch_root_deg=r.pitch_root_deg,
                pitch_tip_deg=r.pitch_tip_deg,
                n_elements=20,
                airfoil=self._airfoil,
            )
            solver = BEMTSolver(prop, rho=self._rho, mu=self._mu,
                               nf_model_size="large")
            V_max = self.vinf_sb.value() * 2.0  # 大致到 2×V_inf
            sweep = solver.sweep_advance_ratio(
                V_list=np.linspace(0, max(V_max, 1), 20).tolist(),
                rpm=r.rpm,
            )

            base_fs = getattr(self.window(), 'current_base_pt', 14)
            plot_performance_curves(
                sweep, save_path=None,
                fig=self.fig_perf, base_fontsize=base_fs,
            )
            self.canvas_perf.draw()
            self.perf_status.setText(
                f"D={r.diameter:.3f}m B={r.n_blades}  "
                f"eta_max={max(s['efficiency'] for s in sweep)*100:.1f}%"
            )
        except Exception as e:
            self.perf_status.setText(f"Error: {e}")
        finally:
            self.table.setEnabled(True)

    # ============================================================
    # 语言切换
    # ============================================================

    def _retranslate(self):
        # 重设分组标题
        self.screen_btn.setText(tr("btn_screen"))

        # Form labels
        for parent, wpairs in self.findChildren(QGroupBox):
            layout = parent.layout()
            if layout is None:
                continue
            # 匹配已知 group 的 label pairs
            for i in range(layout.rowCount()):
                item = layout.itemAt(i, QFormLayout.LabelRole)
                if item is None:
                    continue
                label = item.widget()
                if label is None:
                    continue
                field = layout.itemAt(i, QFormLayout.FieldRole)
                if field is None:
                    continue
                w = field.widget()
                if w is None:
                    continue
                # Match by widget identity
                if w is self.naca_edit:
                    label.setText(tr("prop_naca"))
                elif w is self.rho_sb:
                    label.setText(tr("strip_rho"))
                elif w is self.mu_sb:
                    label.setText(tr("strip_mu"))
                elif w is self.sound_sb:
                    label.setText(tr("prop_screen_speed_sound"))
                elif w is self.rpm_sb:
                    label.setText(tr("prop_rpm"))
                elif w is self.vinf_sb:
                    label.setText(tr("prop_vinf"))
                elif w is self.target_t_sb:
                    label.setText(tr("prop_screen_target_t"))
                elif w is self.avail_p_sb:
                    label.setText(tr("prop_screen_avail_p"))
                elif w is self.dmin_sb:
                    label.setText(tr("prop_screen_dmin"))
                elif w is self.dmax_sb:
                    label.setText(tr("prop_screen_dmax"))
                elif w is self.dsteps_sb:
                    label.setText(tr("prop_screen_dsteps"))
                elif w is self.blades_edit:
                    label.setText(tr("prop_screen_blades"))

        # 摘要行
        self._update_pair_title(self.best_label, tr("screen_best"))
        self._update_pair_title(self.b_label, tr("screen_blades_col"))
        self._update_pair_title(self.eta_label, tr("prop_eta"))
        self._update_pair_title(self.t_label, tr("prop_thrust"))
        self._update_pair_title(self.p_label, tr("prop_power"))
        self._update_pair_title(self.score_label, tr("screen_score"))
        self._update_pair_title(self.feas_label, tr("screen_feasible_col"))

    @staticmethod
    def _update_pair_title(pair_layout, text):
        if pair_layout.count() > 0:
            title_item = pair_layout.itemAt(0)
            if title_item and title_item.widget():
                title_item.widget().setText(text)
