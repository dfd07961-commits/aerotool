"""
双向选型面板 (Bidirectional Sizing)
====================================
扫弦长 / 扫展长两种模式，找出满足目标升力的尺寸。

严格遵守：
  - GUI 不做任何气动计算，所有物理公式只在 analysis/size_sweeper.py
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
    QStackedWidget, QMessageBox, QApplication,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from gui.lang import tr


class WingSizingPanel(QWidget):
    """双向选型面板 —— 扫弦长 / 扫展长。"""

    def __init__(self):
        super().__init__()
        self._results = []
        self._mode = "chord"  # "chord" or "span"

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

        # ---- 左栏：翼型 + 飞行条件 ----
        left_group = QGroupBox(tr("group_flight"))
        left_form = QFormLayout(left_group)

        self.naca_edit = QLineEdit("2412")
        self.naca_edit.setPlaceholderText("e.g. 2412, 0012")
        left_form.addRow(tr("strip_naca"), self.naca_edit)

        self.vinf_sb = self._dspin(1, 500, 30.0, 1, 1, " m/s")
        left_form.addRow(tr("strip_Vinf"), self.vinf_sb)

        self.rho_sb = self._dspin(0.1, 2.0, 1.225, 0.001, 4, " kg/m³")
        left_form.addRow(tr("strip_rho"), self.rho_sb)

        self.mu_sb = self._dspin(0.5, 5.0, 1.789, 0.1, 3)
        left_form.addRow(tr("strip_mu"), self.mu_sb)

        left_form.setVerticalSpacing(4)
        left_form.setContentsMargins(8, 8, 8, 8)
        params_row.addWidget(left_group, stretch=1)

        # ---- 中栏：目标设定 ----
        self.target_group = QGroupBox(tr("group_target"))
        target_form = QFormLayout(self.target_group)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems([tr("sizing_mode_chord"), tr("sizing_mode_span")])
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        target_form.addRow(tr("sizing_mode"), self.mode_combo)

        self.target_type_combo = QComboBox()
        self.target_type_combo.addItems([
            tr("target_lift_n"), tr("target_cl_str"),
        ])
        self.target_type_combo.currentIndexChanged.connect(self._on_target_type_changed)
        target_form.addRow(tr("sizing_target_type"), self.target_type_combo)

        self.target_lift_sb = self._dspin(0.1, 10000, 50.0, 0.5, 1, " N")
        target_form.addRow(tr("sizing_target_lift"), self.target_lift_sb)

        self.target_cl_sb = self._dspin(0.01, 3.0, 0.5, 0.05, 2)
        self.target_cl_sb.setEnabled(False)
        target_form.addRow(tr("sizing_target_cl"), self.target_cl_sb)

        target_form.setVerticalSpacing(4)
        target_form.setContentsMargins(8, 8, 8, 8)
        params_row.addWidget(self.target_group, stretch=1)

        # ---- 右栏：扫描参数（QStackedWidget 按模式切换）----
        self.sweep_group = QGroupBox(tr("group_sweep"))
        self.sweep_stack = QStackedWidget()

        # 页面 0：扫弦长参数
        chord_page = QWidget()
        chord_form = QFormLayout(chord_page)
        self.fixed_span_sb = self._dspin(0.1, 50, 1.0, 0.1, 2, " m")
        chord_form.addRow(tr("sizing_fixed_span"), self.fixed_span_sb)
        self.chord_min_sb = self._dspin(0.01, 5, 0.05, 0.01, 3, " m")
        chord_form.addRow(tr("sizing_chord_min"), self.chord_min_sb)
        self.chord_max_sb = self._dspin(0.05, 10, 0.5, 0.01, 3, " m")
        chord_form.addRow(tr("sizing_chord_max"), self.chord_max_sb)
        self.steps_chord_sb = QSpinBox()
        self.steps_chord_sb.setRange(5, 100); self.steps_chord_sb.setValue(20)
        chord_form.addRow(tr("sizing_n_steps"), self.steps_chord_sb)
        chord_form.setVerticalSpacing(4)
        chord_form.setContentsMargins(8, 8, 8, 8)
        self.sweep_stack.addWidget(chord_page)  # index 0

        # 页面 1：扫展长参数
        span_page = QWidget()
        span_form = QFormLayout(span_page)
        self.fixed_chord_sb = self._dspin(0.01, 5, 0.2, 0.01, 3, " m")
        span_form.addRow(tr("sizing_fixed_chord"), self.fixed_chord_sb)
        self.span_min_sb = self._dspin(0.1, 50, 0.5, 0.1, 2, " m")
        span_form.addRow(tr("sizing_span_min"), self.span_min_sb)
        self.span_max_sb = self._dspin(0.5, 100, 5.0, 0.1, 2, " m")
        span_form.addRow(tr("sizing_span_max"), self.span_max_sb)
        self.steps_span_sb = QSpinBox()
        self.steps_span_sb.setRange(5, 100); self.steps_span_sb.setValue(20)
        span_form.addRow(tr("sizing_n_steps"), self.steps_span_sb)
        span_form.setVerticalSpacing(4)
        span_form.setContentsMargins(8, 8, 8, 8)
        self.sweep_stack.addWidget(span_page)  # index 1

        sweep_layout = QVBoxLayout(self.sweep_group)
        sweep_layout.addWidget(self.sweep_stack)
        sweep_layout.setContentsMargins(0, 0, 0, 0)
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
        # 3. L/D 图（全宽）
        # ============================================================
        self.fig_ld = Figure(figsize=(10, 3.5), dpi=100)
        self.canvas_ld = FigureCanvasQTAgg(self.fig_ld)
        self.canvas_ld.setMinimumHeight(300)
        content_layout.addWidget(self.canvas_ld)

        # ============================================================
        # 4. 结果表格
        # ============================================================
        self.table = QTableWidget(0, 5)
        self.table.setMinimumHeight(250)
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

    # ============================================================
    # 模式切换
    # ============================================================

    def _on_mode_changed(self, idx):
        self._mode = "chord" if idx == 0 else "span"
        self.sweep_stack.setCurrentIndex(idx)

        # 扫弦长：允许选择目标类型（升力N 或 CL）
        # 扫展长：只能目标升力N，隐藏目标类型
        if idx == 0:
            self.target_type_combo.setEnabled(True)
            self._on_target_type_changed(self.target_type_combo.currentIndex())
        else:
            self.target_type_combo.setEnabled(False)
            self.target_lift_sb.setEnabled(True)
            self.target_cl_sb.setEnabled(False)

    def _on_target_type_changed(self, idx):
        """目标类型切换：0=升力N, 1=CL"""
        use_lift = (idx == 0)
        self.target_lift_sb.setEnabled(use_lift)
        self.target_cl_sb.setEnabled(not use_lift)

    # ============================================================
    # 分析流程
    # ============================================================

    def _on_analyze(self):
        naca_str = self.naca_edit.text().strip()
        if not naca_str:
            QMessageBox.warning(self, "Error", tr("input_naca_err"))
            return
        try:
            from geometry.airfoil import naca_airfoil
            airfoil = naca_airfoil(naca_str)
        except Exception as e:
            QMessageBox.warning(self, tr("naca_error_title"),
                                tr("naca_error_msg").format(str(e)))
            return

        V = self.vinf_sb.value()
        rho = self.rho_sb.value()
        mu = self.mu_sb.value() * 1e-5

        self.analyze_btn.setText(tr("btn_analyzing"))
        self.analyze_btn.setEnabled(False)
        QApplication.processEvents()

        try:
            if self._mode == "chord":
                from analysis.size_sweeper import sweep_chord

                use_lift = (self.target_type_combo.currentIndex() == 0)
                target_lift = self.target_lift_sb.value() if use_lift else None
                target_cl = self.target_cl_sb.value() if not use_lift else None

                results = sweep_chord(
                    airfoil=airfoil,
                    V=V,
                    target_lift_N=target_lift,
                    target_CL=target_cl,
                    span=self.fixed_span_sb.value(),
                    chord_range=(self.chord_min_sb.value(),
                                 self.chord_max_sb.value()),
                    n_steps=self.steps_chord_sb.value(),
                    rho=rho, mu=mu,
                )
            else:
                from analysis.size_sweeper import sweep_span_for_lift

                results = sweep_span_for_lift(
                    airfoil=airfoil,
                    V=V,
                    chord=self.fixed_chord_sb.value(),
                    target_lift_N=self.target_lift_sb.value(),
                    span_range=(self.span_min_sb.value(),
                                self.span_max_sb.value()),
                    n_steps=self.steps_span_sb.value(),
                    rho=rho, mu=mu,
                )

            self._results = results
            self._plot_ld()
            self._fill_table()

        except Exception as e:
            QMessageBox.critical(self, tr("session_error"), str(e))
        finally:
            self.analyze_btn.setText(tr("btn_analyze"))
            self.analyze_btn.setEnabled(True)

    # ============================================================
    # L/D 图
    # ============================================================

    def _plot_ld(self):
        self.fig_ld.clear()
        ax = self.fig_ld.subplots()

        if not self._results:
            self.canvas_ld.draw()
            return

        if self._mode == "chord":
            x_vals = [r.get("chord", 0) for r in self._results]
            xlabel = tr("sizing_chord")
            ld_key = "LD_at_target"
        else:
            x_vals = [r.get("span", 0) for r in self._results]
            xlabel = tr("sizing_span_val")
            ld_key = "LD"

        ld_vals = [r.get(ld_key, 0) or 0 for r in self._results]
        meets = [r.get("meets_target", False) for r in self._results]

        base_fs = getattr(self.window(), 'current_base_pt', 14) if self.window() else 14

        colors = ["#3B9EFF" if m else "#FF4444" for m in meets]
        ax.bar(range(len(x_vals)), ld_vals, color=colors, width=0.8)
        ax.set_xticks(range(len(x_vals)))
        ax.set_xticklabels([f"{v:.3f}" for v in x_vals], rotation=45,
                           ha='right', fontsize=max(base_fs - 2, 7))
        ax.set_xlabel(xlabel, fontsize=base_fs)
        ax.set_ylabel(tr("sizing_ld_ratio"), fontsize=base_fs)
        ax.set_title(tr("sizing_ld_title"), fontsize=base_fs + 1)
        ax.grid(True, alpha=0.3, axis='y')

        self.fig_ld.tight_layout()
        self.canvas_ld.draw()

    # ============================================================
    # 结果表格
    # ============================================================

    def _fill_table(self):
        results = self._results
        self.table.setSortingEnabled(False)

        if not results:
            self.table.setRowCount(0)
            self.table.setSortingEnabled(True)
            return

        if self._mode == "chord":
            self._fill_chord_table(results)
        else:
            self._fill_span_table(results)

        self.table.setSortingEnabled(True)

    def _fill_chord_table(self, results):
        headers = [
            tr("sizing_chord"), tr("sizing_re"), tr("sizing_area"),
            tr("sizing_cl_target"), tr("sizing_alpha"), tr("sizing_cd"),
            tr("sizing_ld"), tr("sizing_lift"), tr("sizing_drag"),
            tr("sizing_best_ld"), tr("sizing_meets"),
        ]
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(results))

        ld_key = "LD_at_target"
        ld_vals = [r.get(ld_key, 0) or 0 for r in results if not r.get("skip")]
        best_i = int(np.argmax(ld_vals)) if ld_vals else -1

        bold_font = QFont()
        bold_font.setBold(True)

        skip_rows = []

        for row, r in enumerate(results):
            skipped = r.get("skip", False)
            if skipped:
                skip_rows.append(row)
                items = [
                    (f"{r['chord']:.3f}", float(r['chord'])),
                    (f"{r['Re']:.1e}", float(r['Re'])),
                    (f"{r['S']:.3f}", float(r['S'])),
                    ("SKIP", 0), ("—", 0), ("—", 0),
                    ("—", 0), ("—", 0), ("—", 0),
                    ("—", 0), ("SKIP", 0),
                ]
            else:
                meets = r.get("meets_target", False)
                items = [
                    (f"{r['chord']:.3f}", float(r['chord'])),
                    (f"{r['Re']:.1e}", float(r['Re'])),
                    (f"{r['S']:.3f}", float(r['S'])),
                    (f"{r['CL_target']:.4f}", float(r['CL_target'])),
                    (f"{r['alpha_target']:.1f}°", float(r['alpha_target'])),
                    (f"{r['CD_at_target']:.5f}", float(r['CD_at_target'])),
                    (f"{r['LD_at_target']:.1f}", float(r['LD_at_target'])),
                    (f"{r['lift_N']:.1f}", float(r['lift_N'])),
                    (f"{r['drag_N']:.2f}", float(r['drag_N'])),
                    (f"{r['best_LD']:.1f}", float(r['best_LD'])),
                    ("✓" if meets else "✗",
                     float(r['LD_at_target']) if meets else 0),
                ]

            bg_color = QColor("#1A3050")  # default blue-ish
            if skipped:
                bg_color = QColor("#2A2A2A")  # grey for skipped
            elif r.get("meets_target"):
                bg_color = QColor("#1A3540")  # meets = blue-green
            else:
                bg_color = QColor("#3A1A1A")  # not meets = red-ish

            for col, (text, sort_val) in enumerate(items):
                it = QTableWidgetItem(text)
                it.setData(Qt.UserRole, row)
                it.setData(Qt.EditRole, sort_val)
                it.setBackground(bg_color)
                if row == best_i and not skipped:
                    it.setFont(bold_font)
                self.table.setItem(row, col, it)

        # Resize columns
        self.table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeToContents)
        for c in range(1, len(headers)):
            self.table.horizontalHeader().setSectionResizeMode(
                c, QHeaderView.Stretch)

    def _fill_span_table(self, results):
        headers = [
            tr("sizing_span_val"), tr("sizing_area"), tr("sizing_ar"),
            tr("sizing_cl_needed"), tr("sizing_cl_achieved"),
            tr("sizing_alpha"), tr("sizing_cd"),
            tr("sizing_ld"), tr("sizing_lift"), tr("sizing_meets"),
        ]
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(results))

        ld_vals = [r.get("LD", 0) or 0 for r in results]
        best_i = int(np.argmax(ld_vals)) if ld_vals else -1

        bold_font = QFont()
        bold_font.setBold(True)

        for row, r in enumerate(results):
            meets = r.get("meets_target", False)
            items = [
                (f"{r['span']:.3f}", float(r['span'])),
                (f"{r['S']:.3f}", float(r['S'])),
                (f"{r['AR']:.1f}", float(r['AR'])),
                (f"{r['CL_needed']:.4f}", float(r['CL_needed'])),
                (f"{r['CL_achieved']:.4f}", float(r['CL_achieved'])),
                (f"{r['alpha_deg']:.1f}°", float(r['alpha_deg'])),
                (f"{r['CD']:.5f}", float(r['CD'])),
                (f"{r['LD']:.1f}", float(r['LD'])),
                (f"{r['lift_N']:.1f}", float(r['lift_N'])),
                ("✓" if meets else "✗", float(r['LD']) if meets else 0),
            ]

            bg_color = QColor("#1A3540") if meets else QColor("#3A1A1A")

            for col, (text, sort_val) in enumerate(items):
                it = QTableWidgetItem(text)
                it.setData(Qt.UserRole, row)
                it.setData(Qt.EditRole, sort_val)
                it.setBackground(bg_color)
                if row == best_i:
                    it.setFont(bold_font)
                self.table.setItem(row, col, it)

        self.table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeToContents)
        for c in range(1, len(headers)):
            self.table.horizontalHeader().setSectionResizeMode(
                c, QHeaderView.Stretch)

    # ============================================================
    # 语言切换
    # ============================================================

    def _retranslate(self):
        """重新设置所有用户可见文本。"""
        # 分组标题
        for w in self.findChildren(QGroupBox):
            if w.objectName() == "flight_group":
                w.setTitle(tr("group_flight"))
            elif w.objectName() == "target_group":
                w.setTitle(tr("group_target"))
            elif w.objectName() == "sweep_group":
                w.setTitle(tr("group_sweep"))

        self.analyze_btn.setText(tr("btn_analyze"))

        # 重建 mode combo（保持当前 index）
        idx = self.mode_combo.currentIndex()
        self.mode_combo.blockSignals(True)
        self.mode_combo.clear()
        self.mode_combo.addItems([tr("sizing_mode_chord"), tr("sizing_mode_span")])
        self.mode_combo.setCurrentIndex(idx)
        self.mode_combo.blockSignals(False)

        # 重建 target type combo
        tidx = self.target_type_combo.currentIndex()
        self.target_type_combo.blockSignals(True)
        self.target_type_combo.clear()
        self.target_type_combo.addItems([
            tr("target_lift_n"), tr("target_cl_str"),
        ])
        self.target_type_combo.setCurrentIndex(tidx)
        self.target_type_combo.blockSignals(False)

        # 重新绘制（如果已有结果）
        if self._results:
            self._plot_ld()
            self._fill_table()
