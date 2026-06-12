"""
AeroTool GUI — 批量翼型筛选面板
================================
调用分析层 AirfoilScreener 后端，显示筛选排名表 + 选中翼型极曲线。
"""

import os, glob, numpy as np
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QFormLayout,
    QListWidget, QListWidgetItem, QPushButton, QDoubleSpinBox,
    QComboBox, QTableWidget, QTableWidgetItem, QHeaderView,
    QLabel, QMessageBox, QApplication, QSplitter,
)
from PySide6.QtCore import Qt
from gui.lang import tr
from paths import AIRFOIL_DIR


class BatchScreeningPanel(QWidget):
    def __init__(self):
        super().__init__()
        self._entries = []  # ScreeningEntry 列表，与表格行一一对应

        main_layout = QVBoxLayout(self)

        # ---- top: airfoil selection + params ----
        top = QHBoxLayout()

        # Airfoil selection
        sel_group = QGroupBox(tr("select_airfoils"))
        sel_layout = QVBoxLayout()
        self.af_list = QListWidget()
        self._refresh_af_list()
        sel_layout.addWidget(self.af_list)
        btn_row = QHBoxLayout()
        btn_all = QPushButton(tr("select_all"))
        btn_all.clicked.connect(lambda: self._toggle_all(True))
        btn_none = QPushButton(tr("select_none"))
        btn_none.clicked.connect(lambda: self._toggle_all(False))
        btn_row.addWidget(btn_all); btn_row.addWidget(btn_none)
        sel_layout.addLayout(btn_row)
        sel_group.setLayout(sel_layout)
        top.addWidget(sel_group, stretch=1)

        # Params
        param_group = QGroupBox(tr("conditions"))
        form = QFormLayout()
        self.re_input = QDoubleSpinBox()
        self.re_input.setRange(1e4, 1e8); self.re_input.setValue(50000)
        self.re_input.setDecimals(0); self.re_input.setSingleStep(50000)
        form.addRow(tr("reynolds"), self.re_input)

        self.a_min = QDoubleSpinBox(); self.a_min.setRange(-20, 30)
        self.a_min.setValue(-5); self.a_min.setSingleStep(1)
        form.addRow(tr("alpha_min"), self.a_min)
        self.a_max = QDoubleSpinBox(); self.a_max.setRange(-20, 30)
        self.a_max.setValue(15); self.a_max.setSingleStep(1)
        form.addRow(tr("alpha_max"), self.a_max)
        self.a_step = QDoubleSpinBox(); self.a_step.setRange(0.1, 5)
        self.a_step.setValue(0.5); self.a_step.setSingleStep(0.1)
        form.addRow(tr("alpha_step"), self.a_step)

        self.model_combo = QComboBox()
        self.model_combo.addItems(["large","xlarge","medium","small"])
        self.model_combo.setCurrentText("large")
        form.addRow(tr("nf_model"), self.model_combo)
        form.setVerticalSpacing(4)
        form.setContentsMargins(8,8,8,8)
        param_group.setLayout(form)
        top.addWidget(param_group, stretch=0)

        main_layout.addLayout(top, stretch=0)

        # Run button
        self.run_btn = QPushButton(tr("run_batch"))
        self.run_btn.setObjectName("runBtn")
        self.run_btn.clicked.connect(self._on_screen)
        self.status_label = QLabel("")
        run_row = QHBoxLayout()
        run_row.addWidget(self.run_btn)
        run_row.addWidget(self.status_label)
        main_layout.addLayout(run_row)

        # ---- results area: table + detail canvas ----
        splitter = QSplitter(Qt.Orientation.Vertical)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels([
            tr("col_rank"), tr("col_name"), tr("col_score"),
            tr("col_clmax"), tr("col_cdmin"), tr("col_stall"),
            tr("col_conf"),
        ])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().sortIndicatorChanged.connect(self._renumber_ranks)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        self.table.setMinimumHeight(200)
        splitter.addWidget(self.table)

        from gui.app import AirfoilPreviewWidget
        self.preview = AirfoilPreviewWidget()
        self.preview.setMinimumHeight(120)
        self.preview.setMaximumHeight(200)
        splitter.addWidget(self.preview)
        splitter.setSizes([300, 200])

        main_layout.addWidget(splitter, stretch=3)

    # ── internals ──────────────────────────────────────

    def _refresh_af_list(self):
        self.af_list.clear()
        lib_dir = AIRFOIL_DIR
        for f in sorted(glob.glob(os.path.join(lib_dir, "*.dat"))):
            name = os.path.splitext(os.path.basename(f))[0]
            item = QListWidgetItem(name)
            item.setData(Qt.UserRole, f)
            item.setCheckState(Qt.Unchecked)
            self.af_list.addItem(item)

    def _toggle_all(self, checked: bool):
        state = Qt.Checked if checked else Qt.Unchecked
        for i in range(self.af_list.count()):
            self.af_list.item(i).setCheckState(state)

    def _checked_paths(self):
        paths = []
        for i in range(self.af_list.count()):
            item = self.af_list.item(i)
            if item.checkState() == Qt.Checked:
                paths.append(item.data(Qt.UserRole))
        return paths

    def _on_screen(self):
        paths = self._checked_paths()
        if not paths:
            QMessageBox.warning(self, tr("parse_err"), tr("batch_no_selection"))
            return
        alphas = np.arange(self.a_min.value(), self.a_max.value() + self.a_step.value()/2,
                           self.a_step.value())
        self.run_btn.setEnabled(False); self.run_btn.setText(tr("running"))
        self.status_label.setText("")
        QApplication.processEvents()
        try:
            from solver.neuralfoil_solver import NeuralFoilSolver
            from analysis.screener import AirfoilScreener
            solver = NeuralFoilSolver(model_size=self.model_combo.currentText())
            screener = AirfoilScreener(solver)
            report = screener.screen(
                airfoils=paths, alphas=alphas, Re=self.re_input.value(),
                sort_by="best_LD", quiet=True,
            )
            self._entries = report.entries
            self._populate_table(report.entries)
            self.status_label.setText(
                f"{len(report.entries)} airfoils — {report.total_time_sec:.1f}s"
            )
        except Exception as e:
            QMessageBox.critical(self, tr("session_error"), str(e))
        finally:
            self.run_btn.setEnabled(True); self.run_btn.setText(tr("run_batch"))

    def _populate_table(self, entries):
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(entries))
        for i, e in enumerate(entries):
            a = e.analysis
            items = [
                (str(e.rank), e.rank),
                (e.airfoil_name, e.airfoil_name),
                (f"{e.score:.1f}", e.score),
                (f"{a.CL.max():.4f}", float(a.CL.max())),
                (f"{a.CD.min():.5f}", float(a.CD.min())),
                (f"{a.stall_alpha:.1f}", float(a.stall_alpha)),
                (f"{e.avg_confidence:.3f}", float(e.avg_confidence)),
            ]
            for j, (text, val) in enumerate(items):
                it = QTableWidgetItem(text)
                it.setData(Qt.UserRole, i)  # link to entries index
                it.setData(Qt.EditRole, val)
                self.table.setItem(i, j, it)
        self.table.setSortingEnabled(True)

    def _renumber_ranks(self, col, order):
        for row in range(self.table.rowCount()):
            it = self.table.item(row, 0)
            if it:
                it.setText(str(row + 1))
                it.setData(Qt.EditRole, row + 1)

    def _on_row_selected(self):
        rows = set()
        for idx in self.table.selectedIndexes():
            rows.add(idx.row())
        if not rows:
            self.preview._draw_empty()
            return
        row = list(rows)[0]
        idx = self.table.item(row, 0).data(Qt.UserRole)
        if idx is None or idx >= len(self._entries):
            return
        entry = self._entries[idx]
        if entry.geometry:
            self.preview.show_airfoil(entry.geometry.coordinates, entry.airfoil_name)
