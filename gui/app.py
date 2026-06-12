"""
AeroTool GUI — 基于 PySide6 的三栏式图形界面
==============================================
翼型输入：NACA代码 / 内置库 / 外部.dat导入（含校验+预览）
"""

import sys, os, io, glob, shutil, re, numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QTreeWidget, QTreeWidgetItem, QLabel, QLineEdit,
    QPushButton, QComboBox, QDoubleSpinBox, QGroupBox,
    QFormLayout, QTextEdit, QFileDialog, QMessageBox,
    QTabWidget, QStackedWidget, QDialog, QMenuBar,
    QFontComboBox, QRadioButton,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QAction

import matplotlib
matplotlib.use('QtAgg')
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from gui.style import (
    apply_style, FONT_SIZES, load_font_settings, save_font_settings,
)
from gui.lang import tr, load_lang, save_lang
from gui.batch_panel import BatchScreeningPanel
from gui.wing_vlm_panel import WingVLMPanel
from gui.wing_strip_panel import WingStripPanel
from gui.wing_sizing_panel import WingSizingPanel
from gui.prop_bemt_panel import PropBEMTPanel
from gui.prop_screen_panel import PropScreenPanel
from gui.prop_design_panel import PropDesignPanel


# ============================================================
# 健壮的 .dat 翼型解析器
# ============================================================

def parse_dat_file(filepath: str) -> dict:
    """解析 .dat 文件，返回 {coords, name, format, warnings} 或 {error}。"""
    # 读取原始文本
    try:
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            raw = f.read()
    except Exception as e:
        return {"error": f"无法读取文件: {e}"}
    if not raw.strip():
        return {"error": "文件为空"}

    lines = raw.split('\n')
    # 去掉纯空白行，去掉明显注释行（以 # 或 ! 开头）
    cleaned = []
    for l in lines:
        s = l.strip()
        if not s: continue
        if s.startswith('#') or s.startswith('!'): continue
        # 替换制表符和逗号为空格
        s = re.sub(r'[\t,]', ' ', s)
        cleaned.append(s)

    # 尝试逐行解析浮点数对
    data_rows = []
    name = os.path.splitext(os.path.basename(filepath))[0]
    first_text = None
    for s in cleaned:
        parts = s.split()
        nums = []
        for p in parts:
            try: nums.append(float(p))
            except ValueError: pass
        if len(nums) >= 2:
            data_rows.append(nums[:2])
        else:
            if first_text is None:
                first_text = s  # 可能是标题行

    if len(data_rows) < 10:
        return {"error": f"坐标点太少 ({len(data_rows)} 个)，至少需要10个点才能构成翼型"}

    pts = np.array(data_rows)
    x, y = pts[:, 0], pts[:, 1]

    # 归一化 x 到 [0, 1]
    x_range = x.max() - x.min()
    if x_range < 0.01:
        return {"error": f"x 坐标范围太小 ({x_range:.4f})，无法构成翼型"}
    # 用 x 范围归一化（有些文件如 Clark Y 坐标未归一化）
    x_norm = x.max()
    if x_norm > 2.0 and x_norm < 1000:
        pts = pts / x_norm
        x, y = pts[:, 0], pts[:, 1]
    # 过滤归一化后的离群点（如 Clark Y 残留的 (1,1) 点）
    keep = (abs(y) < 0.6)
    if keep.sum() > 10:
        pts = pts[keep]; x, y = pts[:, 0], pts[:, 1]

    # 如果前几个点的 y 中位数为负（上表面应在 +y），翻转
    n_check = min(len(pts) // 4, 30)
    if n_check > 2 and np.median(y[1:n_check]) < -0.001:
        pts[:, 1] *= -1
        y = pts[:, 1]

    # 检测格式：Selig（x 在 [0,1] 范围内完整绕一圈）
    # 判断闭合性：首尾点 y 是否接近 0（后缘）
    te_tolerance = 0.05
    if (abs(y[0]) > te_tolerance or abs(y[-1]) > te_tolerance):
        # 可能首尾不闭合，尝试将点重排为闭合（从 TE 开始）
        # 找离 TE (x≈1, y≈0) 最近的点
        dist_to_te = np.sqrt((x - 1.0)**2 + y**2)
        te_idx = np.argmin(dist_to_te)
        if te_idx > 0 and te_idx < len(pts) - 1:
            # 旋转数组使 TE 在前
            pts = np.roll(pts, -te_idx, axis=0)
            x, y = pts[:, 0], pts[:, 1]

    # 最终校验
    thickness = float(y.max() - y.min())
    if thickness < 0.005:
        return {"error": f"翼型厚度太小 ({thickness:.4f})，可能解析错误"}
    if thickness > 0.5:
        return {"error": f"翼型厚度过大 ({thickness:.4f})，可能未归一化"}

    warnings = []
    if abs(y[0]) > 0.02 or abs(y[-1]) > 0.02:
        warnings.append("后缘不闭合，可能缺少后缘点")

    return {
        "coordinates": pts,
        "name": first_text if first_text else name,
        "format": "selig" if (x[0] > 0.5) else "lednicer",
        "n_points": len(pts),
        "thickness": thickness,
        "warnings": warnings,
    }


# ============================================================
# 翼型预览小图
# ============================================================

class AirfoilPreviewWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(90)
        self.setMaximumHeight(110)
        self.fig = Figure(figsize=(2.2, 1.5), dpi=80, facecolor='#1A2129')
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setParent(self)
        lay = QVBoxLayout(self); lay.setContentsMargins(0,0,0,0); lay.addWidget(self.canvas)
        self._draw_empty()

    def _draw_empty(self):
        self.fig.clear(); ax = self.fig.add_subplot(111)
        ax.set_facecolor('#1A2129')
        ax.set_xlim(0, 1); ax.set_ylim(-0.3, 0.3); ax.set_aspect('equal')
        ax.text(0.5, 0, "No airfoil loaded", ha='center', va='center', color='#8B98A5')
        ax.axis('off'); self.canvas.draw()

    def show_airfoil(self, pts, name="", warnings=None):
        self.fig.clear(); ax = self.fig.add_subplot(111)
        ax.set_facecolor('#1A2129')
        ax.plot(pts[:, 0], pts[:, 1], color='#3B9EFF', linewidth=1.5)
        ax.fill(pts[:, 0], pts[:, 1], alpha=0.15, color='#3B9EFF')
        ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(name, fontsize=8, color='#E6EDF3')
        if warnings:
            ax.text(0.5, -0.25, '(!) '+', '.join(warnings), ha='center', fontsize=6, color='#FF8C42')
        self.canvas.draw()

    def show_error(self, msg):
        self.fig.clear(); ax = self.fig.add_subplot(111)
        ax.set_facecolor('#1A2129')
        ax.text(0.5, 0, msg, ha='center', va='center', color='#FF8C42', fontsize=8)
        ax.set_xlim(0,1); ax.set_ylim(-0.3,0.3); ax.axis('off'); self.canvas.draw()


# ============================================================
# 翼型分析面板
# ============================================================

class AirfoilPanel(QWidget):
    def __init__(self):
        super().__init__()
        self._current_airfoil_geo = None  # 当前加载的 AirfoilGeometry
        self._current_airfoil_name = "0012"
        self._current_type = "naca"
        self._import_path = None           # 外部导入 .dat 文件路径（只存路径不存几何）
        self._last_polar = None            # 最近一次分析结果（供存档）
        self._last_inputs = None           # 最近一次分析输入（供存档）

        layout = QVBoxLayout(self)

        # ---- Airfoil input (3 modes) ----
        af_group = QGroupBox("Airfoil Input")
        af_layout = QVBoxLayout()

        self.af_tabs = QTabWidget()
        # Tab 1: NACA
        naca_w = QWidget(); naca_lay = QHBoxLayout(naca_w)
        naca_lay.addWidget(QLabel("NACA Code:"))
        self.naca_input = QLineEdit("0012")
        self.naca_input.setPlaceholderText("e.g. 0012, 2412, 23012")
        self.naca_input.textChanged.connect(self._on_naca_changed)
        naca_lay.addWidget(self.naca_input)
        self.af_tabs.addTab(naca_w, "NACA")

        # Tab 2: Library
        lib_w = QWidget(); lib_lay = QHBoxLayout(lib_w)
        lib_lay.addWidget(QLabel("Select:"))
        self.lib_combo = QComboBox()
        self.lib_combo.setMinimumWidth(200)
        self._refresh_library()
        self.lib_combo.currentTextChanged.connect(self._on_lib_changed)
        lib_lay.addWidget(self.lib_combo)
        self.af_tabs.addTab(lib_w, "Library")

        # Tab 3: Import
        ext_w = QWidget(); ext_lay = QHBoxLayout(ext_w)
        self.ext_path_label = QLabel(tr("no_file"))
        self.ext_path_label.setStyleSheet("color:gray;")
        ext_lay.addWidget(self.ext_path_label)
        self.ext_browse_btn = QPushButton(tr("browse"))
        self.ext_browse_btn.clicked.connect(self._on_import)
        ext_lay.addWidget(self.ext_browse_btn)
        self.ext_save_btn = QPushButton(tr("save_to_lib"))
        self.ext_save_btn.setEnabled(False)
        self.ext_save_btn.clicked.connect(self._on_save_to_lib)
        ext_lay.addWidget(self.ext_save_btn)
        self.af_tabs.addTab(ext_w, tr("tab_import"))

        self.af_tabs.currentChanged.connect(self._on_tab_changed)
        af_layout.addWidget(self.af_tabs)

        # 翼型预览
        self.preview = AirfoilPreviewWidget()
        af_layout.addWidget(self.preview)

        af_group.setLayout(af_layout)
        af_layout.setSpacing(8)
        af_layout.setContentsMargins(12, 12, 12, 12)
        layout.addWidget(af_group, stretch=0)
        self.af_group = af_group
        self.param_group = None  # set below

        # ---- Operating conditions ----
        param_group = QGroupBox("Conditions")
        form = QFormLayout()

        self.re_input = QDoubleSpinBox()
        self.re_input.setRange(1e4, 1e8); self.re_input.setValue(1_000_000)
        self.re_input.setDecimals(0); self.re_input.setSingleStep(100000)
        form.addRow("Reynolds Re:", self.re_input)

        self.a_min = QDoubleSpinBox(); self.a_min.setRange(-20, 30)
        self.a_min.setValue(-10); self.a_min.setSingleStep(1)
        form.addRow("Alpha min (deg):", self.a_min)
        self.a_max = QDoubleSpinBox(); self.a_max.setRange(-20, 30)
        self.a_max.setValue(15); self.a_max.setSingleStep(1)
        form.addRow("Alpha max (deg):", self.a_max)
        self.a_step = QDoubleSpinBox(); self.a_step.setRange(0.1, 5)
        self.a_step.setValue(0.5); self.a_step.setSingleStep(0.1)
        form.addRow("Alpha step (deg):", self.a_step)

        self.model_combo = QComboBox()
        self.model_combo.addItems(["large","xlarge","medium","small"])
        self.model_combo.setCurrentText("large")
        form.addRow("NF Model:", self.model_combo)

        form.setSpacing(8)
        form.setVerticalSpacing(4)
        form.setContentsMargins(12, 12, 12, 12)
        self.param_group = param_group
        param_group.setLayout(form)
        layout.addWidget(param_group, stretch=0)

        # ---- Run button ----
        self.run_btn = QPushButton("Run Analysis")
        self.run_btn.setObjectName("runBtn")
        self.run_btn.clicked.connect(self._on_run)
        layout.addWidget(self.run_btn, stretch=0)

        # ---- Results area (QScrollArea, fills width, min height prevents squash) ----
        self.canvas = FigureCanvasQTAgg(Figure())
        self.canvas.setMinimumHeight(750)
        self.canvas.setSizePolicy(
            self.canvas.sizePolicy().horizontalPolicy(),  # keep Expanding for width
            self.canvas.sizePolicy().verticalPolicy(),    # keep Expanding for height
        )
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setMaximumHeight(100)
        self.result_text.setPlaceholderText("Results will appear here...")

        result_widget = QWidget()
        result_widget.setMinimumHeight(860)  # canvas 750 + text ~100 + spacing
        result_layout = QVBoxLayout(result_widget)
        result_layout.setContentsMargins(0, 0, 0, 0)
        result_layout.setSpacing(8)
        result_layout.addWidget(self.canvas, stretch=3)
        result_layout.addWidget(self.result_text, stretch=0)

        from PySide6.QtWidgets import QScrollArea
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(result_widget)
        layout.addWidget(scroll, stretch=3)

        # initial load
        self._on_naca_changed()

    def _retranslate(self):
        self.af_group.setTitle(tr("airfoil_input"))
        self.af_tabs.setTabText(0, tr("tab_naca"))
        self.af_tabs.setTabText(1, tr("tab_library"))
        self.af_tabs.setTabText(2, tr("tab_import"))
        self.naca_input.setPlaceholderText(tr("naca_placeholder"))
        self.ext_browse_btn.setText(tr("browse"))
        self.ext_save_btn.setText(tr("save_to_lib"))
        self.param_group.setTitle(tr("conditions"))
        # update form labels
        form = self.param_group.layout()
        if form:
            labels = [tr("reynolds"), tr("alpha_min"), tr("alpha_max"), tr("alpha_step"), tr("nf_model")]
            for i, lbl in enumerate(labels):
                item = form.itemAt(i, QFormLayout.LabelRole)
                if item and item.widget():
                    item.widget().setText(lbl + " " if not lbl.endswith(":") else lbl)
        self.run_btn.setText(tr("run"))
        self.result_text.setPlaceholderText(tr("placeholder_result"))

    # ---- 内部方法 ----

    def _refresh_library(self):
        from paths import AIRFOIL_DIR as _lib_dir; lib_dir = _lib_dir
        files = sorted(glob.glob(os.path.join(lib_dir, "*.dat")))
        self.lib_combo.clear()
        self.lib_combo.addItem("-- Select airfoil --", "")
        for f in files:
            name = os.path.splitext(os.path.basename(f))[0]
            self.lib_combo.addItem(f"{name}  ({os.path.getsize(f)}B)", f)

    def _on_tab_changed(self, idx):
        self._current_type = ["naca","library","import"][idx]
        if idx == 0:
            self._on_naca_changed()
        elif idx == 1:
            self._on_lib_changed(self.lib_combo.currentText())

    def _on_naca_changed(self, _=None):
        code = self.naca_input.text().strip()
        if code and all(c.isdigit() for c in code) and len(code) >= 4:
            from geometry.airfoil import naca_airfoil
            try:
                geo = naca_airfoil(code)
                self._current_airfoil_geo = geo
                self._current_airfoil_name = geo.name
                self._current_type = "naca"
                self.preview.show_airfoil(geo.coordinates, geo.name)
                return
            except Exception:
                pass
        self._current_airfoil_geo = None
        self.preview._draw_empty()

    def _on_lib_changed(self, text):
        path = self.lib_combo.currentData()
        if path and os.path.exists(path):
            geo, name = self._load_and_validate(path)
            if geo is not None:
                self._current_airfoil_geo = geo
                self._current_airfoil_name = name
                self._current_type = "library"
                self.preview.show_airfoil(geo.coordinates, name)
            else:
                self._current_airfoil_geo = None
                self.preview._draw_empty()

    def _on_import(self):
        fpath, _ = QFileDialog.getOpenFileName(
            self, tr("select_file"), "", tr("file_filter")
        )
        if fpath:
            self._load_file(fpath, "import")

    def _load_and_validate(self, filepath):
        """从文件加载翼型并校验，返回 (AirfoilGeometry, name) 或弹窗后返回 (None, None)。"""
        from geometry.airfoil import dat_airfoil
        try:
            geo = dat_airfoil(filepath)
        except Exception as e:
            QMessageBox.warning(self, "Parse Error", f"{os.path.basename(filepath)}\n{e}")
            return None, None
        pts = geo.coordinates
        t = float(pts[:,1].max() - pts[:,1].min())
        if t < 0.005:
            QMessageBox.warning(self, "Validation Failed", f"Thickness too small ({t:.4f})")
            return None, None
        if t > 0.5:
            QMessageBox.warning(self, "Validation Failed", f"Thickness too large ({t:.2f}), may need normalization")
            return None, None
        if len(pts) < 10:
            QMessageBox.warning(self, "Validation Failed", f"Too few points ({len(pts)})")
            return None, None
        return geo, geo.name

    def _load_file(self, filepath, source_type):
        geo, name = self._load_and_validate(filepath)
        if geo is not None:
            self._current_airfoil_geo = geo
            self._current_airfoil_name = name
            self._current_type = source_type
            self.preview.show_airfoil(geo.coordinates, name)
            if source_type == "import":
                self._import_path = filepath
                self.ext_path_label.setText(os.path.basename(filepath))
                self.ext_path_label.setStyleSheet("color:#E6EDF3;")
                self.ext_save_btn.setEnabled(True)

    def _resolve_current_airfoil(self):
        tab_idx = self.af_tabs.currentIndex()
        if tab_idx == 0:
            code = self.naca_input.text().strip()
            if not code:
                QMessageBox.warning(self, tr("parse_err"), tr("input_naca_err"))
                return None, None
            from geometry.airfoil import naca_airfoil
            try:
                geo = naca_airfoil(code)
            except Exception as e:
                QMessageBox.warning(self, tr("parse_err"), f"{tr('input_naca_invalid')} {code}\n{e}")
                return None, None
            return geo, geo.name

        elif tab_idx == 1:
            path = self.lib_combo.currentData()
            if not path or not os.path.exists(path):
                QMessageBox.warning(self, tr("parse_err"), tr("input_lib_select"))
                return None, None
            return self._load_and_validate(path)

        else:
            if self._import_path is None:
                QMessageBox.warning(self, tr("parse_err"), tr("input_import_first"))
                return None, None
            return self._load_and_validate(self._import_path)

    def _on_save_to_lib(self):
        if self._import_path is None:
            QMessageBox.warning(self, tr("save_fail"), tr("save_no_file"))
            return
        name = os.path.splitext(os.path.basename(self._import_path))[0] + ".dat"
        from paths import AIRFOIL_DIR; dst = os.path.join(AIRFOIL_DIR, name)
        try:
            shutil.copy2(self._import_path, dst)
            QMessageBox.information(self, tr("save_ok"), tr("save_ok_msg") + dst)
            self._refresh_library()
        except Exception as e:
            QMessageBox.warning(self, tr("save_fail"), str(e))

    def _on_run(self):
        a_min = self.a_min.value(); a_max = self.a_max.value()
        a_step = self.a_step.value()
        if a_min >= a_max:
            QMessageBox.warning(self, tr("parse_err"), tr("input_alpha_range"))
            return
        if a_step <= 0:
            QMessageBox.warning(self, tr("parse_err"), tr("input_alpha_step"))
            return

        # 现场解析翼型（不信任缓存）
        geo, geo_name = self._resolve_current_airfoil()
        if geo is None:
            return  # _resolve_current_airfoil 已弹窗

        self.run_btn.setEnabled(False); self.run_btn.setText(tr("running"))
        QApplication.processEvents()
        try:
            alphas = np.arange(a_min, a_max + a_step/2, a_step)
            from solver.neuralfoil_solver import NeuralFoilSolver
            from analysis.polar_analysis import compute_polar
            from visualization.plot_polar import plot_polar
            solver = NeuralFoilSolver(model_size=self.model_combo.currentText())
            result = solver.solve(geometry=geo, alphas=alphas,
                                  Re=self.re_input.value())
            polar = compute_polar(result, min_confidence=0.3)

            main_win = self.window()
            base_fs = getattr(main_win, 'current_base_pt', 14)

            fig = plot_polar(
                analysis=polar,
                solver_name="NeuralFoil",
                Re=self.re_input.value(),
                save_path=None,
                show=False,
                figsize=(12, 8), dpi=100,
                fig=self.canvas.figure,
                airfoil_name=geo_name,
                base_fontsize=base_fs,
            )
            self.canvas.draw()

            self.result_text.setText(
                tr("best_ld").format(polar.best_LD, polar.best_LD_alpha) + "\n"
                + tr("zero_lift").format(polar.zero_lift_alpha, polar.stall_alpha) + "\n"
                + tr("lift_slope").format(polar.lift_slope) + "\n"
                + tr("cl_cd_range").format(polar.CL.max(), polar.CD.min())
            )

            # 暂存结果供存档
            self._last_polar = polar
            # data path for library/import modes
            if self._current_type == "library":
                data_path = (self.lib_combo.currentData() or "")
            elif self._current_type == "import":
                data_path = getattr(self, '_import_path', '') or ""
            else:
                data_path = ""

            self._last_inputs = {
                "airfoil_type": self._current_type,
                "airfoil_name": geo_name,
                "airfoil_code": self.naca_input.text().strip() if self._current_type == "naca" else "",
                "airfoil_path": data_path,
                "Re": self.re_input.value(),
                "alpha_min": a_min, "alpha_max": a_max, "alpha_step": a_step,
                "model_size": self.model_combo.currentText(),
            }
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
        finally:
            self.run_btn.setEnabled(True); self.run_btn.setText(tr("run"))


# ============================================================
# 字体设置对话框
# ============================================================

class FontDialog(QDialog):
    def __init__(self, current_family, current_size_key, parent=None):
        super().__init__(parent)
        self._current_size_key = current_size_key
        self.setWindowTitle(tr("font_title"))
        self.resize(380, 180)
        lay = QVBoxLayout(self)

        self.font_fam_label = QLabel(tr("font_family"))
        fam_lay = QHBoxLayout()
        fam_lay.addWidget(self.font_fam_label)
        self.font_combo = QFontComboBox()
        self.font_combo.setEditable(False)
        self.font_combo.setCurrentFont(QFont(current_family))
        fam_lay.addWidget(self.font_combo)
        lay.addLayout(fam_lay)

        self.font_size_label = QLabel(tr("font_size"))
        self.size_lay = QHBoxLayout()
        self.size_lay.addWidget(self.font_size_label)
        self.size_radios = {}
        self._build_size_radios()
        lay.addLayout(self.size_lay)
        lay.addSpacing(8)

        btn_lay = QHBoxLayout()
        self.apply_btn = QPushButton(tr("btn_apply")); self.apply_btn.clicked.connect(self.accept)
        self.cancel_btn = QPushButton(tr("btn_cancel")); self.cancel_btn.clicked.connect(self.reject)
        btn_lay.addStretch(); btn_lay.addWidget(self.apply_btn); btn_lay.addWidget(self.cancel_btn)
        lay.addLayout(btn_lay)

    def _build_size_radios(self):
        for rb in list(self.size_radios.values()):
            self.size_lay.removeWidget(rb); rb.deleteLater()
        self.size_radios.clear()
        for key in ["小", "中", "大"]:
            label = f"{tr(f'lang_{key}')} ({FONT_SIZES[key]}pt)"
            rb = QRadioButton(label)
            if key == self._current_size_key: rb.setChecked(True)
            self.size_radios[key] = rb
            self.size_lay.addWidget(rb)

    def _retranslate(self):
        self.setWindowTitle(tr("font_title"))
        self.font_fam_label.setText(tr("font_family"))
        self.font_size_label.setText(tr("font_size"))
        self.apply_btn.setText(tr("btn_apply"))
        self.cancel_btn.setText(tr("btn_cancel"))
        self._build_size_radios()

    def selected_family(self):
        return self.font_combo.currentFont().family()

    def selected_size_key(self):
        for key, rb in self.size_radios.items():
            if rb.isChecked():
                return key
        return "中"


# ============================================================
# 占位面板
# ============================================================

class PlaceholderPanel(QWidget):
    def __init__(self, name):
        super().__init__()
        lay = QVBoxLayout(self)
        self.lb = QLabel(f"<h2>{name}</h2><p>{tr('wip')}</p>")
        self.lb.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.lb)

    def _retranslate(self):
        pass  # placeholder, text is set at construction


# ============================================================
# 主窗口
# ============================================================

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(tr("window_title"))
        self.resize(1400, 850)

        self.current_base_pt = 15  # 当前基准字号（默认"中"=15pt）

        # Menu bar
        menubar = self.menuBar()
        file_menu = menubar.addMenu("文件" if load_lang() == "zh" else "File")
        save_action = QAction("保存分析…" if load_lang() == "zh" else "Save Analysis...", self)
        save_action.triggered.connect(self._on_save_session)
        file_menu.addAction(save_action)
        open_action = QAction("打开分析…" if load_lang() == "zh" else "Open Analysis...", self)
        open_action.triggered.connect(self._on_load_session)
        file_menu.addAction(open_action)

        self.settings_menu = menubar.addMenu(tr("settings"))
        font_action = QAction(tr("font_menu"), self)
        font_action.triggered.connect(self._on_font_settings)
        self.settings_menu.addAction(font_action)

        lang_menu = self.settings_menu.addMenu(tr("lang_menu"))
        self.lang_zh_action = QAction(tr("lang_zh"), self)
        self.lang_zh_action.triggered.connect(lambda: self._on_lang("zh"))
        lang_menu.addAction(self.lang_zh_action)
        self.lang_en_action = QAction(tr("lang_en"), self)
        self.lang_en_action.triggered.connect(lambda: self._on_lang("en"))
        lang_menu.addAction(self.lang_en_action)

        central = QWidget(); self.setCentralWidget(central)
        hbox = QHBoxLayout(central)

        self.nav = QTreeWidget(); self.nav.setHeaderLabel(tr("nav_header"))
        self.nav.setMinimumWidth(220); self.nav.setMaximumWidth(280)
        self._build_nav()

        self.nav.itemClicked.connect(self._on_nav)
        hbox.addWidget(self.nav)

        right = QVBoxLayout()
        self.stack = QWidget(); self.stack_layout = QVBoxLayout(self.stack)
        self.stack_layout.setContentsMargins(0,0,0,0)
        right.addWidget(self.stack, stretch=1)
        hbox.addLayout(right, stretch=1)

        self._panels = {
            "airfoil_analysis": AirfoilPanel(),
            "batch_screening": BatchScreeningPanel(),
            "wing_vlm": WingVLMPanel(),
            "wing_strip": WingStripPanel(),
            "wing_sizing": WingSizingPanel(),
            "prop_bemt": PropBEMTPanel(),
            "prop_screen": PropScreenPanel(),
            "prop_design": PropDesignPanel(),
        }
        self._show_panel("airfoil_analysis")

    def _on_nav(self, item, col):
        key = item.data(0, Qt.UserRole)
        if key: self._show_panel(key)

    def _airfoil_panel(self):
        return self._panels.get("airfoil_analysis")

    def _on_save_session(self):
        p = self._airfoil_panel()
        if p is None or p._last_polar is None:
            QMessageBox.warning(self, tr("session_error"), tr("session_no_data"))
            return
        fpath, _ = QFileDialog.getSaveFileName(
            self, tr("session_save_title"), "", tr("session_filter")
        )
        if not fpath: return
        from gui.session_io import save_session
        save_session(fpath, p._last_inputs, p._last_polar)
        QMessageBox.information(self, tr("session_saved"), tr("session_saved_msg") + fpath)

    def _on_load_session(self):
        fpath, _ = QFileDialog.getOpenFileName(
            self, tr("session_open_title"), "", tr("session_filter")
        )
        if not fpath: return
        from gui.session_io import load_session
        try:
            inputs, polar = load_session(fpath)
        except Exception as e:
            QMessageBox.critical(self, tr("session_error"), str(e))
            return

        p = self._airfoil_panel()
        if p is None: return
        # 恢复输入
        at = inputs.get("airfoil_type", "naca")
        p._current_type = at
        if at == "naca":
            p.af_tabs.setCurrentIndex(0)
            p.naca_input.setText(inputs.get("airfoil_code", "0012"))
            p._current_airfoil_geo = None  # 仅用于预览标记
        elif at == "library":
            p.af_tabs.setCurrentIndex(1)
            path = inputs.get("airfoil_path", "")
            if path and os.path.exists(path):
                # 尝试从内置库匹配
                for i in range(p.lib_combo.count()):
                    if p.lib_combo.itemData(i) == path:
                        p.lib_combo.setCurrentIndex(i)
                        break
        elif at == "import":
            p.af_tabs.setCurrentIndex(2)
            p._import_path = inputs.get("airfoil_path", "")
            if p._import_path:
                p.ext_path_label.setText(os.path.basename(p._import_path))
                p.ext_path_label.setStyleSheet("color:black;")
                p.ext_save_btn.setEnabled(True)

        p.re_input.setValue(inputs.get("Re", 1e6))
        p.a_min.setValue(inputs.get("alpha_min", -10))
        p.a_max.setValue(inputs.get("alpha_max", 15))
        p.a_step.setValue(inputs.get("alpha_step", 0.5))
        idx = p.model_combo.findText(inputs.get("model_size", "large"))
        if idx >= 0: p.model_combo.setCurrentIndex(idx)

        # 用存档结果画图（不重新算）
        from visualization.plot_polar import plot_polar
        main_win = self.window()
        base_fs = getattr(main_win, 'current_base_pt', 14)
        fig = plot_polar(
            analysis=polar,
            solver_name="NeuralFoil",
            Re=inputs.get("Re", 1e6),
            save_path=None, show=False,
            figsize=(12, 8), dpi=100,
            fig=p.canvas.figure,
            airfoil_name=inputs.get("airfoil_name", ""),
            base_fontsize=base_fs,
        )
        p.canvas.draw()
        p.result_text.setText(
            tr("best_ld").format(polar.best_LD, polar.best_LD_alpha) + "\n"
            + tr("zero_lift").format(polar.zero_lift_alpha, polar.stall_alpha) + "\n"
            + tr("lift_slope").format(polar.lift_slope) + "\n"
            + tr("cl_cd_range").format(polar.CL.max(), polar.CD.min())
        )
        p._last_polar = polar
        p._last_inputs = inputs

    def _on_lang(self, lang):
        save_lang(lang)
        self._retranslate()
        for w in self.findChildren(QWidget):
            if hasattr(w, '_retranslate'):
                w._retranslate()

    def _retranslate(self):
        self.setWindowTitle(tr("window_title"))
        self.nav.setHeaderLabel(tr("nav_header"))
        self.settings_menu.setTitle(tr("settings"))
        # find font action and update
        for a in self.settings_menu.actions():
            if a.text() in (tr("font_menu", "en"), tr("font_menu", "zh"), "Font..."):
                a.setText(tr("font_menu"))
        self.lang_zh_action.setText(tr("lang_zh"))
        self.lang_en_action.setText(tr("lang_en"))
        # rebuild navigation with current language
        self._build_nav()

    def _build_nav(self):
        self.nav.clear()
        af = QTreeWidgetItem([tr("nav_airfoil")])
        a = QTreeWidgetItem([tr("nav_polar")]); a.setData(0, Qt.UserRole, "airfoil_analysis")
        af.addChild(a)
        b = QTreeWidgetItem([tr("nav_batch_screen")]); b.setData(0, Qt.UserRole, "batch_screening")
        af.addChild(b)
        s = QTreeWidgetItem([tr("nav_sizing")]); s.setDisabled(True); af.addChild(s)
        af.setExpanded(True); self.nav.addTopLevelItem(af)

        wing = QTreeWidgetItem([tr("nav_wing")])
        vlm = QTreeWidgetItem([tr("nav_vlm")]); vlm.setData(0, Qt.UserRole, "wing_vlm")
        wing.addChild(vlm)
        strip = QTreeWidgetItem([tr("nav_strip")]); strip.setData(0, Qt.UserRole, "wing_strip")
        wing.addChild(strip)
        sizing = QTreeWidgetItem([tr("nav_wing_sizing")])
        sizing.setData(0, Qt.UserRole, "wing_sizing")
        wing.addChild(sizing)
        wing.setExpanded(True); self.nav.addTopLevelItem(wing)

        prop = QTreeWidgetItem([tr("nav_prop")])
        bemt = QTreeWidgetItem([tr("nav_bemt")])
        bemt.setData(0, Qt.UserRole, "prop_bemt")
        prop.addChild(bemt)
        screen = QTreeWidgetItem([tr("nav_prop_screen")])
        screen.setData(0, Qt.UserRole, "prop_screen")
        prop.addChild(screen)
        design = QTreeWidgetItem([tr("nav_prop_design")])
        design.setData(0, Qt.UserRole, "prop_design")
        prop.addChild(design)
        for k in ["nav_stl"]:
            it = QTreeWidgetItem([tr(k)]); it.setDisabled(True); prop.addChild(it)
        prop.setExpanded(True); self.nav.addTopLevelItem(prop)

    def _on_font_settings(self):
        dlg = FontDialog(
            current_family=QFont().family(),
            current_size_key=[k for k, v in FONT_SIZES.items() if v == self.current_base_pt][0]
                          if self.current_base_pt in FONT_SIZES.values() else "中",
            parent=self,
        )
        if dlg.exec() == QDialog.Accepted:
            family = dlg.selected_family()
            size_key = dlg.selected_size_key()
            base_pt = FONT_SIZES[size_key]
            self.current_base_pt = base_pt
            save_font_settings(family, size_key)
            apply_style(QApplication.instance(), font_family=family, base_pt=base_pt)

    def _show_panel(self, key):
        for i in reversed(range(self.stack_layout.count())):
            w = self.stack_layout.itemAt(i).widget()
            if w: w.setParent(None)
        self.stack_layout.addWidget(self._panels.get(key, PlaceholderPanel(key)))


def main():
    import signal
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # 允许 Ctrl+C 关闭
    app = QApplication(sys.argv); app.setStyle('Fusion')
    family, base_pt = load_font_settings()
    apply_style(app, font_family=family, base_pt=base_pt)
    win = MainWindow()
    win.current_base_pt = base_pt  # 初始字号写入主窗口
    win.show(); sys.exit(app.exec())

if __name__ == "__main__":
    main()
