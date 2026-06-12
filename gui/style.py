"""
AeroTool 全局视觉样式
=====================
深色分层色板 + QSS 模板 + apply_style() 入口。
"""

# ── 色板 ──────────────────────────────────────────────
COLORS = {
    "bg":            "#0F1419",   # 整体背景
    "card":          "#1A2129",   # 卡片 / 面板
    "input":         "#232C36",   # 输入框内层
    "border":        "#2E3A45",   # 边框
    "text_primary":  "#E6EDF3",   # 主文字
    "text_secondary":"#8B98A5",   # 次要文字 / 标签
    "accent":        "#3B9EFF",   # 强调：导航高亮 / 主按钮 / 数据高亮
    "warning":       "#FF8C42",   # 警示
}


# ── QSS 模板 ───────────────────────────────────────────
# {font_family} 和各级 {base_pt} 派生字号在 apply_style() 里填充

STYLE_TEMPLATE = r"""
/* ===== 全局 ===== */
QWidget {{
    background-color: {bg};
    color: {text_primary};
    font-family: "{font_family}";
    font-size: {body_pt}pt;
}}
QMainWindow {{
    background-color: {bg};
}}

/* ===== 树形导航 QTreeWidget ===== */
QTreeWidget {{
    background-color: {card};
    border: 1px solid {border};
    border-radius: 8px;
    padding: 8px;
    outline: none;
}}
QTreeWidget::item {{
    padding: 6px 8px;
    border-radius: 4px;
    color: {text_secondary};
}}
QTreeWidget::item:hover {{
    background-color: {input};
    color: {text_primary};
}}
QTreeWidget::item:selected {{
    background-color: {input};
    color: {text_primary};
    border-left: 3px solid {accent};
    padding-left: 5px;
}}
QHeaderView::section {{
    background-color: {card};
    color: {text_secondary};
    border: none;
    padding: 4px 8px;
    font-weight: bold;
    font-size: {title_pt}pt;
}}

/* ===== 分区 QGroupBox（卡片）===== */
QGroupBox {{
    background-color: {card};
    border: 1px solid {border};
    border-radius: 8px;
    margin-top: 8px;
    padding: 8px;
    padding-top: 14px;
    font-weight: bold;
    font-size: {title_pt}pt;
    color: {text_primary};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}}

/* ===== 标签页 QTabWidget ===== */
QTabWidget::pane {{
    background-color: {card};
    border: 1px solid {border};
    border-radius: 8px;
    padding: 8px;
}}
QTabBar::tab {{
    background-color: {input};
    color: {text_secondary};
    border: 1px solid {border};
    border-radius: 6px;
    padding: 6px 14px;
    margin-right: 4px;
    font-size: {label_pt}pt;
}}
QTabBar::tab:hover {{
    background-color: {border};
    color: {text_primary};
}}
QTabBar::tab:selected {{
    background-color: {accent};
    color: #FFFFFF;
    border-color: {accent};
}}

/* ===== 按钮 QPushButton ===== */
QPushButton {{
    background-color: {input};
    color: {text_primary};
    border: 1px solid {border};
    border-radius: 6px;
    padding: 6px 16px;
    font-size: {body_pt}pt;
}}
QPushButton:hover {{
    background-color: {border};
}}
QPushButton:pressed {{
    background-color: {accent};
    color: #FFFFFF;
}}
QPushButton:disabled {{
    background-color: {card};
    color: {text_secondary};
    border-color: {border};
}}
QPushButton#runBtn {{
    background-color: {accent};
    color: #FFFFFF;
    font-weight: bold;
    font-size: {body_pt}pt;
    padding: 6px 20px;
    border: none;
}}
QPushButton#runBtn:hover {{
    background-color: #5CB0FF;
}}
QPushButton#runBtn:pressed {{
    background-color: #2A8AE8;
}}
QPushButton#runBtn:disabled {{
    background-color: {input};
    color: {text_secondary};
}}

/* ===== 输入控件 ===== */
QLineEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {input};
    color: {text_primary};
    border: 1px solid {border};
    border-radius: 6px;
    padding: 3px 10px;
    min-height: 18px;
    font-size: {body_pt}pt;
    selection-background-color: {accent};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {accent};
}}

/* ===== 下拉框 QComboBox ===== */
QComboBox {{
    background-color: {input};
    color: {text_primary};
    border: 1px solid {border};
    border-radius: 6px;
    padding: 5px 10px;
    font-size: {body_pt}pt;
}}
QComboBox:hover {{ border-color: {text_secondary}; }}
QComboBox:focus {{ border-color: {accent}; }}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 24px;
    border-left: 1px solid {border};
}}
QComboBox QAbstractItemView {{
    background-color: {input};
    color: {text_primary};
    selection-background-color: {accent};
    border: 1px solid {border};
    border-radius: 4px;
    padding: 4px;
}}

/* ===== 结果文字区 QTextEdit ===== */
QTextEdit {{
    background-color: {input};
    color: {text_primary};
    border: 1px solid {border};
    border-radius: 8px;
    padding: 10px;
    font-family: "Consolas", "Courier New", monospace;
    font-size: {mono_pt}pt;
}}

/* ===== 滚动条 ===== */
QScrollBar:vertical {{
    background: {card};
    width: 12px;
    border-radius: 6px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: #3E4A55;
    border-radius: 6px;
    min-height: 40px;
}}
QScrollBar::handle:vertical:hover {{
    background: {accent};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{
    background: {card};
    height: 12px;
    border-radius: 6px;
}}
QScrollBar::handle:horizontal {{
    background: #3E4A55;
    border-radius: 6px;
    min-width: 40px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {accent};
}}
/* ===== 列表勾选框 ===== */
QListWidget::indicator {{
    width: 16px; height: 16px;
    border: 2px solid {border};
    border-radius: 3px;
    background-color: {card};
}}
QListWidget::indicator:checked {{
    background-color: {accent};
    border-color: {accent};
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}

/* ===== 提示框 QMessageBox ===== */
QMessageBox {{
    background-color: {card};
}}
QMessageBox QLabel {{
    color: {text_primary};
    font-size: {body_pt}pt;
}}
"""


# ── 字号档 ──────────────────────────────────────────

FONT_SIZES = {"小": 10, "中": 15, "大": 20}

# ── QSettings 持久化 ─────────────────────────────────

def _settings():
    from PySide6.QtCore import QSettings
    return QSettings("AeroTool", "AeroTool")

def load_font_settings():
    s = _settings()
    family = s.value("font_family", "Microsoft YaHei")
    size_key = s.value("font_size_key", "中")
    if size_key not in FONT_SIZES:
        size_key = "中"
    return family, FONT_SIZES[size_key]

def save_font_settings(family, size_key):
    s = _settings()
    s.setValue("font_family", family)
    s.setValue("font_size_key", size_key)

# ── apply_style ──────────────────────────────────────

def apply_style(app, font_family="Microsoft YaHei", base_pt=14):
    scale = {
        "title_pt": int(base_pt * 1.15),
        "label_pt": int(base_pt * 0.9),
        "body_pt":  base_pt,
        "mono_pt":  base_pt,
    }
    qss = STYLE_TEMPLATE.format(
        font_family=font_family,
        **scale,
        **COLORS,
    )
    app.setStyleSheet(qss)
    return base_pt
