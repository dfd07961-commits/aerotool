# AeroTool 未完成清单

> 根据代码扫描生成，按优先级排列。共 **7 大类、27 项**。

---

## 一、GUI 面板（高优先级 — CLI 已有功能，GUI 未接入）

### 推进系统面板
- [ ] **BEMT 分析面板** — `solver/bemt_solver.py` 已完整实现，但 GUI 导航 `nav_bemt` 仍被禁用。需新建 `gui/bemt_panel.py`
- [ ] **螺旋桨筛选面板** — `analysis/prop_screener.py` 已完整实现，但 GUI 导航 `nav_prop_screen` 仍被禁用。需新建 `gui/prop_screen_panel.py`
- [ ] **螺旋桨设计面板** — `solver/prop_designer.py` 已完整实现，但 GUI 导航 `nav_prop_design` 仍被禁用。需新建 `gui/prop_design_panel.py`

### 输出面板
- [ ] **STL 导出面板** — `visualization/export_stl.py` 已完整实现，但 GUI 导航 `nav_stl` 仍被禁用。需新建 `gui/stl_panel.py`
- [ ] **3D 显示面板** — `visualization/plot_wing_3d.py` 已实现，但 GUI 导航 `nav_3d` 仍被禁用。需新建 `gui/view3d_panel.py`

### 分析面板
- [ ] **翼型尺寸扫描面板** — `analysis/size_sweeper.py` 已完整实现，但 GUI 导航 `nav_sizing` 仍被禁用。需新建 `gui/sizing_panel.py`
- [ ] **机翼尺寸设计面板** — `nav_wing_sizing` 仍被禁用，CLI `main_sizing.py` 已实现。需新建 `gui/wing_sizing_panel.py`

---

## 二、架构重构（中优先级 — 让代码更规范）

- [ ] **求解器统一基类** — `BEMTSolver`、`VLMSolver`、`StripTheorySolver`、`PropellerDesigner` 均未继承 `BaseSolver`，各自返回自定义 dict 而非 `AeroResult`。重构后输出格式统一，方便 GUI 复用
- [ ] **`solver/__init__.py` 补全导出** — 当前只导出 `NeuralFoilSolver`，缺少 `BEMTSolver`、`VLMSolver`、`StripTheorySolver`、`PropellerDesigner`
- [ ] **`analysis/__init__.py` 补全导出** — 缺少 `PropScreener`、`sweep_chord`、`sweep_span_for_lift` 等
- [ ] **`visualization/__init__.py` 补全导出** — 缺少 3D 机翼、螺旋桨性能曲线、STL 导出等函数

---

## 三、模块级 sys.path（低优先级 — 代码卫生）

多处子模块在模块级别调用 `sys.path.insert(0, ...)`，属于反模式：

- [ ] 移除 `solver/bemt_solver.py` 第 40 行的 `sys.path.insert`
- [ ] 移除 `solver/strip_theory_solver.py` 第 30 行的 `sys.path.insert`
- [ ] 移除 `solver/vlm_solver.py` 第 28 行的 `sys.path.insert`
- [ ] 移除 `solver/prop_designer.py` 第 21 行的 `sys.path.insert`
- [ ] 移除 `analysis/prop_screener.py` 第 22 行的 `sys.path.insert`
- [ ] 移除 `analysis/size_sweeper.py` 第 18 行的 `sys.path.insert`

---

## 四、会话持久化（中优先级 — 目前只保存翼型分析结果）

- [ ] 支持批量筛选结果保存/恢复
- [ ] 支持 VLM 机翼分析结果保存/恢复
- [ ] 支持条带理论结果保存/恢复
- [ ] 支持螺旋桨分析结果保存/恢复

---

## 五、新功能（低优先级 — CLI 无，GUI 也无）

- [ ] **XFOIL 集成** — `solver/base.py` 中有注释掉的 `XFoilSolver` 模板，需要对接 XFOIL 可执行文件
- [ ] **UIUC 在线翼型库下载** — `geometry/airfoil.py` 中有注释掉的 `uiuc_airfoil()` 下载函数
- [ ] **非线性弦长/桨距分布** — `geometry/propeller.py` 注释中标注的未来扩展点
- [ ] **多翼型剖面螺旋桨** — `geometry/propeller.py` 注释中标注
- [ ] **eVTOL 多工况螺旋桨筛选** — `analysis/prop_screener.py` 注释中标注的未来扩展

---

## 六、GUI 细节修复（低优先级）

- [ ] `gui/app.py` 第 731 行硬编码 `color:black`，不适配暗色主题，应改用主题变量
- [ ] `gui/lang.py` 中 `nav_batch` 键未被使用（代码用的是 `nav_batch_screen`），应清理
- [ ] 批量筛选面板导航标签仍标注 "(WIP)"，实际上已完成，应去掉

---

## 七、测试 & 文档（低优先级）

- [ ] 项目无 `tests/` 目录，需添加单元测试
- [ ] `docs/PROJECT_STATUS.py` 内容部分过时，需更新
