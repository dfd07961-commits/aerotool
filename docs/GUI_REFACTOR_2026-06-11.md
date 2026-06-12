# GUI refactor — 2026-06-11

## 问题

`AirfoilPanel._on_run()` 用 `self._current_airfoil_geo` / `self._current_airfoil_name`
两个缓存属性做计算和标题，但这两个属性只在预览回调里更新。当输入变化未正常触发回调时，
缓存与界面当前输入脱钩 → "输入框是翼型A，结果算的是翼型B"。

## 改动文件

**仅 `gui/app.py`**，未动任何其他文件。

## 新增方法

### `_resolve_current_airfoil()`

根据当前激活的输入 tab 现场解析翼型，返回 `(AirfoilGeometry, name)` 或 `(None, None)`。
三个 tab 分支：

- **NACA**：读 `self.naca_input.text()` → `naca_airfoil(code)`
- **内置库**：读 `self.lib_combo.currentData()` → `_load_and_validate(path)`
- **外部导入**：读 `self._import_path` → `_load_and_validate(path)`（不再读缓存几何）

### `_load_and_validate(filepath)`

从 `.dat` 文件加载并校验：厚度过小/过大、点数过少均弹窗 + return None。

### `__init__` 新增属性

`self._import_path = None` — 只存路径字符串，不存解析后的几何。

## 修改的方法

### `_on_run()`

- 删除了对 `self._current_airfoil_geo` 的缓存信任
- 改为调用 `self._resolve_current_airfoil()` 现场获取 `geo, geo_name`
- 解析失败直接 return（Resolver 内部已弹窗）
- `solver.solve(geometry=geo)` 和 `plot_polar(airfoil_name=geo_name)` 用局部变量

### `_load_file(filepath, source_type)`

- 复用 `_load_and_validate(filepath)` 做解析+校验
- 外部导入时只存 `self._import_path = filepath`，不再缓存几何

### `_on_lib_changed(text)`

- 复用 `_load_and_validate(path)` 做解析+校验

## 同时完成的架构修复（上一轮）

`_on_run()` 的 inline 画图改为调用 `visualization/plot_polar.plot_polar(...)`，
`plot_polar` 签名新增 `fig=None` / `airfoil_name=""` / `save_path=None` 三个参数，
GUI 传 `fig=self.canvas.figure` 实现嵌入，CLI 传 `fig=None` 走原有 save/show 逻辑。
