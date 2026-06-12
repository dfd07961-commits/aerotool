# AeroTool — Aerodynamic Analysis Toolkit

**AeroTool** is an open-source aerodynamic analysis and design tool for airfoils, wings, and propellers. It provides both CLI and GUI interfaces, powered by NeuralFoil, Vortex Lattice Method (VLM), and Blade Element Momentum Theory (BEMT).

## Features

### Airfoil Analysis
- NACA 4/5-digit generation & `.dat` file loading (Selig format)
- 2D polar analysis via **NeuralFoil** (physics-informed neural network, 10–1000× faster than XFOIL)
- Auto-computed metrics: L/D, zero-lift angle, stall angle, lift slope
- Batch screening — rank dozens of airfoils by L/D, max Cl, min Cd

### 3D Wing Analysis
- **VLM (Vortex Lattice Method)** — inviscid 3D wing solver
- **Strip Theory** — VLM + NeuralFoil viscous correction (CDi + CDv)
- Supports sweep, taper, twist
- Spanwise lift distribution with elliptical comparison
- 3D visualization with PyVista (flat panel or solid airfoil lofting)
- STL export

### Propeller Analysis & Design
- **BEMT (Blade Element Momentum Theory)** — thrust, torque, efficiency
- Advance ratio sweep (CT/CP/η vs J curves)
- **Batch screening** — scan D × B combinations with thrust/power constraints
- **Auto-optimizer** — automatic chord + hub ratio search with ideal twist design
- 3D preview via PyVista (watertight solid: blades + hub + mounting hole)
- STL export (trimesh + manifold3d boolean operations)

### Bidirectional Sizing
- Fixed airfoil → sweep chord or span to meet target lift
- Fixed size → scan Re to find best airfoil

### GUI
- PySide6 desktop application with Chinese/English localization
- 8 functional panels across 3 categories
- Session save/load, font settings, language switching

## Installation

```bash
pip install numpy scipy matplotlib aerosandbox neuralfoil pyvista trimesh pyside6
```

Optional for STL export with robust boolean operations:
```bash
pip install manifold3d
```

## Quick Start

### CLI

```bash
# Analyze NACA 2412 airfoil
python main.py --airfoil 2412 --Re 1000000

# 3D wing VLM analysis
python main_wing.py --span 10 --chord 1 --alpha 5

# Propeller BEMT analysis
python main_prop.py --R 0.5 --rpm 8000 --V 25 --airfoil clarky

# Batch airfoil screening
python batch.py --Re 1000000 --top 10

# Propeller auto-design
python main_prop_design.py --D 0.5 --B 2 --rpm 6000 --V 0 --mode thrust
```

### GUI

```bash
python -m gui.app
```

## Architecture

```
AeroTool/
├── geometry/          # Layer 1: Geometry definitions
│   ├── airfoil.py         AirfoilGeometry, NACA generator, .dat loader
│   ├── wing.py            WingGeometry (sweep, taper, twist)
│   └── propeller.py       PropellerGeometry, BladeElement
├── solver/            # Layer 2: Aerodynamic solvers
│   ├── neuralfoil_solver.py  2D airfoil (NeuralFoil)
│   ├── vlm_solver.py         3D wing (Vortex Lattice Method)
│   ├── strip_theory_solver.py VLM + NeuralFoil viscous correction
│   ├── bemt_solver.py        Propeller (Blade Element Momentum Theory)
│   ├── prop_designer.py      Optimal twist design
│   └── base.py               Abstract base classes
├── analysis/          # Layer 3: Post-processing
│   ├── polar_analysis.py     Airfoil polar metrics
│   ├── screener.py           Batch airfoil screening
│   ├── size_sweeper.py       Chord/span sweep for target lift
│   ├── prop_screener.py      Propeller D×B screening
│   └── prop_optimizer.py     Auto chord+hub ratio optimization
├── visualization/     # Layer 4: Plotting & export
│   ├── plot_polar.py         2D airfoil charts
│   ├── plot_wing.py          Wing spanwise / CL-α plots
│   ├── plot_wing_3d.py       PyVista 3D wing visualization
│   ├── plot_propeller.py     Propeller performance / radial / alpha plots
│   ├── plot_prop_screen.py   Screening heatmaps
│   └── export_stl.py         Wing & propeller STL export
├── gui/               # PySide6 GUI
│   ├── app.py                Main window + navigation
│   ├── batch_panel.py        Batch airfoil screening
│   ├── wing_vlm_panel.py     VLM wing analysis
│   ├── wing_strip_panel.py   Strip theory viscous analysis
│   ├── wing_sizing_panel.py  Bidirectional sizing
│   ├── prop_bemt_panel.py    BEMT propeller analysis
│   ├── prop_screen_panel.py  Propeller batch screening
│   ├── prop_design_panel.py  Auto-optimizer + 3D preview + STL
│   ├── lang.py               Chinese/English i18n
│   └── style.py              Theme & font settings
├── data/airfoils/     # 40+ airfoil .dat files (NACA, Eppler, Selig, MH)
├── outputs/           # Default output directory
├── paths.py           # Centralized path configuration
├── main.py            # CLI: airfoil analysis
├── main_wing.py       # CLI: 3D wing VLM/strip theory
├── main_prop.py       # CLI: propeller BEMT
├── main_sizing.py     # CLI: bidirectional sizing
├── main_prop_screen.py # CLI: propeller batch screening
├── main_prop_design.py # CLI: propeller optimal design
└── batch.py           # CLI: batch airfoil screening
```

## Design Principles

1. **Strict layering** — geometry → solver → analysis → visualization. GUI never performs aerodynamic calculations.
2. **Unicode-safe** — all output wrapped in `io.TextIOWrapper` for Windows GBK compatibility.
3. **i18n** — all user-visible text goes through `tr(key)`.
4. **Chinese-commented** — code comments in Chinese for domestic learners; architecture insert-point markers for extensions.

## License

MIT
