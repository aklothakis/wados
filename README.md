# WADOS — Waverider Aerodynamic Design & Optimization System

[![tests](https://github.com/aklothakis/wados/actions/workflows/tests.yml/badge.svg)](https://github.com/aklothakis/wados/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A PyQt5 desktop application for parametric design, aerodynamic analysis, and
multi-objective optimization of hypersonic waveriders. WADOS is a hub: each
waverider design method plugs in as its own tab, sharing a common 3-D
visualization, mesh export, and aero-evaluation backbone.

---

## Quick start

```bash
git clone https://github.com/aklothakis/wados.git
cd wados
pip install -r requirements.txt
python waverider_gui.py
```

Verify the install:

```bash
python check_setup.py
pytest pysagas/tests/ waverider_generator/tests/
```

Optional dependencies (each silently degrades when absent — the GUI
checks at import time):

| Package      | Enables                                                       |
|--------------|---------------------------------------------------------------|
| `gmsh`       | High-quality surface meshing for the aero solver              |
| `torch`      | PyTorch surrogate models in the surrogate / off-design tabs   |
| `anthropic`  | Claude AI assistant tab                                       |
| `python-docx`| Report export                                                 |

---

## Methods

WADOS ships with the following waverider design methods. Each method has
its own tab in the GUI; switch between them from the top tab bar.

### Mature

| Tab                    | Method                                                                                  |
|------------------------|-----------------------------------------------------------------------------------------|
| **OC Waverider**       | Osculating-cone, Taylor–Maccoll conical-flow design point.                              |
| **Cone-derived (SHADOW)** | Polynomial leading edge projected onto a conical shock; gradient-based optimizer.   |
| **Planar Waverider**   | 9-parameter analytical model (Jessen et al. 2026) with closed-form aero evaluation.     |
| **Liu 2019 Waverider** | Variable-Mach osculating flowfield (Liu et al. 2019): the design Mach number varies along the span. |

### Experimental / research

These tabs are wired into the GUI but their APIs are not stable. Use with
the understanding that defaults and outputs may change between revisions.

| Tab                          | Method                                                                |
|------------------------------|-----------------------------------------------------------------------|
| **Multi-Mach Hunter**        | Surrogate-driven multi-Mach design exploration.                       |
| **Off-design Surrogate**     | Pre-trained NN surrogate for off-design coefficient prediction.       |

---

## Pipeline overview

```
 GUI tab  →  geometry generator  →  Mesh (STL)  →  PySAGAS aero  →  CL, CD, L/D, Cm
                       ↓
                   STEP / STL export (CadQuery)
                       ↓
                   NSGA-II optimization (pymoo)  /  surrogate ensemble
```

- **Geometry generators**: `waverider_generator/` (osculating cone) and the
  standalone modules `shadow_waverider.py` (cone-derived),
  `planar_waverider.py` and the `liu2019/` package (variable-Mach osculating
  flowfield). `geometry_export.py` turns any of them into a closed
  triangle mesh and writes STL and STEP.
- **Aero solver**: vendored [`pysagas/`](pysagas/), an oblique-shock + Prandtl–Meyer
  panel method.
- **Base pressure, skin friction and blunt LE** (`aero_corrections.py`):
  PySAGAS is inviscid, leaves the base at vacuum and sees a sharp mesh. The
  Aero Analysis and Optimization tabs correct this:
  - the base gets Igra's (2018) base-pressure correlation;
  - every wetted face gets Eckert reference-temperature skin friction
    (turbulent, laminar or transitional);
  - an optional leading-edge radius adds the rounded edge's Newtonian
    pressure and pressure bleed, and reports the LE heat flux
    (`waverider_generator/blunting_aero.py`).

  Other base pressures, and *Off* for raw PySAGAS, can be chosen. Results
  show the drag breakdown.
- **Optimization**: `optimization_engine.py` (NSGA-II via pymoo, OC waverider),
  `method_optimization.py` (NSGA-II for any design tab, via *Send to
  Optimization*), and `surrogate_tab.py` / `ai_surrogate.py` (sklearn / PyTorch
  ensembles).
- **Long-running work** runs in `QThread` workers — the GUI never blocks.
- **Design tab → Aero Analysis**: every design tab has *Send to Aero Analysis*,
  which loads its closed full-span mesh (and its planform area as A_ref) into
  the Aero Analysis tab; that tab's mesh dialog also lists every tab with a
  design (`handoff.py`).

---

## Repository layout

```
wados/
├── waverider_gui.py            # Main GUI entry point
├── *_tab.py                    # Per-method tab widgets
├── shadow_waverider.py         # Cone-derived (SHADOW) generator
├── planar_waverider*.py        # Planar waverider: generator, aero, optimizer
├── geometry_export.py          # Closed meshes, STL / STEP export
├── aero_corrections.py         # Base pressure, skin friction, blunt LE
├── method_optimization.py      # NSGA-II for the design tabs
├── waverider_generator/        # Osculating-cone generator, LE blunting, tests
├── liu2019/                    # Liu et al. 2019 variable-Mach osculating flowfield
├── pysagas/                    # Vendored aero solver (panel method)
├── surrogate_model/            # Pre-trained ensemble surrogates (.pkl)
├── Optimization_Guide.md
├── Surrogate_Optimization_Tutorial.md
├── requirements.txt
└── LICENSE
```

---

## Coordinate system

Exports and the Aero Analysis tab use one frame (the PySAGAS frame):

- `x` = streamwise (nose → base)
- `y` = up
- `z` = spanwise (symmetry plane `z = 0`)
- STL in metres; STEP export scale factor `1000` (m → mm)

The planar waverider works internally in another frame (`y` spanwise, `z` up)
and converts on export.

---

## Documentation

- [`Optimization_Guide.md`](Optimization_Guide.md) — NSGA-II setup, pymoo
  configuration, multi-objective strategies.
- [`Surrogate_Optimization_Tutorial.md`](Surrogate_Optimization_Tutorial.md) — building
  and using surrogate models for fast design exploration.

---

## Testing

```bash
# Vendored PySAGAS solver
pytest pysagas/tests/

# Geometry, export, aero corrections and optimization
# (the GUI tests run only where PyQt5 is installed)
pytest waverider_generator/tests/
```

CI runs these suites on every push and pull-request via
[GitHub Actions](.github/workflows/tests.yml).

---

## Acknowledgments

WADOS bundles a vendored copy of [PySAGAS](https://github.com/kieran-mackle/hypysagas)
(distributed on PyPI as `hypysagas`) for its panel-method aero solver.
The vendored copy guarantees the GUI works against the exact internals
it was developed against; install from PyPI if you only need the solver.

## References

The methods implemented in WADOS draw on the following works:

1. **Liu, J., Hou, Z., Chen, X., & Zhang, J. (2019).** Novel osculating
   flowfield methodology for wide-speed-range waverider vehicles across
   variable Mach numbers. *Acta Astronautica*, **162**, 160–167.
   [doi:10.1016/j.actaastro.2019.06.004](https://doi.org/10.1016/j.actaastro.2019.06.004)
   — basis of the Liu 2019 tab.

2. **Kontogiannis, K., Sóbester, A., & Taylor, N. (2017).** Efficient
   parameterization of waverider geometries. *Journal of Aircraft*,
   **54**(3).
   [doi:10.2514/1.C033902](https://doi.org/10.2514/1.C033902)
   — geometry parameterisation strategies.

3. **Son, J., Son, C., & Yee, K. (2022).** A novel direct optimization
   framework for hypersonic waverider inverse design methods.
   *Aerospace*, **9**(7), 348.
   [doi:10.3390/aerospace9070348](https://doi.org/10.3390/aerospace9070348)
   — inverse-design optimisation approach.

4. **Weaver, A. S. (2025).** *Investigating Stability of Cone-Derived
   Hypersonic Waverider Vehicles via Design Space Exploration.*
   Master's Thesis, Utah State University.
   [digitalcommons.usu.edu/etd2023/485](https://digitalcommons.usu.edu/etd2023/485)
   — cone-derived waverider stability analysis (Cone-derived / SHADOW tab).

5. **Mackle, K., & Jahn, I. (2024).** Efficient and flexible methodology
   for the aerodynamic shape optimisation of hypersonic vehicle concepts
   in a high-dimensional design space. *AIAA SCITECH 2024 Forum*, p. 2838.
   [doi:10.2514/6.2024-2838](https://doi.org/10.2514/6.2024-2838)
   — author of PySAGAS, the panel-method aero solver vendored here.

6. **Igra, D. (2018).** Extension of the simple analytical model for
   waverider design. *Journal of Spacecraft and Rockets*, **55**(4),
   1024–1027. https://doi.org/10.2514/1.A34089
   — base-pressure correlation used by `aero_corrections.py`.

7. **Igra, D. (2019).** Nonslender waverider design implementation into
   simple analytical model for waverider design. *Journal of Spacecraft and
   Rockets*, **56**(3), 967–970. https://doi.org/10.2514/1.A34415
   — effect of turbulent friction and base pressure on L/D.

Additional references (cited in individual module headers): Sobieczky
(1990) and Rodi (osculating-cone framework); Tauber & Sutton (1991,
convective heating).

---

## License

MIT — see [LICENSE](LICENSE).
