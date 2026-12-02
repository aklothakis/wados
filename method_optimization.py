"""Genetic-algorithm optimization of any design tab's waverider.

The OC Waverider tab keeps its own optimization (``optimization_engine``:
X1-X4, CAD export and Gmsh mesh). Every other design tab hands the
Optimization tab an :class:`OptimizationCase`:

* its current design, as the tab's own parameter dict (``fixed``);
* the numbers that may vary, with bounds (``variables``); each is a key of
  that dict, dotted for a nested entry (``shock.a_q``);
* the design Mach number, the default flight Mach number.

``BUILDERS[case.method]`` turns a parameter dict into the closed full-span
surface mesh, in metres and the analysis frame (x streamwise, y up, z span),
and a reference length. Each design is then evaluated like an OC design:
enclosed volume, planform area (used as A_ref), and PySAGAS C_L, C_D, C_m at
the flight condition, on that mesh directly (no CAD or Gmsh).

No Qt here: the builders run in worker processes and in the tests.
"""
from __future__ import annotations

import copy
import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

# Objectives and constraints, as the OC optimization names them
OBJECTIVES = ("CL", "CD", "Cm", "Volume", "VolEff", "CL/CD")
CONSTRAINTS = ("CL_min", "CD_max", "Cm_max", "Volume_min")


# ---------------------------------------------------------------------------
#  Case: what a tab hands over
# ---------------------------------------------------------------------------

@dataclass
class DesignVariable:
    """One parameter the optimizer may vary, within [lower, upper]."""
    name: str            # key in the parameter dict, dotted for nested entries
    label: str
    value: float         # current value in the tab
    lower: float
    upper: float
    enabled: bool = True

    @classmethod
    def around(cls, name: str, label: str, value: float, *, rel: float = 0.25,
               span: Optional[float] = None, lower: Optional[float] = None,
               upper: Optional[float] = None, enabled: bool = True) -> "DesignVariable":
        """Bounds ``value -/+ span`` (or ``-/+ rel |value|``), clipped to [lower, upper]."""
        d = span if span is not None else rel * abs(value)
        lo, hi = value - d, value + d
        if lower is not None:
            lo = max(lo, lower)
        if upper is not None:
            hi = min(hi, upper)
        if not hi > lo:
            raise ValueError(f"{label}: empty range around {value:g}")
        return cls(name, label, float(value), float(lo), float(hi), enabled)


@dataclass
class OptimizationCase:
    method: str                      # key of BUILDERS
    title: str                       # the tab's name, e.g. "Planar Waverider"
    fixed: dict                      # the tab's parameter dict
    variables: List[DesignVariable]
    mach: float                      # design Mach number
    notes: str = ""                  # shown in the Optimization tab

    def active(self) -> List[DesignVariable]:
        return [v for v in self.variables if v.enabled]

    def params(self, x=None) -> dict:
        """The parameter dict with the active variables set to ``x``."""
        p = copy.deepcopy(self.fixed)
        if x is not None:
            for var, val in zip(self.active(), x):
                set_param(p, var.name, float(val))
        return p

    def to_dict(self) -> dict:
        return {"method": self.method, "title": self.title, "fixed": self.fixed,
                "variables": [asdict(v) for v in self.variables], "mach": self.mach,
                "notes": self.notes}

    @classmethod
    def from_dict(cls, d: dict) -> "OptimizationCase":
        return cls(method=d["method"], title=d.get("title", d["method"]), fixed=d["fixed"],
                   variables=[DesignVariable(**v) for v in d["variables"]],
                   mach=float(d["mach"]), notes=d.get("notes", ""))


def get_param(d: dict, name: str):
    for key in name.split(".")[:-1]:
        d = d[key]
    return d[name.split(".")[-1]]


def set_param(d: dict, name: str, value) -> None:
    keys = name.split(".")
    for key in keys[:-1]:
        d = d[key]
    d[keys[-1]] = value


# ---------------------------------------------------------------------------
#  Builders: parameter dict -> closed full-span mesh
# ---------------------------------------------------------------------------

@dataclass
class Geometry:
    mesh: object        # geometry_export.Mesh, closed, analysis frame, metres
    length: float       # reference length for C_m


BUILDERS: Dict[str, Callable[[dict], Geometry]] = {}


def builder(key: str):
    def register(fn):
        BUILDERS[key] = fn
        return fn
    return register


def build(method: str, params: dict) -> Geometry:
    try:
        fn = BUILDERS[method]
    except KeyError:
        raise ValueError(f"no optimization builder for method {method!r}") from None
    return fn(params)


@builder("planar")
def _build_planar(p: dict) -> Geometry:
    from geometry_export import grid_to_streams, span_frame_to_gui, streams_to_mesh
    from planar_waverider import PlanarWaverider

    wr = PlanarWaverider(length=float(p["length"]), width=float(p["width"]), n=float(p["n"]),
                         beta_deg=float(p["beta"]), epsilon=float(p["epsilon"]),
                         p1=float(p["p1"]), p2=float(p["p2"]), p3=float(p["p3"]),
                         R=float(p.get("le_radius", 0.0)),
                         blunting_method=p.get("blunting_method", "none"),
                         M_inf=float(p["mach"]))
    wr.generate(nx=int(p["nx"]), ny=int(p["ny"]))
    upper = grid_to_streams(wr.upper_surface_x, wr.upper_surface_y, wr.upper_surface_z)
    lower = grid_to_streams(wr.lower_surface_x, wr.lower_surface_y, wr.lower_surface_z)
    mesh = span_frame_to_gui(streams_to_mesh(upper, lower, span_axis=1, kind="planar_waverider"))
    return Geometry(mesh, float(p["length"]))


@builder("shadow")
def _build_shadow(p: dict) -> Geometry:
    """Cone-derived (SHADOW) waverider, as the tab's Generate builds it."""
    from geometry_export import streams_to_mesh
    from shadow_waverider import create_second_order_waverider, create_third_order_waverider

    dome = None
    if p.get("dome_enabled"):
        dome = [(0.0, p["dome_h1"]), (p["dome_s2"], p["dome_h2"]), (p["dome_s3"], p["dome_h3"])]
    loft = None
    if p.get("vol_loft_enabled"):
        loft = [(0.0, p["vol_loft_center"]),
                (p["vol_loft_cp1_span"], p["vol_loft_cp1_height"]),
                (p["vol_loft_cp2_span"], p["vol_loft_cp2_height"])]
    growth = "smooth" if "smooth" in str(p.get("vol_loft_growth", "")).lower() else "linear"
    common = dict(mach=float(p["mach"]), shock_angle=float(p["shock_angle"]),
                  A2=float(p["a2"]), A0=float(p["a0"]),
                  n_leading_edge=int(p["n_le"]), n_streamwise=int(p["n_stream"]),
                  length=float(p["length"]), top_surface_control=float(p["top_surface_a"]),
                  upper_surface_spline=dome, volume_loft_spline=loft, volume_loft_growth=growth)
    if str(p.get("order", "2nd")).startswith("3"):
        wr = create_third_order_waverider(A3=float(p["a3"]), **common)
    else:
        wr = create_second_order_waverider(**common)
    mesh = streams_to_mesh(list(np.asarray(wr.upper_surface)), list(np.asarray(wr.lower_surface)),
                           kind="cone_derived_waverider")
    return Geometry(mesh, float(wr.length))


# ---------------------------------------------------------------------------
#  Evaluation
# ---------------------------------------------------------------------------

def pysagas_coefficients(mesh, *, mach: float, pressure: float, temperature: float,
                         aoa: float, A_ref: float, c_ref: float, corrections=None) -> dict:
    """PySAGAS (oblique shock / Prandtl-Meyer) C_L, C_D, C_m of a triangle mesh.

    ``corrections`` (an ``aero_corrections.AeroCorrections`` or its dict) sets
    the base pressure and skin friction; None is PySAGAS as is. Returns
    ``aero_corrections.corrected_coefficients``'s dict.
    """
    from aero_corrections import INVISCID, AeroCorrections, corrected_coefficients
    from pysagas.cfd import OPM
    from pysagas.flow import FlowState
    from pysagas.geometry import Cell, Vector

    v = np.asarray(mesh.vertices, dtype=float)
    cells = [Cell.from_points([Vector(x=float(a), y=float(b), z=float(c)) for a, b, c in v[tri]])
             for tri in np.asarray(mesh.faces, dtype=int)]
    work = tempfile.mkdtemp(prefix="wados_pysagas_")      # PySAGAS writes temporary files
    cwd = os.getcwd()
    os.chdir(work)
    try:
        solver = OPM(cells, FlowState(mach=mach, pressure=pressure, temperature=temperature))
        solver.solve(aoa=aoa)
        if isinstance(corrections, dict):
            corrections = AeroCorrections.from_dict(corrections)
        return corrected_coefficients(solver, A_ref, c_ref, corrections or INVISCID)
    finally:
        os.chdir(cwd)
        shutil.rmtree(work, ignore_errors=True)


def evaluate_design(method: str, params: dict, flow: dict) -> dict:
    """Build and analyse one design.

    ``flow``: mach, pressure (Pa), temperature (K), aoa (deg) and optionally
    corrections (an ``AeroCorrections`` dict for the base pressure and skin
    friction; PySAGAS as is if absent). Returns ``success`` with CL, CD, Cm (corrected),
    CD_inviscid, CD_base, CD_friction, Volume, planform_area, VolEff and time,
    or ``success: False`` with ``error``.
    """
    from geometry_export import mesh_planform_area, mesh_volume

    t0 = time.time()
    try:
        geom = build(method, params)
        volume = abs(mesh_volume(geom.mesh))
        planform = mesh_planform_area(geom.mesh)
        if not planform > 0.0:
            raise ValueError("zero planform area")
    except Exception as e:
        return {"success": False, "error": f"Geometry failed: {e}", "time": time.time() - t0}
    try:
        aero = pysagas_coefficients(
            geom.mesh, mach=flow["mach"], pressure=flow["pressure"],
            temperature=flow["temperature"], aoa=flow.get("aoa", 0.0),
            A_ref=planform, c_ref=geom.length, corrections=flow.get("corrections"))
        CL, CD, Cm = aero["CL"], aero["CD"], aero["Cm"]
    except Exception as e:
        return {"success": False, "error": f"PySAGAS analysis failed: {e}", "time": time.time() - t0}
    if not all(np.isfinite([CL, CD, Cm])):
        return {"success": False, "error": "PySAGAS returned NaN/Inf", "time": time.time() - t0}
    return {"success": True, "CL": CL, "CD": CD, "Cm": Cm, "CD_inviscid": aero["CD_inviscid"],
            "CD_base": aero["CD_base"], "CD_friction": aero["CD_friction"],
            "CD_le": aero["CD_le"], "CD_bleed": aero["CD_bleed"], "Volume": volume,
            "planform_area": planform, "VolEff": volume ** (2.0 / 3.0) / planform,
            "length": geom.length, "time": time.time() - t0}


def _evaluate_args(args) -> dict:
    """Module-level, so worker processes can run it."""
    return evaluate_design(*args)


def objective_value(result: dict, name: str) -> float:
    if name in ("CL/CD", "LD", "L/D"):
        return result["CL"] / (result["CD"] + 1e-10)
    if name == "VolEff":
        return result["Volume"] ** (2.0 / 3.0) / result["planform_area"]
    return result[name]


def constraint_value(result: dict, name: str, value: float) -> float:
    """g <= 0 when satisfied."""
    if name == "CL_min":
        return value - result["CL"]
    if name == "CD_max":
        return result["CD"] - value
    if name == "Cm_max":
        return abs(result["Cm"]) - value
    if name == "Volume_min":
        return value - result["Volume"]
    raise ValueError(f"unknown constraint {name!r}")


# ---------------------------------------------------------------------------
#  pymoo problem
# ---------------------------------------------------------------------------

try:
    from pymoo.core.problem import Problem as _Problem
except ImportError:          # the builders and the evaluation work without pymoo
    _Problem = object


class MethodProblem(_Problem):
    """NSGA-II problem over a case's enabled design variables.

    Objectives and constraints as in the OC optimization: ``objectives`` are
    dicts ``name`` (CL, CD, Cm, Volume, VolEff, CL/CD) and ``mode``
    (minimize, maximize or target with ``target``); ``constraints`` are dicts
    ``name`` (CL_min, CD_max, Cm_max, Volume_min) and ``value``. A failed
    design gets penalty values. After each batch ``last_eval_X`` and
    ``last_eval_results`` (with ``last_eval_success``, ``last_eval_errors``)
    hold the designs and their outcomes, as the Optimization tab's worker
    expects.
    """

    def __init__(self, case: OptimizationCase, objectives: List[dict],
                 constraints: Optional[List[dict]] = None, flow: Optional[dict] = None,
                 n_cores: int = 1, verbose: bool = False):
        if _Problem is object:
            raise ImportError("pymoo is required for optimization (pip install pymoo)")
        active = case.active()
        if not active:
            raise ValueError("no design variable is enabled")
        if not objectives:
            raise ValueError("no objective selected")
        self.case = case
        self.objectives = objectives
        self.constraints = [c for c in (constraints or [])
                            if c.get("active", True) and c["name"] != "design_space"]
        self.flow = dict(flow or {})
        self.flow.setdefault("mach", case.mach)
        self.n_cores = max(1, int(n_cores))
        self.verbose = verbose
        self.n_eval = 0
        self.last_eval_results = self.last_eval_success = self.last_eval_errors = None
        self.last_eval_X = None
        super().__init__(n_var=len(active), n_obj=len(objectives),
                         n_ieq_constr=len(self.constraints),
                         xl=np.array([v.lower for v in active], dtype=float),
                         xu=np.array([v.upper for v in active], dtype=float))

    def evaluate_designs(self, X) -> List[dict]:
        args = [(self.case.method, self.case.params(x), self.flow) for x in np.atleast_2d(X)]
        if self.n_cores > 1 and len(args) > 1:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(processes=self.n_cores) as pool:
                return pool.map(_evaluate_args, args)
        return [_evaluate_args(a) for a in args]

    def _evaluate(self, X, out, *args, **kwargs):
        results = self.evaluate_designs(X)
        F = np.full((len(X), self.n_obj), 1e6)
        G = np.full((len(X), len(self.constraints)), 1e6)
        for i, r in enumerate(results):
            if not r["success"]:
                continue
            for j, obj in enumerate(self.objectives):
                v = objective_value(r, obj["name"])
                mode = obj.get("mode", "minimize").lower()
                F[i, j] = -v if mode == "maximize" else (
                    abs(v - obj.get("target", 0.0)) if mode == "target" else v)
            for j, c in enumerate(self.constraints):
                G[i, j] = constraint_value(r, c["name"], c["value"])
        self.last_eval_results = results
        self.last_eval_X = np.array(X, dtype=float, copy=True)
        self.last_eval_success = np.array([r["success"] for r in results])
        self.last_eval_errors = [r.get("error", "") for r in results]
        self.n_eval += len(X)
        out["F"] = F
        if self.constraints:
            out["G"] = G


# ---------------------------------------------------------------------------
#  Output
# ---------------------------------------------------------------------------

def write_design_files(case: OptimizationCase, params: dict, folder, stem: str,
                       info: Optional[dict] = None) -> None:
    """``stem.stl`` (closed mesh, metres), ``stem.json`` (the tab's parameter
    dict, loadable in the tab) and ``stem_info.txt`` for one design."""
    import json
    from pathlib import Path

    from geometry_export import write_stl

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    write_stl(build(case.method, params).mesh, folder / f"{stem}.stl")
    (folder / f"{stem}.json").write_text(json.dumps(
        {"method": case.method, "title": case.title, "params": params}, indent=2, default=float))
    lines = [f"{case.title}: {stem}", "=" * 40, "", "Design variables:"]
    lines += [f"  {v.label} = {get_param(params, v.name):.6g}" for v in case.active()]
    if info:
        lines += ["", "Performance:"] + [f"  {k} = {val}" for k, val in info.items()]
    (folder / f"{stem}_info.txt").write_text("\n".join(lines) + "\n")
