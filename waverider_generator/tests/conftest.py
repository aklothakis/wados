"""Shared test geometry."""
import math

import numpy as np
import pytest


def caret_mesh(L=10.0, sweep_deg=70.0, wedge_deg=14.0):
    """Closed caret-like body in the analysis frame (x streamwise, y up, z span).

    Apex at the origin, flat upper surface in the plane y = 0, leading edges
    swept ``sweep_deg`` in planform to the wing tips at x = L, lower surface
    two flat panels meeting at a ridge that drops ``L tan(wedge_deg)`` at the
    base, and a flat triangular base at x = L facing downstream.
    """
    from geometry_export import Mesh, mesh_volume

    s = L / math.tan(math.radians(sweep_deg))
    d = L * math.tan(math.radians(wedge_deg))
    v = np.array([[0.0, 0.0, 0.0],      # 0 apex
                  [L, 0.0, -s],         # 1 tip, -z
                  [L, 0.0, s],          # 2 tip, +z
                  [L, -d, 0.0]])        # 3 ridge at the base
    f = np.array([[0, 1, 2],            # upper
                  [0, 3, 1],            # lower, -z
                  [0, 2, 3],            # lower, +z
                  [1, 3, 2]])           # base
    mesh = Mesh(v, f, metadata={"kind": "caret"})
    if mesh_volume(mesh) < 0.0:
        mesh = Mesh(v, f[:, [0, 2, 1]], metadata={"kind": "caret"})
    return mesh


@pytest.fixture(scope="module")
def caret_body():
    return caret_mesh()
