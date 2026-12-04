"""
grid.py -- the stretched (non-uniform) grid.

IDEA: heat is sharply varying near the dyke and the chamber, and smooth far away. So we use fine, uniform
spacing (H_FINE = 0.2 km) in a core region around them and let the spacing GROW geometrically (x1.15 per cell)
toward the domain edges. This gives accuracy where it matters with only ~107 x 94 nodes instead of ~150 x 100.

The temperature lives on the grid NODES and is stored as an array T[iz, ix] (row = depth, column = x).
When flattened to a vector it is ordered row by row, so  index = iz * nx + ix  (x is the fast index).
"""
from functools import lru_cache

import numpy as np

from .parameters import (GROWTH, H_FINE, X_CORE, X_MAX, X_MIN, Z_CORE, Z_MAX, Z_MIN)


def stretched_axis(lo, hi, core_lo, core_hi, h, r):
    """1D node positions: uniform spacing h on [core_lo, core_hi], spacing multiplied by r per cell outside it."""
    core = np.linspace(core_lo, core_hi, int(round((core_hi - core_lo) / h)) + 1)

    def outward(total):
        # steps h*r, h*r^2, ... until they cover `total`; then rescale slightly so the last node lands on the edge
        n = 1
        while h * r * (r ** n - 1) / (r - 1) < total:
            n += 1
        cum = np.cumsum(h * r ** np.arange(1, n + 1))
        return cum * total / cum[-1]

    parts = [core]
    if core_lo > lo:
        parts.insert(0, core_lo - outward(core_lo - lo)[::-1])
    if core_hi < hi:
        parts.append(core_hi + outward(hi - core_hi))
    return np.concatenate(parts)


def control_widths(a):
    """Width of the 'control volume' around each node: half the gap to each neighbour (used for areas/averages)."""
    h = np.diff(a)
    return np.r_[h[0] / 2, (h[:-1] + h[1:]) / 2, h[-1] / 2]


class Grid:
    """Everything that depends only on the grid spacing."""

    def __init__(self, h_fine=H_FINE):
        self.h_fine = h_fine
        self.x = stretched_axis(X_MIN, X_MAX, X_CORE[0], X_CORE[1], h_fine, GROWTH)
        self.z = stretched_axis(Z_MIN, Z_MAX, Z_CORE[0], Z_CORE[1], h_fine, GROWTH)
        self.nx, self.nz = len(self.x), len(self.z)
        self.X, self.Z = np.meshgrid(self.x, self.z)             # coordinate arrays, shape (nz, nx)
        self.wx = control_widths(self.x)
        self.wz = control_widths(self.z)
        self.cell_area = self.wz[:, None] * self.wx[None, :]      # km^2 around each node
        self.dx_min = float(min(np.diff(self.x).min(), np.diff(self.z).min()))
        self.n = self.nx * self.nz                                # number of unknowns


@lru_cache(maxsize=8)
def get_grid(h_fine=H_FINE):
    """Grids are cached: the same spacing is built only once per session."""
    return Grid(h_fine)
