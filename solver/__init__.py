"""
solver -- 2D heat diffusion from a dyke into host rock above a recharged magma chamber.

    import solver
    result = solver.simulate(solver.default_params())

Read the modules in this order (see WALKTHROUGH.md):
    parameters  ->  grid  ->  operators  ->  geometry  ->  timestepping  ->  driver
"""
from .grid import Grid, get_grid
from .parameters import H_FINE, NFRAMES, ROCKS, YR, default_params, kappa_km2_per_yr
from .driver import simulate

__all__ = ['simulate', 'default_params', 'Grid', 'get_grid', 'ROCKS', 'YR', 'H_FINE', 'NFRAMES', 'kappa_km2_per_yr']
