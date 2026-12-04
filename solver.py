"""
solver.py -- 2D heat diffusion from a dyke intruding into host rock above a recharged magma chamber.

    import solver
    result = solver.simulate(solver.default_params())

Single-file, standalone solver (NumPy + SciPy only). Units: km, years, degrees C.
The browser app runs exactly this file through Pyodide in a Web Worker.

Read it top to bottom -- the sections follow the pipeline of one run:
    1 parameters -> 2 grid -> 3 operators -> 4 geometry -> 5 time stepping -> 6 driver (simulate) -> 7 browser glue
See SOLVER_WALKTHROUGH.md for a slide-by-slide explanation.
"""
import json
import time
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ============================================================================================================
# 1. PARAMETERS AND DEFAULTS
# ============================================================================================================
# Every constant and default setting of the model in one place.
#
# Units used everywhere in the solver:  length = km,  time = years,  temperature = deg C.
# (Thermal diffusivity is therefore in km^2/yr; 1e-6 m^2/s  ==  3.156e-5 km^2/yr.)

# ------------------------------------------------------------------ physics
YR = 3.15576e7                                   # seconds per year

# thermal diffusivity kappa [1e-6 m^2/s]: typical textbook values (approximate)
ROCKS = {
    'Granite': 1.2, 'Basalt': 0.7, 'Gneiss': 1.3, 'Sandstone': 1.1,
    'Limestone': 0.9, 'Shale': 0.5, 'Quartzite': 2.0, 'Rock salt': 3.0,
}


def kappa_km2_per_yr(rock):
    """Convert the table value [1e-6 m^2/s] to the solver's units [km^2/yr]."""
    return ROCKS[rock] * 1e-6 * YR / 1e6


# ------------------------------------------------------------------ domain and grid
X_MIN, X_MAX = 0.0, 30.0                         # horizontal extent [km]
Z_MIN, Z_MAX = 0.0, 20.0                         # depth extent [km]; z is positive DOWNWARD
H_FINE = 0.20                                    # grid spacing in the fine core [km]
GROWTH = 1.15                                    # spacing grows by this factor per cell outside the core
X_CORE, Z_CORE = (7.0, 23.0), (0.0, 17.0)        # extent of the fine core [km]

# the magma chamber: an ellipse with centre (cx, cz) and semi-axes (rx, rz), all in km
CHAMBER = dict(cx=15.0, cz=14.5, rx=5.0, rz=2.0)

# ------------------------------------------------------------------ time stepping
NFRAMES = 161                                    # frames stored for the animation (frame 0 is t = 0)
DT_MIN = 0.5                                     # smallest adaptive time step [yr]
DT_LEVELS = DT_MIN * 2.0 ** np.arange(40)        # allowed adaptive steps: 0.5, 1, 2, 4, ... yr
DT_FRAC = 0.15                                   # never let dt exceed this fraction of the elapsed time
MAX_STEPS = 30000                                # safety cap on the number of steps
NSUB = 6                                         # sub-samples per cell side when painting the initial state


def default_params():
    """Default scenario of the web app. simulate() accepts any subset of these keys."""
    return dict(
        # dyke geometry: base point (x0, z0) [km], angle [deg, 0 = right, 90 = up, counter-clockwise], length [km], width [m]
        x0=15.0, z0=12.5, dip=90.0, length=10.0, width_m=200.0,
        # temperatures [deg C]
        T_magma=1200.0, T_chamber=800.0, T_host=15.0,
        # run length [kyr] and host rock
        t_end_kyr=200.0, rock='Granite',
        # boundary condition of each edge: 'fixed' (Dirichlet) or 'insulating' (zero flux)
        bc_top='fixed', bc_sides='fixed', bc_bottom='fixed',
        # time stepping: scheme in {'implicit', 'crank-nicolson', 'explicit'}, 'adaptive' or 'fixed' dt
        scheme='implicit', step_mode='adaptive', tol_pct=3.0, dt_fixed=50.0, frame_spacing='log',
        # plume recharge events
        recharge=True, rch_T=1250.0, rch_n=3, rch_t0_kyr=40.0, rch_dur_kyr=5.0,
        rch_interval_kyr=50.0, rch_rate=0.5, rch_conduit=True, rch_conduit_w=1.0,
    )


# ============================================================================================================
# 2. THE STRETCHED GRID
# ============================================================================================================
# The stretched (non-uniform) grid.
#
# IDEA: heat is sharply varying near the dyke and the chamber, and smooth far away. So we use fine, uniform
# spacing (H_FINE = 0.2 km) in a core region around them and let the spacing GROW geometrically (x1.15 per cell)
# toward the domain edges. This gives accuracy where it matters with only ~107 x 94 nodes instead of ~150 x 100.
#
# The temperature lives on the grid NODES and is stored as an array T[iz, ix] (row = depth, column = x).
# When flattened to a vector it is ordered row by row, so  index = iz * nx + ix  (x is the fast index).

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


# ============================================================================================================
# 3. FINITE-DIFFERENCE LAPLACIAN AND BOUNDARY CONDITIONS
# ============================================================================================================
# The finite-difference Laplacian and the boundary conditions.
#
# GOAL: turn the PDE   dT/dt = kappa * (T_xx + T_zz)   into a matrix equation   dT/dt = kappa * L @ T
# where T is the vector of all node temperatures and L is a sparse matrix ("the Laplacian").
#
# STEP 1 (1D): second derivative on a NON-uniform grid. For a node with left gap hm and right gap hp,
#     T'' ~ 2/(hm+hp) * [ (T[i+1]-T[i])/hp - (T[i]-T[i-1])/hm ]
#          =  2/(hm(hm+hp)) * T[i-1]  -  2/(hm hp) * T[i]  +  2/(hp(hm+hp)) * T[i+1]
#    (for equal gaps h this is the familiar (T[i-1] - 2 T[i] + T[i+1]) / h^2).
#
# STEP 2 (2D): L = Lz (acting down columns) + Lx (acting along rows), combined with Kronecker products
#    so that each row of L has at most 5 non-zeros (the node and its 4 neighbours).
#
# STEP 3 (boundaries):
#    'fixed'      (Dirichlet)  the edge nodes are held at the host temperature  -> we zero their rows of L,
#                              so their temperature never changes.
#    'insulating' (Neumann)    zero heat flow through the edge. A mirror "ghost node" gives, for the first node,
#                              T'' ~ 2 (T[1] - T[0]) / h^2.

def second_derivative_matrix(a, lo='fixed', hi='fixed'):
    """1D second-derivative matrix on node positions `a`. 'fixed' ends are left as empty rows."""
    n = len(a)
    h = np.diff(a)
    hm, hp = h[:-1], h[1:]                                       # gap to the left / right of each interior node
    lower = 2.0 / (hm * (hm + hp))                               # coefficient of T[i-1]
    upper = 2.0 / (hp * (hm + hp))                               # coefficient of T[i+1]
    r = np.arange(1, n - 1)                                      # interior rows
    rows, cols, vals = [r, r, r], [r - 1, r, r + 1], [lower, -(lower + upper), upper]
    if lo == 'insulating':                                       # mirror ghost node at the first node
        rows.append(np.array([0, 0])); cols.append(np.array([0, 1]))
        vals.append(np.array([-2.0, 2.0]) / h[0] ** 2)
    if hi == 'insulating':                                       # ... and at the last node
        rows.append(np.array([n - 1, n - 1])); cols.append(np.array([n - 1, n - 2]))
        vals.append(np.array([-2.0, 2.0]) / h[-1] ** 2)
    return sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(n, n)).tocsr()


def build_operator(grid, bc_top, bc_sides, bc_bottom):
    """2D Laplacian L (sparse, shape n x n) and the boolean mask `fixed[iz, ix]` of fixed-temperature nodes."""
    Lx = second_derivative_matrix(grid.x, bc_sides, bc_sides)
    Lz = second_derivative_matrix(grid.z, bc_top, bc_bottom)
    # T is flattened with x fastest:  d2T/dx2 acts on blocks of nx, d2T/dz2 couples blocks.
    L = sp.kron(sp.identity(grid.nz), Lx) + sp.kron(Lz, sp.identity(grid.nx))

    fixed = np.zeros((grid.nz, grid.nx), dtype=bool)
    if bc_top == 'fixed':
        fixed[0, :] = True
    if bc_bottom == 'fixed':
        fixed[-1, :] = True
    if bc_sides == 'fixed':
        fixed[:, 0] = fixed[:, -1] = True
    # zero the rows of the fixed nodes: dT/dt = 0 there, so they stay at their initial (host) value
    L = (sp.diags((~fixed).ravel().astype(float)) @ L).tocsr()
    return L, fixed


# ============================================================================================================
# 4. DYKE / CHAMBER / PLUME GEOMETRY AND INITIAL STATE
# ============================================================================================================
# Where the dyke, chamber and recharge plume are, and the initial temperature field.
#
# The dyke is a rectangle (base point, angle, length, width), the chamber an ellipse, and the plume source is the
# chamber plus an optional vertical feeder conduit below it. All are described by "masks" that say whether a point
# is inside, and are turned into node values by SUB-SAMPLING: each node's control volume is tested at NSUB x NSUB
# points and the inside fraction is used. This conserves heat content for thin dykes (narrower than a cell) and
# gives smooth, not stair-stepped, edges.

def dyke_mask(Xp, Zp, g):
    """True where a point (Xp, Zp) lies inside the dyke.
    g: base (x0, z0), angle `dip` [deg, counter-clockwise from +x, 90 = straight up], `length` and `width` [km]."""
    th = np.deg2rad(g['dip'])
    d = (np.cos(th), -np.sin(th))        # unit vector ALONG the dyke   (minus because z points down)
    n = (np.sin(th), np.cos(th))         # unit vector ACROSS the dyke
    s = (Xp - g['x0']) * d[0] + (Zp - g['z0']) * d[1]           # distance along the dyke from its base
    q = (Xp - g['x0']) * n[0] + (Zp - g['z0']) * n[1]           # distance across the dyke from its axis
    return (s >= 0) & (s <= g['length']) & (np.abs(q) <= g['width'] / 2)


def chamber_mask(Xp, Zp):
    """True inside the elliptical chamber."""
    return ((Xp - CHAMBER['cx']) / CHAMBER['rx']) ** 2 + ((Zp - CHAMBER['cz']) / CHAMBER['rz']) ** 2 <= 1.0


def _subsample_points(grid):
    """Yield the NSUB x NSUB sub-sample coordinate arrays inside every node's control volume."""
    offs = (np.arange(NSUB) + 0.5) / NSUB - 0.5
    for ox in offs:
        for oz in offs:
            yield grid.X + ox * grid.wx[None, :], grid.Z + oz * grid.wz[:, None]


def initial_state(grid, g, T_magma, T_chamber, T_host, fixed):
    """Temperature at t = 0, plus the area weights of the chamber and of the dyke (used for mean temperatures).
    The dyke is painted first and the chamber on top, so the chamber wins where they overlap."""
    shape = (grid.nz, grid.nx)
    f_dyke, f_ch, T0 = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    for Xs, Zs in _subsample_points(grid):
        in_ch = chamber_mask(Xs, Zs)
        in_dk = dyke_mask(Xs, Zs, g) & ~in_ch
        Ts = np.full(shape, T_host, dtype=float)
        Ts[in_dk] = T_magma
        Ts[in_ch] = T_chamber
        T0 += Ts; f_ch += in_ch; f_dyke += in_dk
    n = NSUB * NSUB
    T0 /= n
    T0[fixed] = T_host                                           # fixed-temperature edges start at the host value
    return T0, f_ch / n * grid.cell_area, f_dyke / n * grid.cell_area


def source_fraction(grid, conduit, width):
    """Fraction [0..1] of each node's control volume inside the plume source (chamber, + feeder conduit below it)."""
    f = np.zeros((grid.nz, grid.nx))
    for Xs, Zs in _subsample_points(grid):
        m = chamber_mask(Xs, Zs)
        if conduit:                                              # vertical strip from the chamber centre downward
            m |= (np.abs(Xs - CHAMBER['cx']) <= width / 2) & (Zs >= CHAMBER['cz'])
        f += m
    return f / (NSUB * NSUB)


def weighted_mean(T, W):
    """Area-weighted mean temperature (used for 'chamber mean' and 'dyke mean')."""
    s = W.sum()
    return float((T * W).sum() / s) if s > 0 else float('nan')


# ============================================================================================================
# 5. TIME STEPPING SCHEMES (EXPLICIT / IMPLICIT / CRANK-NICOLSON)
# ============================================================================================================
# Advancing the temperature in time (the heart of the solver).
#
# After discretising space, the PDE becomes a system of ODEs   dT/dt = M T + s   with
#     M = kappa * L                       (diffusion; L from section 3)
#     M = kappa * L - lam * F             (during a recharge event: extra relaxation toward the plume magma)
#     s = lam * F * T_recharge            (the source term, constant during a step)
# For one step of size dt the "theta method" is
#     T_new - T = dt * [ theta * (M T_new + s)  +  (1 - theta) * (M T + s) ]
#     theta = 1    backward Euler / IMPLICIT   : (I - dt M) T_new = T + dt s        -> unconditionally stable, 1st order
#     theta = 1/2  Crank-Nicolson              : (I - dt M/2) T_new = (I + dt M/2) T + dt s   -> stable, 2nd order
#     theta = 0    forward Euler / EXPLICIT    : T_new = T + dt (M T + s)          -> cheap, but stable only if dt <= dt_stab
# The implicit schemes require solving a sparse linear system every step. We factorise the matrix once (sparse LU)
# and CACHE the factorisation for each (dt, event-active) pair, so repeated step sizes cost almost nothing.

THETA = {'implicit': 1.0, 'crank-nicolson': 0.5, 'explicit': 0.0}


def explicit_stability_limit(L, kappa, lam=0.0):
    """Largest dt for which the explicit scheme is stable. By the Gershgorin circle theorem every eigenvalue
    of -M lies in [0, 2 * max(diag)], so dt <= 2 / (2 * max diag) = 1 / (kappa * max(-diag L) + lam).
    On a uniform 2D grid this is dt <= dx^2 / (4 kappa), i.e. r = kappa dt / dx^2 <= 1/4."""
    return 1.0 / (kappa * (-L.diagonal()).max() + lam)


class ThetaStepper:
    """One step of the theta method, with cached sparse factorisations."""

    def __init__(self, L, kappa, theta, lam=0.0, F=None, T_rch=0.0):
        self.theta = theta
        self.I = sp.identity(L.shape[0], format='csr')
        self.M0 = kappa * L                                                        # ordinary diffusion
        self.M1 = (kappa * L - lam * F).tocsr() if F is not None else self.M0      # diffusion + recharge relaxation
        self.s = lam * (F @ np.full(L.shape[0], T_rch)) if F is not None else None  # recharge source vector
        self.cache = {}                                                            # (dt, active) -> (LU, B)

    @property
    def nfact(self):
        return len(self.cache)

    def advance(self, T, dt, active=False):
        """Return the temperature vector one step of size dt later. `active`: a recharge event is running."""
        M = self.M1 if active else self.M0
        src = dt * self.s if active else 0.0
        th = self.theta
        if th == 0.0:                                                              # explicit: just a mat-vec
            return T + dt * (M @ T) + src
        key = (dt, active)
        if key not in self.cache:
            A = (self.I - th * dt * M).tocsc()                                     # left-hand side (implicit part)
            B = None if th == 1.0 else (self.I + (1 - th) * dt * M).tocsr()        # right-hand side (explicit part)
            self.cache[key] = (spla.splu(A), B)                                    # sparse LU, reused later
        lu, B = self.cache[key]
        return lu.solve((T if B is None else B @ T) + src)


class RechargeSchedule:
    """Recharge events as (start, end) pairs [yr]. The stepper must never straddle an event boundary, otherwise the
    source would be switched on/off in the middle of a step and the timing would be wrong."""

    def __init__(self, events, t_end):
        self.events = events
        self.bounds = sorted({b for e in events for b in e if 0 < b <= t_end})

    def limit_dt(self, t, dt):
        """Shorten dt so the step ends exactly at the next event boundary (if it would otherwise cross it)."""
        for b in self.bounds:
            if b > t + 1e-6:
                return b - t if dt > b - t + 1e-9 else dt
        return dt

    def is_active(self, t_mid):
        return any(a <= t_mid < b for a, b in self.events)


def recharge_events(p, t_end):
    """Event list [(start, end), ...] in years from the user's parameters; events starting after the run are dropped.
    The recurrence interval is never allowed to be shorter than the duration (events cannot overlap)."""
    if not p['recharge']:
        return []
    dur = p['rch_dur_kyr'] * 1e3
    gap = max(p['rch_interval_kyr'] * 1e3, dur * 1.001)
    t0 = p['rch_t0_kyr'] * 1e3
    ev = [(t0 + k * gap, t0 + k * gap + dur) for k in range(int(p['rch_n']))]
    return [(a, b) for a, b in ev if a < t_end]


# ============================================================================================================
# 6. THE TIME LOOP WITH ADAPTIVE STEPS  --  simulate()
# ============================================================================================================
# The driver: sets up one run and marches it forward in time.
#
# Pipeline (each numbered block below is explained in SOLVER_WALKTHROUGH.md):
#   1. grid                      (section 2)
#   2. Laplacian + boundaries    (section 3)
#   3. initial temperature       (section 4)
#   4. recharge source           (sections 4 and 5)
#   5. choose the time scheme    (section 5)
#   6. time loop with ADAPTIVE step control, event boundaries, frame interpolation and a blow-up detector

def simulate(p, progress=None):
    """Run one simulation.

    p         dict of parameters (any subset of parameters.default_params(); optional 'h_fine' overrides the grid).
    progress  optional callback progress(fraction, t_years, dt_years).
    Returns a dict with `frames` (NFRAMES, nz, nx) float32 plus histories of chamber / dyke mean temperature, dt, etc.
    """
    q = default_params(); q.update(p); p = q

    # ---- 1-3. grid, operator, initial state --------------------------------------------------------------------
    grid = get_grid(p.get('h_fine', H_FINE))
    nx, nz = grid.nx, grid.nz
    g = dict(x0=p['x0'], z0=p['z0'], dip=p['dip'], length=p['length'], width=p['width_m'] / 1000.0)
    Tm, Tc, Th = float(p['T_magma']), float(p['T_chamber']), float(p['T_host'])
    kappa = kappa_km2_per_yr(p['rock'])                                     # km^2/yr
    L, fixed = build_operator(grid, p['bc_top'], p['bc_sides'], p['bc_bottom'])
    T0, W_ch, W_dk = initial_state(grid, g, Tm, Tc, Th, fixed)

    # ---- 4. recharge source ------------------------------------------------------------------------------------
    t_end = float(p['t_end_kyr']) * 1e3
    events = recharge_events(p, t_end)
    schedule = RechargeSchedule(events, t_end)
    lam, T_rch, F = 0.0, float(p['rch_T']), None
    if events:
        lam = p['rch_rate'] / 1e3                                           # mixing rate per year
        F = sp.diags((source_fraction(grid, p['rch_conduit'], p['rch_conduit_w']) * (~fixed)).ravel())

    # ---- 5. time scheme and step-size policy -------------------------------------------------------------------
    theta = THETA[p['scheme']]
    stepper = ThetaStepper(L, kappa, theta, lam, F, T_rch)
    dt_stab = explicit_stability_limit(L, kappa, lam)
    adaptive = p['step_mode'] == 'adaptive'
    contrast = max(Tm, Tc, Th) - min(Tm, Tc, Th)
    tol = max(p['tol_pct'] / 100.0 * contrast, 0.5)                         # target largest |dT| per step [deg C]
    blow = 20.0 * max(contrast, 1.0) + 100.0                                # |T - T_host| above this = blow-up

    dt_const = None                                                         # None -> adaptive implicit/CN steps
    if theta == 0.0:
        dt_const = 0.9 * dt_stab if adaptive else float(p['dt_fixed'])      # explicit can never use big steps
    elif not adaptive:
        dt_const = float(p['dt_fixed'])
    if dt_const is not None:
        dt_const = max(dt_const, t_end / MAX_STEPS)                         # cap the number of steps

    # frames: where in time the animation samples are taken
    if p['frame_spacing'] == 'linear':
        out_t = np.linspace(0.0, t_end, NFRAMES)
    else:
        out_t = np.r_[0.0, np.geomspace(1.0, t_end, NFRAMES - 1)]           # dense early, sparse late
    frames = np.zeros((NFRAMES, nz, nx), dtype=np.float32)
    frames[0] = T0

    # ---- 6. time loop ------------------------------------------------------------------------------------------
    T = T0.ravel().copy()
    t, idx, out_i, nsteps = 0.0, 0, 1, 0                                    # idx = current index into DT_LEVELS
    h_t, h_dt = [0.0], [dt_const if dt_const else DT_LEVELS[0]]             # histories: time, step, chamber/dyke mean
    h_c, h_d = [weighted_mean(T0, W_ch)], [weighted_mean(T0, W_dk)]
    unstable_t, last_report = None, 0.0

    with np.errstate(all='ignore'):
        while out_i < NFRAMES:
            if dt_const is None:
                # ADAPTIVE: keep dt small compared with the elapsed time (so early frames stay accurate) ...
                while idx > 0 and t > 0 and DT_LEVELS[idx] > DT_FRAC * t:
                    idx -= 1
                while True:
                    dt = schedule.limit_dt(t, DT_LEVELS[idx])               # ... never straddle an event boundary ...
                    Tn = stepper.advance(T, dt, schedule.is_active(t + 0.5 * dt))
                    dmax = np.abs(Tn - T).max()                             # largest temperature change in this step
                    if dmax > 2 * tol and idx > 0:                          # ... and REJECT steps that changed too much
                        idx -= 1
                        continue
                    break
            else:
                dt = schedule.limit_dt(t, dt_const)
                Tn = stepper.advance(T, dt, schedule.is_active(t + 0.5 * dt))
                dmax = 0.0
            t_new = t + dt

            # BLOW-UP DETECTOR: an unstable (explicit) run grows without bound -> stop, flag it, freeze the frames
            if not np.isfinite(Tn).all() or np.abs(Tn - Th).max() > blow:
                unstable_t = t_new
                Tn = np.clip(np.nan_to_num(Tn, nan=Th, posinf=Th + blow, neginf=Th - blow), Th - blow, Th + blow)
                while out_i < NFRAMES:
                    frames[out_i] = Tn.reshape(nz, nx)
                    out_i += 1
                T, t = Tn, t_new
                h_t.append(t); h_dt.append(dt)
                h_c.append(weighted_mean(T.reshape(nz, nx), W_ch)); h_d.append(weighted_mean(T.reshape(nz, nx), W_dk))
                break

            # FRAMES: the step may jump over several output times -> linear interpolation between T and Tn
            while out_i < NFRAMES and out_t[out_i] <= t_new:
                w = (out_t[out_i] - t) / dt
                frames[out_i] = (T + w * (Tn - T)).reshape(nz, nx)
                out_i += 1
            T, t, nsteps = Tn, t_new, nsteps + 1
            Tg = T.reshape(nz, nx)
            h_t.append(t); h_dt.append(dt)
            h_c.append(weighted_mean(Tg, W_ch)); h_d.append(weighted_mean(Tg, W_dk))

            # GROW the step when the solution changed very little (only if this step was not shortened artificially)
            if dt_const is None and dmax < 0.5 * tol and idx < len(DT_LEVELS) - 1 and dt >= DT_LEVELS[idx] * 0.999:
                idx += 1
            if progress is not None and nsteps % 20 == 0:
                now = time.time()
                if now - last_report > 0.25:
                    last_report = now
                    progress(min(out_i / NFRAMES, 1.0), float(t), float(dt))

    return dict(frames=frames, times=out_t, hist_t=np.array(h_t), hist_dt=np.array(h_dt),
                hist_c=np.array(h_c), hist_d=np.array(h_d), nsteps=nsteps, nfact=stepper.nfact,
                kappa=kappa, dt_stab=dt_stab, dx_min=grid.dx_min, x=grid.x.copy(), z=grid.z.copy(),
                unstable_t=unstable_t, scheme=p['scheme'], step_mode=p['step_mode'], dt_used=dt_const,
                events=[list(e) for e in events], frame_spacing=p['frame_spacing'], rch_T=T_rch)


# ============================================================================================================
# 7. BROWSER GLUE (used by worker.js through Pyodide; not part of the numerics)
# ============================================================================================================
# Thin glue between the solver and the browser (called from worker.js through Pyodide).
#
# The solver itself knows nothing about the web; this module only converts JSON in -> simulate() -> JSON out,
# and hands the big frame array over separately as a float32 buffer (much faster than JSON for ~1.6 million numbers).

_last_frames = None


def _clean(a):
    """JSON cannot hold NaN: turn non-finite numbers into null."""
    return [None if not np.isfinite(v) else float(v) for v in a]


def run_for_web(params_json, progress=None):
    """Run from a JSON string of parameters; return JSON metadata. Fetch the frames afterwards with get_frames()."""
    global _last_frames
    res = simulate(json.loads(params_json), progress)
    _last_frames = np.ascontiguousarray(res.pop('frames'), dtype=np.float32)
    meta = {k: (_clean(v) if isinstance(v, np.ndarray) else v) for k, v in res.items()}
    meta.update(x=res['x'].tolist(), z=res['z'].tolist(), nx=len(res['x']), nz=len(res['z']), nframes=NFRAMES)
    return json.dumps(meta)


def get_frames():
    return _last_frames
