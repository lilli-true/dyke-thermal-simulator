"""
dyke_sim.py -- 2D heat diffusion from a dyke intruding into host rock above a magma chamber.

Standalone, importable solver (numpy + scipy only; no user-interface code).

    dT/dt = kappa * ( d2T/dx2 + d2T/dz2 )

* non-uniform (stretched) grid: fine core around chamber/dyke, geometric growth outside it
* time schemes (theta method):  implicit backward Euler (theta=1), Crank-Nicolson (0.5), explicit FTCS (0)
* adaptive time step (implicit / CN): dt doubles-by-sqrt-steps while the largest change per step is small
  and shrinks (step redone) when it is too large;  or a fixed dt chosen by the user
* magma recharge by a plume: source term  S = lambda(t) * f_src * (T_recharge - T)  acting in the chamber
  (and optionally a feeder conduit below it) during user-defined events (start, duration, interval, count)
* boundary conditions per edge: 'fixed' temperature (Dirichlet) or 'insulating' (zero heat flux)

Units: km, years, degrees C.   Used by the web app (worker.js via Pyodide) and by notebooks/tests:

    import dyke_sim
    res = dyke_sim.simulate(dyke_sim.default_params())
"""
import json
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ---------------------------------------------------------------- parameters
YR = 3.15576e7                                   # seconds per year

# thermal diffusivity [1e-6 m^2/s]: typical textbook values (approximate)
ROCKS = {
    'Granite': 1.2, 'Basalt': 0.7, 'Gneiss': 1.3, 'Sandstone': 1.1,
    'Limestone': 0.9, 'Shale': 0.5, 'Quartzite': 2.0, 'Rock salt': 3.0,
}

X_MIN, X_MAX = 0.0, 30.0                         # domain [km]
Z_MIN, Z_MAX = 0.0, 20.0                         # z = depth, positive down
H_FINE, GROWTH = 0.20, 1.15                      # core spacing [km], growth ratio outside the core
X_CORE, Z_CORE = (7.0, 23.0), (0.0, 17.0)
CHAMBER = dict(cx=15.0, cz=14.5, rx=5.0, rz=2.0)  # elliptical magma chamber [km]

NFRAMES = 161                                    # stored frames (frame 0 is t = 0, others log-spaced)
DT_MIN = 0.5                                     # smallest adaptive step [yr]
DT_LEVELS = DT_MIN * 2.0 ** np.arange(40)
DT_FRAC = 0.15                                   # dt <= DT_FRAC * elapsed time (keeps log frames accurate)
NSUB = 6                                         # sub-samples per cell side for the initial state
MAX_STEPS = 30000


def default_params():
    return dict(x0=15.0, z0=12.5, dip=90.0, length=10.0, width_m=200.0,
                T_magma=1200.0, T_chamber=800.0, T_host=15.0, t_end_kyr=200.0, rock='Granite',
                bc_top='fixed', bc_sides='fixed', bc_bottom='fixed',
                scheme='implicit', step_mode='adaptive', tol_pct=3.0, dt_fixed=50.0, frame_spacing='log',
                recharge=True, rch_T=1250.0, rch_n=3, rch_t0_kyr=40.0, rch_dur_kyr=5.0,
                rch_interval_kyr=50.0, rch_rate=0.5, rch_conduit=True, rch_conduit_w=1.0)


# ---------------------------------------------------------------- grid
def stretched_axis(lo, hi, core_lo, core_hi, h, r):
    """1D grid: uniform spacing h on [core_lo, core_hi], spacing growing by ratio r outside."""
    core = np.linspace(core_lo, core_hi, int(round((core_hi - core_lo) / h)) + 1)

    def outward(total):
        n = 1
        while h * r * (r ** n - 1) / (r - 1) < total:
            n += 1
        cum = np.cumsum(h * r ** np.arange(1, n + 1))
        return cum * total / cum[-1]            # rescale so the last node lands exactly on the edge

    parts = [core]
    if core_lo > lo:
        parts.insert(0, core_lo - outward(core_lo - lo)[::-1])
    if core_hi < hi:
        parts.append(core_hi + outward(hi - core_hi))
    return np.concatenate(parts)


def control_widths(a):
    h = np.diff(a)
    return np.r_[h[0] / 2, (h[:-1] + h[1:]) / 2, h[-1] / 2]


def set_grid(h_fine=H_FINE):
    """(Re)build the module-level grid for a given core spacing [km]. Used for convergence tests."""
    global x, z, nx, nz, X, Z, DX_MIN, wx, wz, cell_area, I_all, _grid_h
    x = stretched_axis(X_MIN, X_MAX, X_CORE[0], X_CORE[1], h_fine, GROWTH)
    z = stretched_axis(Z_MIN, Z_MAX, Z_CORE[0], Z_CORE[1], h_fine, GROWTH)
    nx, nz = len(x), len(z)
    X, Z = np.meshgrid(x, z)                        # shape (nz, nx)
    DX_MIN = float(min(np.diff(x).min(), np.diff(z).min()))
    wx, wz = control_widths(x), control_widths(z)
    cell_area = wz[:, None] * wx[None, :]
    I_all = sp.identity(nx * nz, format='csr')
    _grid_h = h_fine


_grid_h = None
set_grid(H_FINE)


# ---------------------------------------------------------------- finite-difference operator
def second_derivative_matrix(a, lo='fixed', hi='fixed'):
    """d2/da2 on a non-uniform grid. 'fixed' ends: empty row (node held fixed). 'insulating': mirror ghost node."""
    n = len(a)
    h = np.diff(a)
    hm, hp = h[:-1], h[1:]
    lower = 2.0 / (hm * (hm + hp))
    upper = 2.0 / (hp * (hm + hp))
    r = np.arange(1, n - 1)
    rows, cols, vals = [r, r, r], [r - 1, r, r + 1], [lower, -(lower + upper), upper]
    if lo == 'insulating':
        rows.append(np.array([0, 0])); cols.append(np.array([0, 1]))
        vals.append(np.array([-2.0, 2.0]) / h[0] ** 2)
    if hi == 'insulating':
        rows.append(np.array([n - 1, n - 1])); cols.append(np.array([n - 1, n - 2]))
        vals.append(np.array([-2.0, 2.0]) / h[-1] ** 2)
    return sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(n, n)).tocsr()


def build_operator(bc_top, bc_sides, bc_bottom):
    """2D Laplacian L (T flattened with x fastest) and the boolean mask of fixed-temperature nodes."""
    Lx = second_derivative_matrix(x, bc_sides, bc_sides)
    Lz = second_derivative_matrix(z, bc_top, bc_bottom)
    L = sp.kron(sp.identity(nz), Lx) + sp.kron(Lz, sp.identity(nx))
    fixed = np.zeros((nz, nx), dtype=bool)
    if bc_top == 'fixed':
        fixed[0, :] = True
    if bc_bottom == 'fixed':
        fixed[-1, :] = True
    if bc_sides == 'fixed':
        fixed[:, 0] = fixed[:, -1] = True
    L = (sp.diags((~fixed).ravel().astype(float)) @ L).tocsr()      # fixed nodes: no diffusion
    return L, fixed


# ---------------------------------------------------------------- geometry / initial state
def dyke_mask(Xp, Zp, g):
    """Inside the dyke? g: base (x0,z0), dip = angle [deg] counter-clockwise from +x (90 = up), length, width [km]."""
    th = np.deg2rad(g['dip'])
    d = (np.cos(th), -np.sin(th))
    n = (np.sin(th), np.cos(th))
    s = (Xp - g['x0']) * d[0] + (Zp - g['z0']) * d[1]
    q = (Xp - g['x0']) * n[0] + (Zp - g['z0']) * n[1]
    return (s >= 0) & (s <= g['length']) & (np.abs(q) <= g['width'] / 2)


def chamber_mask(Xp, Zp):
    return ((Xp - CHAMBER['cx']) / CHAMBER['rx']) ** 2 + ((Zp - CHAMBER['cz']) / CHAMBER['rz']) ** 2 <= 1.0


def initial_state(g, T_magma, T_chamber, T_host, fixed):
    """T[iz,ix] at t=0 plus area weights of chamber and dyke (sub-sampled so thin dykes keep their heat)."""
    f_dyke = np.zeros((nz, nx)); f_ch = np.zeros((nz, nx)); T0 = np.zeros((nz, nx))
    offs = (np.arange(NSUB) + 0.5) / NSUB - 0.5
    for ox in offs:
        for oz in offs:
            Xs = X + ox * wx[None, :]
            Zs = Z + oz * wz[:, None]
            in_ch = chamber_mask(Xs, Zs)
            in_dk = dyke_mask(Xs, Zs, g) & ~in_ch
            Ts = np.full((nz, nx), T_host, dtype=float)
            Ts[in_dk] = T_magma
            Ts[in_ch] = T_chamber
            T0 += Ts; f_ch += in_ch; f_dyke += in_dk
    n = NSUB * NSUB
    T0 /= n
    T0[fixed] = T_host
    return T0, f_ch / n * cell_area, f_dyke / n * cell_area


def source_fraction(conduit, width):
    """Area fraction [0..1] of each node's control volume lying in the chamber (+ feeder conduit below it)."""
    f = np.zeros((nz, nx))
    offs = (np.arange(NSUB) + 0.5) / NSUB - 0.5
    for ox in offs:
        for oz in offs:
            Xs = X + ox * wx[None, :]
            Zs = Z + oz * wz[:, None]
            m = chamber_mask(Xs, Zs)
            if conduit:
                m |= (np.abs(Xs - CHAMBER['cx']) <= width / 2) & (Zs >= CHAMBER['cz'])
            f += m
    return f / (NSUB * NSUB)


def recharge_events(p, t_end):
    """List of (t_start, t_end) [yr] of the recharge events that begin before the end of the run."""
    if not p['recharge']:
        return []
    dur = p['rch_dur_kyr'] * 1e3
    gap = max(p['rch_interval_kyr'] * 1e3, dur * 1.001)           # events cannot overlap
    ev = [(p['rch_t0_kyr'] * 1e3 + k * gap, p['rch_t0_kyr'] * 1e3 + k * gap + dur) for k in range(int(p['rch_n']))]
    return [(a, b) for a, b in ev if a < t_end]


def weighted_mean(T, W):
    s = W.sum()
    return float((T * W).sum() / s) if s > 0 else float('nan')


# ---------------------------------------------------------------- time stepping
def simulate(p, progress=None):
    """Run one simulation. p: dict (see default_params). Returns dict with frames (NFRAMES,nz,nx) float32 and histories."""
    q = default_params(); q.update(p); p = q
    if p.get('h_fine', H_FINE) != _grid_h:
        set_grid(p.get('h_fine', H_FINE))              # grid spacing can be overridden (convergence tests)
    g = dict(x0=p['x0'], z0=p['z0'], dip=p['dip'], length=p['length'], width=p['width_m'] / 1000.0)
    Tm, Tc, Th = float(p['T_magma']), float(p['T_chamber']), float(p['T_host'])
    kappa = ROCKS[p['rock']] * 1e-6 * YR / 1e6                       # km^2/yr
    L, fixed = build_operator(p['bc_top'], p['bc_sides'], p['bc_bottom'])
    T0, W_ch, W_dk = initial_state(g, Tm, Tc, Th, fixed)

    theta = {'implicit': 1.0, 'crank-nicolson': 0.5, 'explicit': 0.0}[p['scheme']]
    adaptive = p['step_mode'] == 'adaptive'
    t_end = float(p['t_end_kyr']) * 1e3
    contrast = max(Tm, Tc, Th) - min(Tm, Tc, Th)
    tol = max(p['tol_pct'] / 100.0 * contrast, 0.5)                   # target max |dT| per step
    blow = 20.0 * max(contrast, 1.0) + 100.0                          # blow-up detector

    events = recharge_events(p, t_end)
    lam, T_rch, F = 0.0, float(p['rch_T']), None
    if events:
        lam = p['rch_rate'] / 1e3                                     # 1/yr
        F = sp.diags((source_fraction(p['rch_conduit'], p['rch_conduit_w']) * (~fixed)).ravel())
    bounds = sorted({b for e in events for b in e if 0 < b <= t_end})
    M0 = kappa * L
    M1 = (kappa * L - lam * F).tocsr() if events else M0
    s_vec = lam * (F @ np.full(nx * nz, T_rch)) if events else None
    dt_stab = 1.0 / (kappa * (-L.diagonal()).max() + lam)            # explicit stability limit (Gershgorin)
    dt_const = None
    if theta == 0.0:
        dt_const = 0.9 * dt_stab if adaptive else float(p['dt_fixed'])
    elif not adaptive:
        dt_const = float(p['dt_fixed'])
    if dt_const is not None:
        dt_const = max(dt_const, t_end / MAX_STEPS)                   # cap the number of steps

    cache = {}

    def advance(T, dt, active=False):
        M = M1 if active else M0
        src = dt * s_vec if active else 0.0
        if theta == 0.0:
            return T + dt * (M @ T) + src
        key = (dt, active)
        if key not in cache:
            A = (I_all - theta * dt * M).tocsc()
            B = None if theta == 1.0 else (I_all + (1 - theta) * dt * M).tocsr()
            cache[key] = (spla.splu(A), B)
        lu, B = cache[key]
        return lu.solve((T if B is None else B @ T) + src)

    def next_boundary(t):
        for b in bounds:
            if b > t + 1e-6:
                return b
        return None

    def is_active(tm):
        return any(a <= tm < b for a, b in events)

    if p['frame_spacing'] == 'linear':
        out_t = np.linspace(0.0, t_end, NFRAMES)
    else:
        out_t = np.r_[0.0, np.geomspace(1.0, t_end, NFRAMES - 1)]
    frames = np.zeros((NFRAMES, nz, nx), dtype=np.float32)
    frames[0] = T0

    T = T0.ravel().copy()
    t, idx, out_i, nsteps = 0.0, 0, 1, 0
    h_t, h_dt = [0.0], [dt_const if dt_const else DT_LEVELS[0]]
    h_c, h_d = [weighted_mean(T0, W_ch)], [weighted_mean(T0, W_dk)]
    unstable_t, last_report = None, 0.0

    with np.errstate(all='ignore'):
        while out_i < NFRAMES:
            if dt_const is None:
                while idx > 0 and t > 0 and DT_LEVELS[idx] > DT_FRAC * t:
                    idx -= 1
                while True:
                    dt = DT_LEVELS[idx]
                    nb = next_boundary(t)
                    if nb is not None and dt > nb - t + 1e-9:           # never straddle an event boundary
                        dt = nb - t
                    Tn = advance(T, dt, is_active(t + 0.5 * dt))
                    dmax = np.abs(Tn - T).max()
                    if dmax > 2 * tol and idx > 0:                      # too big -> reject, shrink
                        idx -= 1
                        continue
                    break
            else:
                dt = dt_const
                nb = next_boundary(t)
                if nb is not None and dt > nb - t + 1e-9:
                    dt = nb - t
                Tn = advance(T, dt, is_active(t + 0.5 * dt))
                dmax = 0.0
            t_new = t + dt

            if not np.isfinite(Tn).all() or np.abs(Tn - Th).max() > blow:   # numerical instability
                unstable_t = t_new
                Tn = np.clip(np.nan_to_num(Tn, nan=Th, posinf=Th + blow, neginf=Th - blow), Th - blow, Th + blow)
                while out_i < NFRAMES:
                    frames[out_i] = Tn.reshape(nz, nx)
                    out_i += 1
                T, t = Tn, t_new
                h_t.append(t); h_dt.append(dt); h_c.append(weighted_mean(T.reshape(nz, nx), W_ch))
                h_d.append(weighted_mean(T.reshape(nz, nx), W_dk))
                break

            while out_i < NFRAMES and out_t[out_i] <= t_new:               # interpolate onto frame times
                w = (out_t[out_i] - t) / dt
                frames[out_i] = (T + w * (Tn - T)).reshape(nz, nx)
                out_i += 1
            T, t, nsteps = Tn, t_new, nsteps + 1
            Tg = T.reshape(nz, nx)
            h_t.append(t); h_dt.append(dt)
            h_c.append(weighted_mean(Tg, W_ch)); h_d.append(weighted_mean(Tg, W_dk))
            if dt_const is None and dmax < 0.5 * tol and idx < len(DT_LEVELS) - 1 and dt >= DT_LEVELS[idx] * 0.999:
                idx += 1
            if progress is not None and nsteps % 20 == 0:
                now = time.time()
                if now - last_report > 0.25:
                    last_report = now
                    progress(min(out_i / NFRAMES, 1.0), float(t), float(dt))

    return dict(frames=frames, times=out_t, hist_t=np.array(h_t), hist_dt=np.array(h_dt),
                hist_c=np.array(h_c), hist_d=np.array(h_d), nsteps=nsteps, nfact=len(cache),
                kappa=kappa, dt_stab=dt_stab, dx_min=DX_MIN, x=x.copy(), z=z.copy(), unstable_t=unstable_t,
                scheme=p['scheme'], step_mode=p['step_mode'], dt_used=dt_const,
                events=[list(e) for e in events], frame_spacing=p['frame_spacing'], rch_T=T_rch)


# ---------------------------------------------------------------- web interface helpers (Pyodide)
_last_frames = None


def _clean(a):
    return [None if not np.isfinite(v) else float(v) for v in a]


def run_for_web(params_json, progress=None):
    """Run from JSON parameters; returns JSON metadata. Frames are fetched with get_frames()."""
    global _last_frames
    res = simulate(json.loads(params_json), progress)
    _last_frames = np.ascontiguousarray(res.pop('frames'), dtype=np.float32)
    meta = {k: (_clean(v) if isinstance(v, np.ndarray) else v) for k, v in res.items()}
    meta.update(x=x.tolist(), z=z.tolist(), nx=nx, nz=nz, nframes=NFRAMES)
    return json.dumps(meta)


def get_frames():
    return _last_frames
