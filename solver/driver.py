"""
driver.py -- the driver: sets up one run and marches it forward in time.

Pipeline (each numbered block below is explained in solver/WALKTHROUGH.md):
  1. grid                      grid.py
  2. Laplacian + boundaries    operators.py
  3. initial temperature       geometry.py
  4. recharge source           geometry.py / timestepping.py
  5. choose the time scheme    timestepping.py
  6. time loop with ADAPTIVE step control, event boundaries, frame interpolation and a blow-up detector
"""
import time

import numpy as np
import scipy.sparse as sp

from .geometry import initial_state, source_fraction, weighted_mean
from .grid import get_grid
from .operators import build_operator
from .parameters import (DT_FRAC, DT_LEVELS, H_FINE, MAX_STEPS, NFRAMES, default_params, kappa_km2_per_yr)
from .timestepping import (THETA, RechargeSchedule, ThetaStepper, explicit_stability_limit, recharge_events)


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
