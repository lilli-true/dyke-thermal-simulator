"""
timestepping.py -- advancing the temperature in time (the heart of the solver).

After discretising space, the PDE becomes a system of ODEs   dT/dt = M T + s   with
    M = kappa * L                       (diffusion; L from operators.py)
    M = kappa * L - lam * F             (during a recharge event: extra relaxation toward the plume magma)
    s = lam * F * T_recharge            (the source term, constant during a step)
For one step of size dt the "theta method" is
    T_new - T = dt * [ theta * (M T_new + s)  +  (1 - theta) * (M T + s) ]
    theta = 1    backward Euler / IMPLICIT   : (I - dt M) T_new = T + dt s        -> unconditionally stable, 1st order
    theta = 1/2  Crank-Nicolson              : (I - dt M/2) T_new = (I + dt M/2) T + dt s   -> stable, 2nd order
    theta = 0    forward Euler / EXPLICIT    : T_new = T + dt (M T + s)          -> cheap, but stable only if dt <= dt_stab
The implicit schemes require solving a sparse linear system every step. We factorise the matrix once (sparse LU)
and CACHE the factorisation for each (dt, event-active) pair, so repeated step sizes cost almost nothing.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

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
