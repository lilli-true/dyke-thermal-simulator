"""
geometry.py -- where the dyke, chamber and recharge plume are, and the initial temperature field.

The dyke is a rectangle (base point, angle, length, width), the chamber an ellipse, and the plume source is the
chamber plus an optional vertical feeder conduit below it. All are described by "masks" that say whether a point
is inside, and are turned into node values by SUB-SAMPLING: each node's control volume is tested at NSUB x NSUB
points and the inside fraction is used. This conserves heat content for thin dykes (narrower than a cell) and
gives smooth, not stair-stepped, edges.
"""
import numpy as np

from .parameters import CHAMBER, NSUB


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
