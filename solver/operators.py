"""
operators.py -- the finite-difference Laplacian and the boundary conditions.

GOAL: turn the PDE   dT/dt = kappa * (T_xx + T_zz)   into a matrix equation   dT/dt = kappa * L @ T
where T is the vector of all node temperatures and L is a sparse matrix ("the Laplacian").

STEP 1 (1D): second derivative on a NON-uniform grid. For a node with left gap hm and right gap hp,
    T'' ~ 2/(hm+hp) * [ (T[i+1]-T[i])/hp - (T[i]-T[i-1])/hm ]
         =  2/(hm(hm+hp)) * T[i-1]  -  2/(hm hp) * T[i]  +  2/(hp(hm+hp)) * T[i+1]
   (for equal gaps h this is the familiar (T[i-1] - 2 T[i] + T[i+1]) / h^2).

STEP 2 (2D): L = Lz (acting down columns) + Lx (acting along rows), combined with Kronecker products
   so that each row of L has at most 5 non-zeros (the node and its 4 neighbours).

STEP 3 (boundaries):
   'fixed'      (Dirichlet)  the edge nodes are held at the host temperature  -> we zero their rows of L,
                             so their temperature never changes.
   'insulating' (Neumann)    zero heat flow through the edge. A mirror "ghost node" gives, for the first node,
                             T'' ~ 2 (T[1] - T[0]) / h^2.
"""
import numpy as np
import scipy.sparse as sp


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
