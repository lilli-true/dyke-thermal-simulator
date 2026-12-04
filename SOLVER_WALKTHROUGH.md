# Solver walkthrough (for the presentation)

`solver.py` is the numerical engine of the app. It is one plain-Python file (NumPy + SciPy) with no web code in
the numerics, so it can be imported, tested and explained on its own. The browser runs exactly this file through Pyodide.

| section of `solver.py` | what it does |
|---|---|
| §1 parameters | constants, rock table, default scenario |
| §2 grid | the stretched (non-uniform) grid |
| §3 operators | finite-difference Laplacian + boundary conditions -> a sparse matrix `L` |
| §4 geometry | dyke / chamber / plume masks and the initial temperature |
| §5 time stepping | explicit / implicit / Crank-Nicolson stepper, stability limit, recharge schedule |
| §6 driver | `simulate()`: the time loop with ADAPTIVE steps |
| §7 browser glue | JSON in/out for the web page (not part of the numerics) |

Companions: `solver_walkthrough.ipynb` (runnable demos of every idea below, open it while presenting) and
`verification.ipynb` (comparison with an analytical solution).

**One-sentence summary:** *we discretise the 2D heat equation on a stretched grid with finite differences, which turns
it into one big sparse linear system per time step, and we solve that system implicitly with an adaptive time step so
the model can run from days-to-years near the dyke to hundreds of thousands of years in the chamber.*

---

## 1. The problem (solver.py §1)

Heat conduction in rock, with a source for magma recharge:

```
dT/dt = kappa * ( d2T/dx2 + d2T/dz2 )  +  S(x, z, t)
```

* `kappa` is the thermal diffusivity (granite 1.2e-6 m^2/s = 3.2e-5 km^2/yr). The rock dropdown just changes `kappa`.
* Units inside the solver: **km, years, deg C**.
* Setup: a 30 x 20 km domain (z is depth, positive down), an elliptical chamber (10 x 4 km), a dyke (base, angle,
  length, width) and a uniform host temperature.
* `S` is zero except during recharge events (section 6).

**Talking point:** the equation is *parabolic*: heat diffuses, information travels infinitely fast but decays quickly.
That is why implicit methods work well and why the time scale is set by `L^2 / kappa` (a 200 m dyke cools in
~1 kyr, a 10 km-wide chamber in several hundred kyr).

## 2. Space: the stretched grid (solver.py §2)

* Temperature is stored at grid **nodes** in an array `T[iz, ix]`; flattened row by row, `index = iz*nx + ix`.
* **Spatial gradient:** uniform fine spacing (0.2 km) in a core region around the chamber and dyke; outside it the
  spacing grows by a factor 1.15 per cell (`stretched_axis`). Result: **107 x 94 = 10,058 unknowns**, fine where the
  temperature changes quickly and coarse where nothing happens.
* `control_widths` gives each node a small area (half the gap to each neighbour); these areas are used for averages
  (chamber mean temperature) and when painting the initial state.

**Talking point:** a uniform 0.2 km grid over the whole domain would need 150 x 100 nodes; the stretched grid
saves roughly a third of the unknowns, and the saving grows if the domain is enlarged.

## 3. Space: the finite-difference Laplacian (solver.py §3)

Replace derivatives by differences between neighbouring nodes. On a non-uniform grid, for a node with left gap `hm` and
right gap `hp`:

```
T''  ~  2/(hm(hm+hp)) * T[i-1]  -  2/(hm*hp) * T[i]  +  2/(hp(hm+hp)) * T[i+1]
```

(for equal gaps `h` this is the familiar `(T[i-1] - 2T[i] + T[i+1]) / h^2`). `second_derivative_matrix` builds this as a
sparse matrix; `build_operator` combines the x and z parts with Kronecker products into the 2D Laplacian `L`.

* `L` is **10,058 x 10,058 but sparse**: each row has at most 5 non-zeros (a node and its 4 neighbours).
* The PDE becomes the ODE system `dT/dt = kappa * L @ T`  ("method of lines").
* **Boundary conditions** (per edge, selectable in the app):
  * *fixed temperature* (Dirichlet): the edge node's row of `L` is set to zero, so it never changes;
  * *insulating* (Neumann): a mirror "ghost node" replaces the missing neighbour, giving `2(T[1]-T[0])/h^2`,
    which means zero heat flow through the edge.

**Talking point:** this is the same finite-difference idea as the course notebook, only (a) in 2D, (b) on a
non-uniform grid, (c) assembled as a sparse matrix so we can solve implicitly.

## 4. The initial condition (solver.py §4)

* Masks say whether a point is inside the dyke (a rotated rectangle: distance *along* and *across* the dyke axis
  from its base), the chamber (an ellipse) or the plume source.
* Each node is tested at 6 x 6 sub-points and gets the *fraction* inside. This keeps the heat content right for dykes
  thinner than a grid cell and avoids stair-stepped edges.
* The chamber is painted over the dyke where they overlap.
* `weighted_mean` gives the area-weighted chamber and dyke mean temperatures plotted in the app.

## 5. Time: three schemes in one formula (solver.py §5)

After discretising space we have `dT/dt = M T + s` with `M = kappa L`. One time step of size `dt` is the theta method:

| scheme | theta | equation | stability | accuracy |
|---|---|---|---|---|
| explicit (forward Euler) | 0 | `T_new = T + dt (M T + s)` | **only if dt <= dt_stab** | 1st order |
| **implicit (backward Euler)** | 1 | `(I - dt M) T_new = T + dt s` | **always stable** | 1st order |
| Crank-Nicolson | 1/2 | `(I - dt M/2) T_new = (I + dt M/2) T + dt s` | always stable | 2nd order |

* **Explicit stability limit** (`explicit_stability_limit`): by the Gershgorin theorem
  `dt_stab = 1 / (kappa * max(-diag L))`. On a uniform grid this is the classic `r = kappa dt / dx^2 <= 1/4`.
  Here `dt_stab` is 264 yr (233 yr with recharge on, because the source adds to the stiffness); the implicit solver
  takes steps of **4,000+ yr** (about 15x larger). The stability card and the "dt vs time" chart in the app show this directly.
* **Implicit schemes** need a linear solve every step. `ThetaStepper.advance` factorises the sparse matrix with a sparse LU
  (`scipy.sparse.linalg.splu`) and **caches the factorisation** per step size, so repeated step sizes are almost free
  (27 factorisations for ~320 steps in the default run).
* **Why implicit? (be honest about this)** For this coarse 0.2 km grid the explicit scheme would also finish a 200 kyr
  run in only ~860 steps, and each step is cheaper (no factorisation). The implicit advantage is that it is
  *unconditionally stable and the step is chosen for accuracy, not stability*: `dt_stab` shrinks with the **square of the grid spacing**
  (0.05 km grid -> ~16 yr -> ~12,000 steps); an explicit scheme cannot use the small steps at the start and the 4,000-yr steps at the end that
  the changing solution allows, and a user cannot break it by choosing a large step. Crank-Nicolson adds second-order accuracy.

**Demo:** in the app choose *Explicit* and *Fixed dt* above the limit: the red "numerically unstable" banner appears
and the solution explodes. Return to *Implicit* with the same dt: smooth and correct.

## 6. Recharge by a plume (solver.py §5, solver.py §4)

During an event the source term pulls the chamber (and the optional feeder conduit below it) toward the recharge magma:

```
S = lam * f(x,z) * (T_recharge - T)
```

`f` is the fraction of each node inside the chamber/conduit (`source_fraction`), `lam` is the mixing rate (per kyr).
It is linear in `T`, so it is simply folded into the matrix (`M = kappa L - lam F`) and handled *implicitly*; this keeps the
solve stable even for fast mixing. Each event closes a fraction `1 - exp(-lam * duration)` of the temperature gap.

* `recharge_events` turns "first event, duration, interval, number" into a list of `(start, end)` times.
* `RechargeSchedule.limit_dt` shortens a step so it **ends exactly on an event boundary**; the source is therefore
  never switched on/off mid-step, and a different matrix (with source) is used while an event is active.

## 7. The time loop and adaptive steps (solver.py §6)

`simulate()` runs in six blocks (numbered in the source): grid -> operator -> initial state -> recharge ->
choose scheme -> loop. The loop:

1. **Choose dt** from a ladder `0.5, 1, 2, 4, ... yr` (`DT_LEVELS`), so factorisations can be reused.
2. **Cap dt** to 15 % of the elapsed time (keeps the early log-spaced frames accurate) and to the next event boundary.
3. **Take the step** with `stepper.advance`.
4. **Error control:** `dmax = max |T_new - T|`.
   * `dmax > 2 * tol`: **reject** the step, halve dt, redo it.
   * `dmax < tol / 2`: the solution is changing slowly, so **double the step next time**.
   * `tol` = the "adaptive tolerance" slider (3 % of the temperature contrast by default).
5. **Blow-up detector:** if `T` becomes non-finite or `|T - T_host|` exceeds 20x the temperature contrast (an unstable
   explicit run), stop, flag the run and freeze the remaining frames.
6. **Frames:** the animation needs temperature at fixed output times, but steps jump over them, so the frame is
   linearly interpolated between `T` and `T_new`. Output times are log-spaced (dense early, sparse late) or linear.

**Result:** the default 200 kyr run takes **318 steps** with dt growing from 0.5 yr to ~4,100 yr. A fixed 0.5-yr
implicit run would need 400,000 steps.

## 8. Checking it is right (verification.ipynb in the repo root)

The same file (`solver.py`) is compared with the exact erf solution for a thick vertical dyke cooling in a uniform rock:
RMSE ~0.1 deg C on a 900 deg C contrast; the error falls ~second-order with grid spacing and **first order** with time
step (as expected for backward Euler). See the notebook for the plots and the discussion of limits.

## Likely questions (and short answers)

* **Why not solve with the FFT / analytical method?** Variable grid, boundary conditions and a source term break the
  simple closed forms; sparse implicit solves handle all of them.
* **Why backward Euler and not Crank-Nicolson?** Backward Euler damps the sharp initial jumps monotonically; CN is more
  accurate but can ring near discontinuities (select it in the app to see). Both are available.
* **Is the adaptive step controller rigorous?** It is a simple max-change controller (not an embedded error
  estimate): robust and cheap, and the notebook shows the error tracks the tolerance.
* **What is not modelled?** Advection/convection, latent heat of crystallisation, temperature-dependent properties,
  magma flow and dyke propagation; the diffusivity is uniform and the domain boundaries are artificial.
* **What limits accuracy?** Spatial resolution of the thinnest dyke (sub-sampling conserves its heat but not its shape)
  and the first-order time error right after emplacement.
