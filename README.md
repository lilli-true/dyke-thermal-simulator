# Dyke thermal simulator

**Live app: https://lilli-true.github.io/dyke-thermal-simulator/**

An interactive 2D model of heat diffusion from a magma dyke intruding into host rock above a magma chamber, including
repeated **plume recharge** of the chamber. The numerical solver is written in Python and runs **directly in the
browser** (Pyodide inside a Web Worker, so the page stays responsive). There is no backend.

Course: GPGN 436/536 final project (parabolic PDEs).

## Problem and model

Heat conduction in a homogeneous rock with thermal diffusivity kappa:

```
dT/dt = kappa * ( d2T/dx2 + d2T/dz2 )  +  S(x, z, t)
```

* Domain 30 km x 20 km (x horizontal, z depth), elliptical chamber (10 x 4 km), dyke of user-chosen position, angle
  (0-360 deg), width and length.
* **Spatial gradient:** non-uniform (stretched) grid, 0.2 km spacing in the core around chamber and dyke growing by
  15 % per cell toward the edges. Finite differences use the 3-point formula for non-uniform spacing.
* **Time stepping (theta method):** implicit backward Euler (default), Crank-Nicolson, or explicit FTCS, with
  **adaptive** steps (dt grows while the largest change per step is small and is cut, with the step redone, when it is
  too large) or a user-fixed dt. Sparse LU factorisations are cached per step size. The app reports the stability
  number r = kappa*dt/dx^2 and the explicit stability limit; an explicit run above the limit blows up and is flagged.
* **Boundary conditions** per edge: fixed temperature or insulating (zero flux).
* **Host rock types** (granite, basalt, gneiss, sandstone, limestone, shale, quartzite, rock salt) set kappa
  (typical textbook values, approximate; one kappa is used for the whole domain).
* **Plume recharge:** during user-defined events the chamber (and an optional feeder conduit below it) is pulled toward
  the recharge magma temperature, `S = lambda * f * (T_recharge - T)`. Settings: recharge temperature, number of
  events, first event time, duration, recurrence interval, mixing rate lambda, conduit on/off and width. Time steps never
  straddle an event boundary.
* Outputs: animated temperature field with contours (units: deg C, km, years), dyke/chamber/transect cards, chamber
  mean temperature for every run, dt versus time with the explicit stability limit, dyke and chamber mean temperature,
  and a temperature profile across the dyke.

Not modelled: advection/convection, latent heat, temperature-dependent properties, magma mechanics. Boundaries are
artificial; very narrow dykes are limited by the grid (initial state is sub-sampled so heat content is conserved).

## Run it

**Online:** open the link above. The first load downloads Pyodide and SciPy (a few seconds) and then runs a default
simulation automatically. Internet access is required to load the runtime from jsDelivr.

**Locally (browser app):**

```bash
python -m http.server 8000
# open http://localhost:8000
```

(It will not work from `file://` because the worker fetches the Python files in `solver/`.)

**Locally (solver only):**

```bash
pip install -r requirements.txt
python -c "import solver; r = solver.simulate(solver.default_params()); print(r['hist_c'][-1])"
jupyter notebook verification.ipynb
```

## Usage

1. In the setup panel click and drag to place the dyke (press at its base, drag toward the tip), or use the sliders.
2. Choose rock type, temperatures, boundary conditions, time-stepping options and recharge events.
3. Press **Run simulation**. Use Play/Pause, Reset and the time slider to move through the years; the Speed slider
   defaults to 2x. Changing settings requires a new run; chamber curves from earlier runs stay on the first chart.

## Working example and expected results

Defaults (granite, dyke 200 m wide, 10 km long, 90 deg, base at x = 15, z = 12.5 km; dyke / chamber / host
1200 / 800 / 15 deg C; fixed-temperature edges; implicit adaptive; recharge 1250 deg C, 3 events of 5 kyr starting at
40 kyr every 50 kyr, mixing rate 0.5 per kyr, 1 km conduit; 200 kyr run). Expected chamber mean temperature:

| t (kyr) | 0 | 30 | 44 | 60 | 100 | 199.9 |
|---|---|---|---|---|---|---|
| T (deg C) | 782.68 | 479.41 | 1074.25 | 921.52 | 1084.01 | 823.13 |

with 318 adaptive steps, dt growing from 0.5 yr to about 4100 yr and 27 matrix factorisations (also printed by the last
cell of `verification.ipynb`). Without recharge (untick "Enable recharge events") the same run takes 124 steps.

## Verification

`verification.ipynb` (saved with outputs) imports the `solver` package, the same code the web worker loads, and compares
it with the analytical erf solution for a thick vertical dyke cooling in a homogeneous medium. It reports RMSE and
maximum error, convergence with grid spacing (observed order about 2.9 on the coarse grids) and with time step
(observed order about 0.96, first order as expected for backward Euler), the adaptive-step behaviour, and discusses
limitations.

## Repository layout

| file | purpose |
|---|---|
| `solver/` | **the numerical solver** as a small Python package: `parameters.py`, `grid.py`, `operators.py`, `geometry.py`, `timestepping.py`, `driver.py` (+ `web.py` glue). Start with `solver/WALKTHROUGH.md` |
| `solver/WALKTHROUGH.md` | step-by-step explanation of what the solver does (for presenting) |
| `solver/walkthrough.ipynb` | runnable demos of each idea: grid, operator, initial state, time steps, stability, adaptive steps |
| `index.html`, `app.js` | browser user interface |
| `worker.js` | Web Worker that loads Pyodide and runs the `solver` package |
| `verification.ipynb` | analytical verification with outputs |
| `requirements.txt` | Python dependencies for the solver and notebook |
| `.github/workflows/pages.yml` | GitHub Actions workflow that deploys the site to GitHub Pages |
| `desktop/dyke_diffusion.py` | earlier desktop (matplotlib) version of the model |

## Deployment

Settings > Pages > Source: **GitHub Actions**. The workflow copies `index.html`, `app.js`, `worker.js` and the `solver/*.py`
modules into a site folder and deploys it on every push to `main`. The solver exists once in the repository, so the
notebooks and the website always test and run the same code.

Dependency versions in the browser: Pyodide 0.26.4 (jsDelivr CDN) with its bundled NumPy 1.26.4 and SciPy 1.12.0.

## Version history

The repository history is preserved. The first version of the project (before the current solver and interface) is
tagged `v1-initial`; to compare or roll back, use `git diff v1-initial` or `git revert` the latest commits.

## AI use and references

AI tools: Claude (Anthropic), through Claude Code, was used to help write and debug the Python solver, the browser
interface, the worker integration, the deployment workflow and the verification notebook. An earlier version of the
project was drafted with ChatGPT (OpenAI). The author reviewed the code and is responsible for the scientific
correctness and interpretation of the results.

References: course notebook *05 Parabolic PDEs* (GPGN 436/536, Colorado School of Mines) for the finite-difference and
implicit time-stepping approach; Pyodide (https://pyodide.org); NumPy and SciPy (sparse LU, special functions);
typical rock thermal diffusivities from standard geophysics textbooks (approximate values, not site specific).
