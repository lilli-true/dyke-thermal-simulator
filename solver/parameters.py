"""
parameters.py -- every constant and default setting of the model in one place.

Units used everywhere in the solver:  length = km,  time = years,  temperature = deg C.
(Thermal diffusivity is therefore in km^2/yr; 1e-6 m^2/s  ==  3.156e-5 km^2/yr.)
"""
import numpy as np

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
