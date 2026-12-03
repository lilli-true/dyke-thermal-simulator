# %% [markdown]
# # Heat diffusion from a dyke intruding into host rock above a magma chamber
#
# Solves the 2D parabolic heat equation
#
#     dT/dt = kappa * ( d2T/dx2 + d2T/dz2 )
#
# with
#   * a non-uniform (stretched) grid: fine spacing around the chamber/dyke, coarser far away
#   * implicit (backward Euler) time stepping -> unconditionally stable
#   * adaptive time steps: dt grows while the solution changes slowly and shrinks when it does not
#
# Interactive part (matplotlib):
#   * click + drag in the "setup" panel to place the dyke (base point, angle 0-360 deg, length)
#   * sliders for angle, width, length, magma / chamber / host temperatures, duration
#   * dropdown to choose the host-rock type (sets the thermal diffusivity kappa)
#   * press "Run" -> heat animation on the right, chamber temperature history (all runs) on the left
#   * Play / Pause button and a time slider to scrub through the years
#
# Units: km, years, degrees C.   Run with:   python dyke_diffusion.py

# %%
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons
from matplotlib.patches import Ellipse, Polygon
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import RegularGridInterpolator

# %% [markdown]
# ## 1. Physical and numerical parameters

# %%
yr = 3.15576e7                       # seconds per year
kappa_SI = 1.0e-6                    # default thermal diffusivity of rock [m^2/s]
kappa = kappa_SI * yr / 1.0e6        # [km^2/yr]   (~3.2e-5)

# host-rock types: typical thermal diffusivity [1e-6 m^2/s] (textbook ranges, approximate)
rock_types = {
    'Granite': 1.2, 'Basalt': 0.7, 'Gneiss': 1.3, 'Sandstone': 1.1,
    'Limestone': 0.9, 'Shale': 0.5, 'Quartzite': 2.0, 'Rock salt': 3.0,
}
play_step = 2                        # frames advanced per timer tick (2 = twice as fast)

# domain [km]: x horizontal, z depth (positive down)
x_min, x_max = 0.0, 30.0
z_min, z_max = 0.0, 20.0

# spatial gradient: uniform fine core, grid spacing grows geometrically outside it
h_fine = 0.20                        # core grid spacing [km]
growth = 1.15                        # growth ratio of dx outside the core
x_core = (7.0, 23.0)
z_core = (0.0, 17.0)

# magma chamber (ellipse)
chamber = dict(cx=15.0, cz=14.5, rx=5.0, rz=2.0)

nframes = 161                        # frames stored for the animation (frame 0 is t = 0)
dt_min = 0.5                         # smallest time step [yr]
dt_levels = dt_min * 2.0 ** np.arange(40)   # allowed dt values (factorisations are cached)
dt_frac = 0.15                       # never let dt exceed this fraction of the elapsed time
nsub = 4                             # sub-sampling per cell side when painting the initial state


# %% [markdown]
# ## 2. Non-uniform grid

# %%
def stretched_axis(lo, hi, core_lo, core_hi, h, r):
    """1D grid: uniform spacing h on [core_lo, core_hi], spacing growing by ratio r outside."""
    n_core = int(round((core_hi - core_lo) / h)) + 1
    core = np.linspace(core_lo, core_hi, n_core)

    def outward(total):
        n = 1
        while h * r * (r ** n - 1) / (r - 1) < total:
            n += 1
        steps = h * r ** np.arange(1, n + 1)
        cum = np.cumsum(steps)
        return cum * total / cum[-1]          # rescale so the last point lands exactly on the edge

    parts = [core]
    if core_lo > lo:
        parts.insert(0, core_lo - outward(core_lo - lo)[::-1])
    if core_hi < hi:
        parts.append(core_hi + outward(hi - core_hi))
    return np.concatenate(parts)


x = stretched_axis(x_min, x_max, x_core[0], x_core[1], h_fine, growth)
z = stretched_axis(z_min, z_max, z_core[0], z_core[1], h_fine, growth)
nx, nz = len(x), len(z)
X, Z = np.meshgrid(x, z)             # arrays of shape (nz, nx)


def control_widths(a):
    """Width of the control volume around each node of a non-uniform axis."""
    h = np.diff(a)
    return np.r_[h[0] / 2, (h[:-1] + h[1:]) / 2, h[-1] / 2]


wx, wz = control_widths(x), control_widths(z)
cell_area = wz[:, None] * wx[None, :]


# %% [markdown]
# ## 3. Finite-difference operator on the non-uniform grid

# %%
def second_derivative_matrix(a):
    """d2/da2 on a non-uniform grid (3-point formula). Boundary rows are left empty."""
    n = len(a)
    h = np.diff(a)
    hm, hp = h[:-1], h[1:]
    lower = 2.0 / (hm * (hm + hp))
    upper = 2.0 / (hp * (hm + hp))
    mid = -(lower + upper)
    r = np.arange(1, n - 1)
    rows = np.r_[r, r, r]
    cols = np.r_[r - 1, r, r + 1]
    return sp.coo_matrix((np.r_[lower, mid, upper], (rows, cols)), shape=(n, n)).tocsr()


Lx = second_derivative_matrix(x)
Lz = second_derivative_matrix(z)
Ix, Iz = sp.identity(nx), sp.identity(nz)

# T is stored as T[iz, ix] and flattened row by row -> x is the fast index
L = sp.kron(Iz, Lx) + sp.kron(Lz, Ix)

interior = np.ones((nz, nx), dtype=bool)
interior[0, :] = interior[-1, :] = False
interior[:, 0] = interior[:, -1] = False
interior = interior.ravel()
L = (sp.diags(interior.astype(float)) @ L).tocsr()       # Dirichlet nodes: no diffusion
I_all = sp.identity(nx * nz, format='csr')


# %% [markdown]
# ## 4. Geometry (dyke + chamber) and initial temperature

# %%
def dyke_mask(Xp, Zp, g):
    """True where a point lies inside the dyke.
    g: base (x0,z0), angle [deg, counter-clockwise from +x, 90 = straight up], length, width [km]."""
    th = np.deg2rad(g['dip'])
    d = (np.cos(th), -np.sin(th))        # unit vector along the dyke (z is positive down)
    n = (np.sin(th), np.cos(th))         # unit vector across the dyke
    s = (Xp - g['x0']) * d[0] + (Zp - g['z0']) * d[1]
    q = (Xp - g['x0']) * n[0] + (Zp - g['z0']) * n[1]
    return (s >= 0) & (s <= g['length']) & (np.abs(q) <= g['width'] / 2)


def chamber_mask(Xp, Zp):
    return ((Xp - chamber['cx']) / chamber['rx']) ** 2 + ((Zp - chamber['cz']) / chamber['rz']) ** 2 <= 1.0


def initial_state(g, T_magma, T_chamber, T_host):
    """Initial T[iz,ix] plus area weights of chamber and dyke.
    Every node's control volume is sub-sampled so thin dykes (narrower than a cell) still carry the right heat."""
    f_dyke = np.zeros((nz, nx))
    f_chamber = np.zeros((nz, nx))
    T0 = np.zeros((nz, nx))
    offs = (np.arange(nsub) + 0.5) / nsub - 0.5
    for ox in offs:
        for oz in offs:
            Xs = X + ox * wx[None, :]
            Zs = Z + oz * wz[:, None]
            in_ch = chamber_mask(Xs, Zs)
            in_dk = dyke_mask(Xs, Zs, g) & ~in_ch
            Ts = np.full((nz, nx), T_host, dtype=float)
            Ts[in_dk] = T_magma
            Ts[in_ch] = T_chamber
            T0 += Ts
            f_chamber += in_ch
            f_dyke += in_dk
    n = nsub * nsub
    T0 /= n
    T0[~interior.reshape(nz, nx)] = T_host            # fixed far-field / surface temperature
    return T0, f_chamber / n * cell_area, f_dyke / n * cell_area


def weighted_mean(T, W):
    s = W.sum()
    return (T * W).sum() / s if s > 0 else np.nan


# %% [markdown]
# ## 5. Implicit, adaptive time stepping
#
# Backward Euler:  (I - kappa*dt*L) T^{n+1} = T^n.
# The step is chosen from the list `dt_levels`; the sparse LU factorisation of each level is cached.
# dt is increased when the largest temperature change in a step is small, decreased (and the step
# redone) when it is too large. Frames are linearly interpolated between steps at log-spaced times.

# %%
def run_simulation(g, T_magma, T_chamber, T_host, t_end, progress=None, kappa=kappa):
    T0, W_ch, W_dk = initial_state(g, T_magma, T_chamber, T_host)
    contrast = max(T_magma, T_chamber, T_host) - T_host
    tol = max(0.03 * contrast, 1.0)                       # target max change of T per step [C]

    out_t = np.r_[0.0, np.geomspace(1.0, t_end, nframes - 1)]
    frames = np.zeros((nframes, nz, nx), dtype=np.float32)
    frames[0] = T0

    lu_cache = {}

    def get_lu(i):
        if i not in lu_cache:
            lu_cache[i] = spla.splu((I_all - kappa * dt_levels[i] * L).tocsc())
        return lu_cache[i]

    T = T0.ravel().copy()
    t, idx, out_i, nsteps = 0.0, 0, 1, 0
    hist_t, hist_dt = [0.0], [dt_levels[0]]
    hist_c, hist_d = [weighted_mean(T0, W_ch)], [weighted_mean(T0, W_dk)]

    while out_i < nframes:
        # keep dt small relative to the elapsed time so log-spaced frames stay accurate
        while idx > 0 and t > 0 and dt_levels[idx] > dt_frac * t:
            idx -= 1
        while True:
            Tn = get_lu(idx).solve(T)
            dmax = np.abs(Tn - T).max()
            if dmax > 2 * tol and idx > 0:                # step too big -> reject and shrink
                idx -= 1
                continue
            break
        dt = dt_levels[idx]
        t_new = t + dt
        while out_i < nframes and out_t[out_i] <= t_new:  # interpolate onto the frame times
            w = (out_t[out_i] - t) / dt
            frames[out_i] = (T + w * (Tn - T)).reshape(nz, nx)
            out_i += 1
        T, t, nsteps = Tn, t_new, nsteps + 1
        Tg = T.reshape(nz, nx)
        hist_t.append(t); hist_dt.append(dt)
        hist_c.append(weighted_mean(Tg, W_ch)); hist_d.append(weighted_mean(Tg, W_dk))
        if dmax < 0.5 * tol and idx < len(dt_levels) - 1:  # step comfortably small -> grow
            idx += 1
        if progress is not None and nsteps % 5 == 0:
            progress(min(out_i / nframes, 1.0), t, dt)

    return dict(times=out_t, frames=frames, hist_t=np.array(hist_t), hist_dt=np.array(hist_dt),
                hist_c=np.array(hist_c), hist_d=np.array(hist_d), nsteps=nsteps, nfact=len(lu_cache))


def fmt_time(t):
    if t < 1e3:
        return f"{t:.0f} yr"
    if t < 1e6:
        return f"{t / 1e3:.1f} kyr"
    return f"{t / 1e6:.2f} Myr"


# %% [markdown]
# ## 6. Interactive figure

# %%
class DykeApp:
    cmap = plt.get_cmap('inferno')

    def __init__(self):
        self.g = dict(x0=15.0, z0=12.5, dip=90.0, length=10.0, width=0.2)
        self.res = None
        self.run_count = 0
        self.playing = False
        self.dragging = False
        self.hist_lines = []
        self.rock = 'Granite'
        self.build_figure()

    # ---------- layout ----------
    def build_figure(self):
        fig = self.fig = plt.figure(figsize=(16, 9))
        fig.suptitle('Dyke intrusion into host rock above a magma chamber  -  2D heat diffusion '
                     '(implicit, adaptive dt, stretched grid)', fontsize=12)

        # left: setup map, chamber history
        self.ax_setup = fig.add_axes([0.04, 0.575, 0.42, 0.34])
        self.ax_hist = fig.add_axes([0.075, 0.345, 0.385, 0.155])
        # right: animation, play controls, profile
        self.ax_map = fig.add_axes([0.52, 0.40, 0.42, 0.52])
        self.ax_prof = fig.add_axes([0.58, 0.10, 0.36, 0.16])

        # --- setup map ---
        ax = self.ax_setup
        ax.set_xlim(x_min, x_max); ax.set_ylim(z_max, z_min); ax.set_aspect('equal')
        ax.set_xlabel('x (km)'); ax.set_ylabel('depth z (km)')
        ax.set_title('SETUP  -  click & drag to place the dyke (base -> tip)', fontsize=10)
        self.ch_patch = Ellipse((chamber['cx'], chamber['cz']), 2 * chamber['rx'], 2 * chamber['rz'],
                                ec='w', lw=1)
        self.dk_patch = Polygon(np.zeros((4, 2)), closed=True, ec='w', lw=1)
        ax.add_patch(self.ch_patch); ax.add_patch(self.dk_patch)
        self.base_pt, = ax.plot([], [], 'wo', mec='k', ms=7)
        ax.axvspan(x_core[0], x_core[1], fc='none', ec='0.6', ls=':', lw=0.8)  # fine-grid core
        self.setup_txt = ax.text(0.01, 0.02, '', transform=ax.transAxes, color='w', fontsize=9, va='bottom')

        # --- history ---
        ax = self.ax_hist
        ax.set_xscale('log'); ax.set_xlabel('time (yr)'); ax.set_ylabel('chamber mean T (C)')
        ax.set_title('CHAMBER TEMPERATURE vs TIME  (one line per run)', fontsize=10)
        ax.grid(alpha=0.3, which='both')
        self.hist_marker = ax.axvline(1, color='k', lw=1, ls='--', visible=False)
        self.hist_dot, = ax.plot([], [], 'ko', ms=5)

        # --- animation map ---
        ax = self.ax_map
        T_init = np.full((nz, nx), 200.0)
        self.mesh = ax.pcolormesh(x, z, T_init, cmap=self.cmap, shading='nearest', vmin=0, vmax=1)
        ax.set_xlim(x_min, x_max); ax.set_ylim(z_max, z_min); ax.set_aspect('equal'); ax.set_anchor('N')
        ax.set_xlabel('x (km)'); ax.set_ylabel('depth z (km)')
        self.cbar = fig.colorbar(self.mesh, ax=ax, pad=0.02, fraction=0.04)
        self.cbar.set_label('T (C)')
        self.ch_out = Ellipse((chamber['cx'], chamber['cz']), 2 * chamber['rx'], 2 * chamber['rz'],
                              fc='none', ec='c', lw=0.8, ls='--')
        self.dk_out = Polygon(np.zeros((4, 2)), closed=True, fc='none', ec='c', lw=0.8, ls='--')
        ax.add_patch(self.ch_out); ax.add_patch(self.dk_out)
        self.map_title = ax.set_title('Press "Run" to simulate', fontsize=11)

        # --- profile across the dyke ---
        ax = self.ax_prof
        ax.set_xlabel('distance across dyke at its mid-length (km)'); ax.set_ylabel('T (C)')
        ax.set_title('TEMPERATURE PROFILE ACROSS THE DYKE', fontsize=10)
        ax.grid(alpha=0.3)
        self.prof_line, = ax.plot([], [], 'r', lw=2)

        # --- play controls (below the animation) ---
        self.btn_play = Button(fig.add_axes([0.52, 0.315, 0.07, 0.04]), 'Play')
        self.btn_play.on_clicked(self.toggle_play)
        ax_fs = fig.add_axes([0.65, 0.322, 0.27, 0.026])
        self.frame_slider = Slider(ax_fs, 'time', 0, nframes - 1, valinit=0, valstep=1, valfmt='%d')
        self.frame_slider.on_changed(self.on_frame)
        self.frame_slider.valtext.set_text('0 yr')

        # --- host-rock dropdown (button + pop-up list) ---
        self.btn_rock = Button(fig.add_axes([0.16, 0.272, 0.29, 0.026]), '')
        self.btn_rock.on_clicked(self.toggle_menu)
        self.update_rock_label()
        fig.text(0.155, 0.285, 'Host rock type', ha='right', va='center', fontsize=10)

        # --- parameter sliders (left, below history) ---
        spec = [  # key, label, min, max, init, step
            ('dip', 'Angle (deg, 90=up)', 0, 360, 90, 1),
            ('width', 'Dyke width (m)', 50, 1500, 200, 10),
            ('length', 'Dyke length (km)', 1, 18, 10, 0.5),
            ('T_magma', 'Dyke magma T (C)', 400, 1500, 1200, 10),
            ('T_chamber', 'Chamber T (C)', 400, 1500, 900, 10),
            ('T_host', 'Host rock T (C)', 0, 700, 300, 10),
            ('t_end', 'Duration (kyr)', 10, 1000, 200, 10),
        ]
        self.sl = {}
        y = 0.241
        for key, label, lo, hi, v0, st in spec:
            s = Slider(fig.add_axes([0.16, y, 0.29, 0.022]), label, lo, hi, valinit=v0, valstep=st)
            s.on_changed(self.on_param)
            self.sl[key] = s
            y -= 0.031
        self.btn_run = Button(fig.add_axes([0.16, 0.008, 0.12, 0.038]), 'Run simulation',
                              color='#b7e4c7', hovercolor='#95d5b2')
        self.btn_run.on_clicked(self.on_run)
        self.btn_clear = Button(fig.add_axes([0.31, 0.008, 0.12, 0.038]), 'Clear runs')
        self.btn_clear.on_clicked(self.on_clear)
        self.status = fig.text(0.52, 0.012, 'Place the dyke, set temperatures, press Run.', fontsize=10)

        # dropdown list (created last so it draws on top of the sliders)
        self.ax_menu = fig.add_axes([0.16, 0.06, 0.29, 0.21], zorder=50, facecolor='white')
        names = [f'{k}   (k = {v:g}e-6 m2/s)' for k, v in rock_types.items()]
        self.menu = RadioButtons(self.ax_menu, names, active=0)
        self.menu.on_clicked(self.on_rock)
        self.ax_menu.set_visible(False)

        # --- mouse ---
        fig.canvas.mpl_connect('button_press_event', self.on_press)
        fig.canvas.mpl_connect('motion_notify_event', self.on_motion)
        fig.canvas.mpl_connect('button_release_event', self.on_release)

        # animation timer
        self.timer = fig.canvas.new_timer(interval=40)
        self.timer.add_callback(self.tick)
        self.timer.start()

        self.draw_setup()

    # ---------- host rock dropdown ----------
    def update_rock_label(self):
        self.btn_rock.label.set_text(f'{self.rock}  (k = {rock_types[self.rock]:g}e-6 m2/s)   ▾')

    def toggle_menu(self, _):
        self.ax_menu.set_visible(not self.ax_menu.get_visible())
        self.fig.canvas.draw_idle()

    def on_rock(self, label):
        self.rock = label.split('   ')[0]
        self.update_rock_label()
        self.ax_menu.set_visible(False)
        self.fig.canvas.draw_idle()

    # ---------- geometry preview ----------
    def current_temps(self):
        return (self.sl['T_magma'].val, self.sl['T_chamber'].val, self.sl['T_host'].val)

    def dyke_polygon(self, g):
        th = np.deg2rad(g['dip'])
        d = np.array([np.cos(th), -np.sin(th)]); n = np.array([np.sin(th), np.cos(th)])
        b = np.array([g['x0'], g['z0']]); hw = g['width'] / 2
        return np.array([b - n * hw, b + n * hw, b + d * g['length'] + n * hw, b + d * g['length'] - n * hw])

    def draw_setup(self):
        g = self.g
        g['dip'] = self.sl['dip'].val; g['width'] = self.sl['width'].val / 1000.0
        g['length'] = self.sl['length'].val
        Tm, Tc, Th = self.current_temps()
        vmin, vmax = min(Tm, Tc, Th), max(Tm, Tc, Th)
        col = lambda T: self.cmap((T - vmin) / max(vmax - vmin, 1e-9) * 0.9)
        self.ax_setup.set_facecolor(col(Th))
        self.ch_patch.set_facecolor(col(Tc))
        self.dk_patch.set_facecolor(col(Tm))
        self.dk_patch.set_xy(self.dyke_polygon(g))
        self.base_pt.set_data([g['x0']], [g['z0']])
        self.setup_txt.set_text(f"base ({g['x0']:.1f}, {g['z0']:.1f}) km | angle {g['dip']:.0f} deg | "
                                f"L {g['length']:.1f} km | w {g['width'] * 1000:.0f} m")
        self.fig.canvas.draw_idle()

    def on_param(self, _):
        self.draw_setup()

    # ---------- mouse placement ----------
    def toolbar_idle(self):
        tb = getattr(self.fig.canvas, 'toolbar', None)
        return tb is None or getattr(tb, 'mode', '') == ''

    def set_slider_silently(self, key, val):
        s = self.sl[key]
        val = float(np.clip(val, s.valmin, s.valmax))
        s.eventson = False
        s.set_val(val)
        s.eventson = True

    def on_press(self, e):
        if e.inaxes is not self.ax_setup or e.button != 1 or not self.toolbar_idle():
            return
        self.dragging = True
        self.g['x0'] = float(np.clip(e.xdata, x_min, x_max))
        self.g['z0'] = float(np.clip(e.ydata, z_min, z_max))
        self.draw_setup()

    def on_motion(self, e):
        if not self.dragging or e.inaxes is not self.ax_setup:
            return
        dx, dz = e.xdata - self.g['x0'], e.ydata - self.g['z0']
        if np.hypot(dx, dz) < 0.3:
            return
        dip = np.degrees(np.arctan2(-dz, dx)) % 360.0     # full 0-360 deg direction
        self.set_slider_silently('dip', round(dip))
        self.set_slider_silently('length', round(np.hypot(dx, dz) * 2) / 2)
        self.draw_setup()

    def on_release(self, e):
        self.dragging = False

    # ---------- running ----------
    def progress(self, frac, t, dt):
        now = time.time()
        if now - getattr(self, '_last_draw', 0) < 1.0:      # full redraws are slow: throttle them
            return
        self._last_draw = now
        self.status.set_text(f'running...  {100 * frac:.0f}%   t = {fmt_time(t)}   dt = {dt:.3g} yr')
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def on_run(self, _):
        self.playing = False; self.btn_play.label.set_text('Play')
        self.ax_menu.set_visible(False)
        self.draw_setup()
        g = dict(self.g)
        Tm, Tc, Th = self.current_temps()
        t_end = self.sl['t_end'].val * 1e3
        kap = rock_types[self.rock] * 1e-6 * yr / 1e6          # km^2/yr
        self.status.set_text('running...')
        self.fig.canvas.draw(); self.fig.canvas.flush_events()
        res = run_simulation(g, Tm, Tc, Th, t_end, progress=self.progress, kappa=kap)
        self.res = res
        self.run_count += 1
        self.status.set_text(f"run {self.run_count} done ({self.rock}): {res['nsteps']} adaptive steps "
                             f"(dt {res['hist_dt'].min():.2g} -> {res['hist_dt'].max():.3g} yr), "
                             f"{res['nfact']} factorisations, grid {nx}x{nz}")

        # animation map
        self.mesh.set_clim(min(Tm, Tc, Th), max(Tm, Tc, Th))
        self.ch_out.set_visible(True)
        self.dk_out.set_xy(self.dyke_polygon(g))
        # profile transect across the dyke at mid-length
        th = np.deg2rad(g['dip'])
        d = np.array([np.cos(th), -np.sin(th)]); n = np.array([np.sin(th), np.cos(th)])
        mid = np.array([g['x0'], g['z0']]) + d * g['length'] / 2
        self.prof_u = np.linspace(-3, 3, 241)
        self.prof_pts = np.c_[mid[1] + n[1] * self.prof_u, mid[0] + n[0] * self.prof_u]   # (z, x)
        self.ax_prof.set_xlim(-3, 3)
        self.ax_prof.set_ylim(min(Tm, Tc, Th) - 30, max(Tm, Tc, Th) + 30)

        # history line
        for ln in self.hist_lines:
            ln.set_linewidth(1.2); ln.set_alpha(0.7)
        c = plt.cm.tab10((self.run_count - 1) % 10)
        label = (f"#{self.run_count}: {self.rock}, angle {g['dip']:.0f}, w {g['width'] * 1000:.0f} m, "
                 f"L {g['length']:.1f} km, Tm {Tm:.0f}, Tc {Tc:.0f}, Th {Th:.0f} -> {res['hist_c'][-1]:.0f}C")
        ln, = self.ax_hist.plot(res['hist_t'][1:], res['hist_c'][1:], color=c, lw=2.5, label=label)
        self.hist_lines.append(ln)
        self.ax_hist.legend(fontsize=7, loc='best')
        self.ax_hist.relim(); self.ax_hist.autoscale_view()
        self.hist_marker.set_visible(True)

        self.frame_slider.eventson = False
        self.frame_slider.set_val(0)
        self.frame_slider.eventson = True
        self.show_frame(0)

    def on_clear(self, _):
        for ln in self.hist_lines:
            ln.remove()
        self.hist_lines = []
        leg = self.ax_hist.get_legend()
        if leg:
            leg.remove()
        self.run_count = 0
        self.fig.canvas.draw_idle()

    # ---------- animation ----------
    def show_frame(self, i):
        if self.res is None:
            return
        r = self.res
        t = r['times'][i]
        Tf = r['frames'][i]
        self.mesh.set_array(Tf)
        self.map_title.set_text(f"t = {fmt_time(t)}   (frame {i}/{nframes - 1})")
        interp = RegularGridInterpolator((z, x), Tf, bounds_error=False, fill_value=None)
        self.prof_line.set_data(self.prof_u, interp(self.prof_pts))
        self.hist_marker.set_xdata([max(t, 1.0)])
        if len(self.hist_lines):
            tc = np.interp(max(t, 1e-9), r['hist_t'], r['hist_c'])
            self.hist_dot.set_data([max(t, 1.0)], [tc])
        self.frame_slider.valtext.set_text(fmt_time(t))
        self.fig.canvas.draw_idle()

    def on_frame(self, val):
        self.show_frame(int(val))

    def toggle_play(self, _):
        if self.res is None:
            return
        self.playing = not self.playing
        self.btn_play.label.set_text('Pause' if self.playing else 'Play')
        if self.playing and self.frame_slider.val >= nframes - 1:
            self.frame_slider.set_val(0)
        self.fig.canvas.draw_idle()

    def tick(self):
        if not self.playing:
            return
        cur = int(self.frame_slider.val)
        if cur >= nframes - 1:
            self.playing = False
            self.btn_play.label.set_text('Play')
            self.fig.canvas.draw_idle()
            return
        self.frame_slider.set_val(min(cur + play_step, nframes - 1))


# %%
if __name__ == '__main__':
    print(f'grid: {nx} x {nz} nodes, dx {np.diff(x).min():.3f}-{np.diff(x).max():.2f} km, '
          f'dz {np.diff(z).min():.3f}-{np.diff(z).max():.2f} km, kappa = {kappa:.3e} km^2/yr')
    app = DykeApp()
    plt.show()
