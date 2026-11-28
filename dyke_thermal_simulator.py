"""Interactive 2-D dyke intrusion thermal diffusion model.

Run: pip install numpy scipy matplotlib
     python dyke_thermal_simulator.py

Mouse: click in the RIGHT map to position the dyke center.
The chamber is the outlined ellipse. Click Run to solve and archive a run.

PDE: dT/dt = k*(d2T/dx2 + d2T/dz2), with insulating boundaries.
Implicit backward Euler + step-doubling local error control.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.patches import Ellipse
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import splu

# Geometry and units: kilometers, years, degrees Celsius.
NX, NZ = 75, 60
LX, LZ = 12.0, 9.0
X = np.linspace(0, LX, NX)
Z = np.linspace(0, LZ, NZ)
XX, ZZ = np.meshgrid(X, Z)
DX, DZ = X[1] - X[0], Z[1] - Z[0]
KAPPA = 1.0e-6 * (365.25 * 24 * 3600) / 1.0e6  # m^2/s -> km^2/year
CHAMBER = ((XX - 6.0) / 1.9)**2 + ((ZZ - 6.4) / 1.05)**2 <= 1


def laplacian_1d(n, spacing):
    """Centered differences with zero-flux (Neumann) boundaries."""
    main = -2.0 * np.ones(n)
    off = np.ones(n - 1)
    mat = diags([off, main, off], [-1, 0, 1], format='lil')
    mat[0, 1] = 2.0
    mat[-1, -2] = 2.0
    return mat.tocsc() / spacing**2


L = kron(eye(NZ, format='csc'), laplacian_1d(NX, DX)) + kron(
    laplacian_1d(NZ, DZ), eye(NX, format='csc'))
IDENTITY = eye(NX * NZ, format='csc')
FACTORS = {}


def implicit_step(temperature, dt):
    """(I - dt*k*L) T_new = T_old."""
    key = round(float(dt), 9)
    if key not in FACTORS:
        FACTORS[key] = splu(IDENTITY - dt * KAPPA * L)
        if len(FACTORS) > 120:
            FACTORS.clear()
            FACTORS[key] = splu(IDENTITY - dt * KAPPA * L)
    return FACTORS[key].solve(temperature)


def dyke_mask(cx, cz, dip_deg, width, length):
    """Dip is measured down from horizontal; positive dips toward +x."""
    angle = np.deg2rad(dip_deg)
    along = (XX - cx) * np.cos(angle) + (ZZ - cz) * np.sin(angle)
    across = -(XX - cx) * np.sin(angle) + (ZZ - cz) * np.cos(angle)
    return (np.abs(along) <= length / 2) & (np.abs(across) <= width / 2)


def initial_temperature(values, center):
    dip, width, length, magma, chamber, host = values
    t = np.full((NZ, NX), host, dtype=float)
    t[CHAMBER] = chamber
    dyke = dyke_mask(*center, dip, width, length)
    t[dyke] = magma  # dyke emplacement overrides the pre-existing chamber temperature
    return t, dyke


def integrate(initial, end_years=3000, n_frames=91, tolerance=0.35):
    """Adaptive backward Euler using step-doubling error estimation.

    A full step and two half-steps estimate the local truncation error.
    Accepted solution uses the more accurate two-half-step result.
    Frames are saved at exact target years for scrubbing and comparisons.
    """
    targets = np.linspace(0, end_years, n_frames)
    snapshots = [initial.copy()]
    state = initial.ravel().copy()
    time = 0.0
    dt = 1.0
    accepted = rejected = 0
    for target in targets[1:]:
        while time < target - 1e-9:
            h = min(dt, target - time)
            full = implicit_step(state, h)
            half = implicit_step(state, h / 2)
            fine = implicit_step(half, h / 2)
            error = np.max(np.abs(fine - full))
            if error <= tolerance or h < 1e-5:
                state = fine
                time += h
                accepted += 1
                scale = 2.0 if error < 1e-12 else np.clip(0.9 * (tolerance / error)**0.5, 0.5, 2.0)
                dt = min(250.0, max(0.001, h * scale))
            else:
                rejected += 1
                dt = max(0.001, h * max(0.2, 0.8 * (tolerance / error)**0.5))
        snapshots.append(state.reshape(NZ, NX).copy())
    return targets, np.stack(snapshots), accepted, rejected


class DykeApp:
    def __init__(self):
        self.fig = plt.figure(figsize=(15.5, 9.2))
        self.fig.patch.set_facecolor('#f6f7fa')
        self.ax_history = self.fig.add_axes([0.055, 0.34, 0.37, 0.48])
        self.ax_map = self.fig.add_axes([0.49, 0.34, 0.46, 0.48])
        self.fig.text(0.055, 0.94, 'DYKE INTRUSION | 2-D THERMAL DIFFUSION', fontsize=17, weight='bold')
        self.fig.text(0.055, 0.90, 'LEFT: chamber temperature across runs    |    RIGHT: thermal evolution and dyke placement', fontsize=10)
        self.center = [6.0, 3.7]
        self.runs = []
        self.current = None
        self.frame = 0
        self.playing = False
        self.updating_time = False
        self.sliders = []
        labels = ['Dip (degrees)', 'Dyke width (km)', 'Dyke length (km)',
                  'Dyke magma (°C)', 'Chamber (°C)', 'Host rock (°C)']
        bounds = [(0, 180, 65), (0.1, 2.0, 0.55), (0.5, 9.0, 5.0),
                  (500, 1450, 1150), (400, 1250, 900), (0, 500, 200)]
        for i, (label, (lo, hi, val)) in enumerate(zip(labels, bounds)):
            ax = self.fig.add_axes([0.19 + (i // 3) * 0.49, 0.245 - (i % 3) * 0.045, 0.20, 0.022])
            slider = Slider(ax, label, lo, hi, valinit=val, valfmt='%.1f')
            slider.on_changed(self.preview)
            self.sliders.append(slider)
        ax_run = self.fig.add_axes([0.055, 0.085, 0.12, 0.045])
        ax_play = self.fig.add_axes([0.19, 0.085, 0.11, 0.045])
        ax_clear = self.fig.add_axes([0.315, 0.085, 0.11, 0.045])
        self.run_button = Button(ax_run, 'Run / Save', color='#d8e8ff')
        self.play_button = Button(ax_play, 'Play', color='#d8f3dc')
        self.clear_button = Button(ax_clear, 'Clear runs', color='#f6dedb')
        self.run_button.on_clicked(self.run)
        self.play_button.on_clicked(self.toggle_play)
        self.clear_button.on_clicked(self.clear)
        ax_time = self.fig.add_axes([0.57, 0.085, 0.36, 0.035])
        self.time_slider = Slider(ax_time, 'Year', 0, 3000, valinit=0, valstep=3000 / 90, valfmt='%.0f')
        self.time_slider.on_changed(self.scrub)
        self.fig.text(0.49, 0.145, 'Click thermal map to move dyke. Run to recompute. Drag Year slider to scrub.', fontsize=9)
        self.fig.canvas.mpl_connect('button_press_event', self.place)
        self.timer = self.fig.canvas.new_timer(interval=100)
        self.timer.add_callback(self.advance)
        self.preview()

    def values(self):
        return [s.val for s in self.sliders]

    def draw_map(self, temperature, dyke=None, year=0, label='Initial geometry preview'):
        self.ax_map.clear()
        im = self.ax_map.imshow(temperature, extent=(0, LX, LZ, 0), cmap='inferno',
                                vmin=0, vmax=1450, interpolation='nearest', aspect='auto')
        self.ax_map.contour(XX, ZZ, CHAMBER.astype(float), levels=[0.5], colors=['cyan'], linewidths=1.7)
        if dyke is not None and self.current is None:
            self.ax_map.contour(XX, ZZ, dyke.astype(float), levels=[0.5], colors=['white'], linewidths=1.3)
        self.ax_map.set_title(f'{label}  |  {year:,.0f} years')
        self.ax_map.set_xlabel('Horizontal distance (km)')
        self.ax_map.set_ylabel('Depth (km)')
        self.ax_map.set_xlim(0, LX)
        self.ax_map.set_ylim(LZ, 0)
        self.ax_map.text(0.03, 0.95, f'Chamber mean: {temperature[CHAMBER].mean():.1f} °C',
                         transform=self.ax_map.transAxes, va='top', color='white', fontsize=10,
                         bbox=dict(facecolor='black', alpha=0.5, edgecolor='none'))
        # Display spatial gradient magnitude in the lower-right corner.
        grad_z, grad_x = np.gradient(temperature, DZ, DX)
        gradient = np.hypot(grad_x, grad_z)
        self.ax_map.text(0.97, 0.04, f'Max |∇T|: {gradient.max():.0f} °C/km',
                         transform=self.ax_map.transAxes, ha='right', color='white', fontsize=9,
                         bbox=dict(facecolor='black', alpha=0.5, edgecolor='none'))
        if not hasattr(self, 'colorbar'):
            self.colorbar = self.fig.colorbar(im, ax=self.ax_map, fraction=0.036, pad=0.02)
            self.colorbar.set_label('Temperature (°C)')

    def draw_history(self):
        self.ax_history.clear()
        for i, run in enumerate(self.runs):
            means = run['frames'][:, CHAMBER].mean(axis=1)
            self.ax_history.plot(run['years'], means, label=f'Run {i + 1}', lw=2)
        if self.current is not None:
            self.ax_history.axvline(self.current['years'][self.frame], ls='--', color='gray', alpha=0.7)
        self.ax_history.set_title('Magma chamber: mean temperature by run')
        self.ax_history.set_xlabel('Elapsed time (years)')
        self.ax_history.set_ylabel('Mean chamber temperature (°C)')
        self.ax_history.grid(alpha=0.25)
        if self.runs:
            self.ax_history.legend(fontsize=9, loc='best')
        else:
            self.ax_history.text(0.5, 0.5, 'Run a simulation to compare chamber histories',
                                 transform=self.ax_history.transAxes, ha='center', va='center')

    def preview(self, _=None):
        self.playing = False
        if hasattr(self, 'play_button'):
            self.play_button.label.set_text('Play')
        self.current = None
        temp, mask = initial_temperature(self.values(), self.center)
        self.draw_map(temp, mask)
        self.draw_history()
        self.fig.canvas.draw_idle()

    def place(self, event):
        if event.inaxes is self.ax_map and event.xdata is not None and event.ydata is not None:
            self.center = [float(np.clip(event.xdata, 0, LX)), float(np.clip(event.ydata, 0, LZ))]
            self.preview()

    def run(self, _):
        self.playing = False
        self.play_button.label.set_text('Play')
        initial, mask = initial_temperature(self.values(), self.center)
        print('Solving implicit diffusion with adaptive time steps...')
        years, frames, accepted, rejected = integrate(initial)
        self.current = dict(years=years, frames=frames, values=self.values(), center=self.center.copy())
        self.runs.append(self.current)
        self.frame = 0
        self.time_slider.set_val(0)
        self.draw_map(frames[0], year=0, label=f'Run {len(self.runs)}')
        self.draw_history()
        self.fig.canvas.draw_idle()
        print(f'Run {len(self.runs)} complete: {accepted} accepted steps, {rejected} rejected steps.')

    def scrub(self, value):
        if self.current is None:
            return
        self.frame = int(np.argmin(np.abs(self.current['years'] - value)))
        self.show_frame()

    def show_frame(self):
        if self.current is None:
            return
        self.draw_map(self.current['frames'][self.frame], year=self.current['years'][self.frame],
                      label=f'Run {len(self.runs)}')
        self.draw_history()
        self.fig.canvas.draw_idle()

    def toggle_play(self, _):
        if self.current is None:
            return
        self.playing = not self.playing
        self.play_button.label.set_text('Pause' if self.playing else 'Play')
        if self.playing:
            if self.frame >= len(self.current['years']) - 1:
                self.frame = 0
            self.timer.start()
        else:
            self.timer.stop()
        self.fig.canvas.draw_idle()

    def advance(self):
        if not self.playing or self.current is None:
            return
        self.frame += 1
        if self.frame >= len(self.current['years']):
            self.frame = len(self.current['years']) - 1
            self.playing = False
            self.play_button.label.set_text('Play')
            self.timer.stop()
        self.time_slider.set_val(float(self.current['years'][self.frame]))

    def clear(self, _):
        self.runs.clear()
        self.preview()


if __name__ == '__main__':
    app = DykeApp()
    plt.show()
