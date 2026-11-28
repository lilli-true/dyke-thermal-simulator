# Dyke thermal laboratory
[Run the browser application](https://lilli-true.github.io/dyke-thermal-simulator/)

Investigate how dyke geometry and temperature influence conductive heat exchange with an existing magma chamber. Click the map to set the dyke center, adjust six sliders, run, then play or scrub through 3,000 years. Compare chamber mean temperatures between runs and select gradient magnitude (°C/km).

## Model
The homogeneous 2-D heat equation is T_t = k(T_xx + T_zz), with k = 10^-6 m²/s = 0.0000315576 km²/year. The 12 × 9 km domain has 96 × 72 cell centers, 125 m spacing, insulated outer faces, an elliptical chamber and rectangular dyke. Dyke temperature overrides chamber temperature at overlapping cells at emplacement. Backward Euler solves the centered finite-difference Laplacian using its discrete cosine eigenbasis (SciPy FFT); step doubling controls local maximum temperature error to 0.35 °C. Two half steps are accepted. The gradient is computed by finite differences. Constant diffusivity, no advection, latent heat, or ongoing recharge; boundaries are artificial and narrow dykes are grid limited. The chamber mean uses the original fixed chamber footprint, including overlapping dyke cells.

## Reproduce
Browser: Pyodide 0.27.7, its bundled NumPy and SciPy packages (versions resolved by that release); no backend. Internet required to load runtime from jsDelivr. Local: Python 3.11+; `pip install -r requirements.txt`, `python solver.py`, and `jupyter notebook verification.ipynb`. No external data required. Default example: dip 75°, width 0.5 km, length 4 km, center (6, 4.8) km, dyke/chamber/host 1200/900/300 °C. Expected chamber mean approximately 933.58 °C initially and 787.05 °C at 3000 years (141 accepted adaptive steps, zero rejected in local test). Initial mean exceeds 900 because of overlapping dyke cells. Cooling does not rule out localized heating.

## Deployment
Settings → Pages → Source: GitHub Actions. The workflow `.github/workflows/pages.yml` publishes the four application files on pushes to main. The verification notebook imports solver.py, the same module loaded by the Web Worker.

## AI and references
OpenAI ChatGPT assisted in drafting the Python solver, browser UI, worker, deployment and verification notebook. The student must review and understand the implementation and independently interpret the results. Course reference: [Parabolic PDEs notebook](https://github.com/jinwar/GeophysicsComputing_GPGN436536/blob/main/05_Parabolic_PDEs.ipynb) (not directly copied or verified against its coding style). [SciPy DCT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.dctn.html); [Pyodide](https://pyodide.org/en/stable/); [GitHub Pages](https://docs.github.com/en/pages).
