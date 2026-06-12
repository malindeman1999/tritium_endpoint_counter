# Tritium Endpoint Counter

Tkinter GUI for the endpoint counting model:

```text
n(E) = n1 * ((E0 - E) / E1)^p
```

The energy window is specified by `E0` and a positive left-edge offset below
`E0`.

The app computes:

- total expected counts in the window
- endpoint error from Gaussian inverse-variance propagation
- endpoint error from Poisson Fisher information
- finite-bin versions of both estimates
- Monte Carlo binned endpoint estimates with configurable run count
- optional realized-electron Monte Carlo run with progress and cancel controls
- fixed-scale and free-scale endpoint errors
- detector single-count energy-resolution contribution
- moving `n1` anchor at the fitted `E0 - E1`
- count-density plot with a one-sigma counting band and an `E0 - E1` marker

Calculation notes with MathJax are in
[`endpoint_calculation_wiki.html`](endpoint_calculation_wiki.html).

Run:

```powershell
python .\tritium_endpoint_gui.py
```

If matplotlib is missing:

```powershell
pip install matplotlib
```
