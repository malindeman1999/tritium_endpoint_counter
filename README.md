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
- fixed-scale and free-scale endpoint errors
- nuisance scale uncertainty and equivalent `n1` uncertainty
- two normalization conventions:
  - moving `n1` anchor at the fitted `E0 - E1`
  - fixed pivot anchor at the nominal `E0 - E1`
- count-density plot with a one-sigma counting band and an `E0 - E1` marker

Run:

```powershell
python .\tritium_endpoint_gui.py
```

If matplotlib is missing:

```powershell
pip install matplotlib
```
