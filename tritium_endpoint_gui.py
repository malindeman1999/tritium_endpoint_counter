import math
import tkinter as tk
from tkinter import ttk

import numpy as np

try:
    import matplotlib

    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
except ImportError as exc:
    raise SystemExit(
        "This program requires matplotlib. Install it with: pip install matplotlib"
    ) from exc


class EndpointModel:
    def __init__(self, e0, emin, e1, n1, p, time_s, bin_width, grid_points):
        self.e0 = e0
        self.emin = emin
        self.e1 = e1
        self.n1 = n1
        self.p = p
        self.time_s = time_s
        self.bin_width = bin_width
        self.grid_points = grid_points

    @property
    def window_width(self):
        return self.e0 - self.emin

    @property
    def epivot(self):
        return self.e0 - self.e1

    def validate(self):
        if self.e0 <= self.emin:
            raise ValueError("E0 must be greater than Emin.")
        if self.e1 <= 0:
            raise ValueError("E1 must be positive.")
        if self.n1 <= 0:
            raise ValueError("n1 must be positive.")
        if self.p <= 1:
            raise ValueError("p must be greater than 1 for a window ending at E0.")
        if self.time_s <= 0:
            raise ValueError("Time must be positive.")
        if self.bin_width <= 0:
            raise ValueError("Bin width must be positive.")
        if self.grid_points < 20:
            raise ValueError("Plot points must be at least 20.")

    def density(self, energies):
        eps = np.maximum(self.e0 - energies, 0.0)
        return self.n1 * (eps / self.e1) ** self.p

    def total_counts_integral(self):
        width = self.window_width
        return self.n1 * self.time_s * width ** (self.p + 1) / (
            (self.p + 1) * self.e1**self.p
        )

    def gaussian_error_integral(self):
        return self._gaussian_error_integral("moving")

    def gaussian_error_integral_fixed_pivot(self):
        return self._gaussian_error_integral("fixed_pivot")

    def _gaussian_error_integral(self, normalization):
        width = self.window_width
        if abs(self.p - 1.0) < 1e-12:
            raise ValueError(
                "The Gaussian inverse-variance integral diverges at the endpoint for p=1."
            )
        if normalization == "moving":
            information = (
                self.p**2
                * self.n1
                * self.time_s
                * width ** (self.p - 1)
                / ((self.p - 1) * self.e1**self.p)
            )
        elif normalization == "fixed_pivot":
            shape_information = (
                width ** (self.p - 1) / (self.p - 1)
                - 2.0 * width**self.p / (self.p * self.e1)
                + width ** (self.p + 1) / ((self.p + 1) * self.e1**2)
            )
            information = self.p**2 * self.n1 * self.time_s * shape_information / self.e1**self.p
        else:
            raise ValueError(f"Unknown normalization mode: {normalization}")
        return 1.0 / math.sqrt(information)

    def gaussian_error_integral_free_scale(self):
        return self.gaussian_errors_integral_free_scale()[0]

    def gaussian_errors_integral_free_scale(self):
        return self._gaussian_errors_integral_free_scale("moving")

    def gaussian_errors_integral_free_scale_fixed_pivot(self):
        return self._gaussian_errors_integral_free_scale("fixed_pivot")

    def _gaussian_errors_integral_free_scale(self, normalization):
        width = self.window_width
        if normalization == "moving":
            i_e0e0 = (
                self.p**2
                * self.n1
                * self.time_s
                * width ** (self.p - 1)
                / ((self.p - 1) * self.e1**self.p)
            )
            i_e0scale = self.n1 * self.time_s * width**self.p / self.e1**self.p
        elif normalization == "fixed_pivot":
            shape_information = (
                width ** (self.p - 1) / (self.p - 1)
                - 2.0 * width**self.p / (self.p * self.e1)
                + width ** (self.p + 1) / ((self.p + 1) * self.e1**2)
            )
            i_e0e0 = self.p**2 * self.n1 * self.time_s * shape_information / self.e1**self.p
            i_e0scale = (
                self.n1
                * self.time_s
                / self.e1**self.p
                * (width**self.p - self.p * width ** (self.p + 1) / ((self.p + 1) * self.e1))
            )
        else:
            raise ValueError(f"Unknown normalization mode: {normalization}")
        i_scalescale = self.total_counts_integral()
        return self._two_parameter_sigmas(i_e0e0, i_e0scale, i_scalescale)

    def fisher_error_integral(self):
        # For the Poisson model, Fisher information is the same expression
        # as the expected inverse-variance sum in the small-bin limit.
        return self.gaussian_error_integral()

    def fisher_error_integral_fixed_pivot(self):
        return self.gaussian_error_integral_fixed_pivot()

    def fisher_error_integral_free_scale(self):
        # The same equivalence holds after marginalizing over a multiplicative scale.
        return self.gaussian_error_integral_free_scale()

    def fisher_errors_integral_free_scale(self):
        # The same equivalence holds after marginalizing over a multiplicative scale.
        return self.gaussian_errors_integral_free_scale()

    def fisher_errors_integral_free_scale_fixed_pivot(self):
        return self.gaussian_errors_integral_free_scale_fixed_pivot()

    def binned_estimates(self, normalization="moving"):
        edges = np.arange(self.emin, self.e0, self.bin_width)
        if edges.size == 0 or edges[-1] < self.e0:
            edges = np.append(edges, self.e0)

        left = edges[:-1]
        right = edges[1:]
        centers = 0.5 * (left + right)
        widths = right - left
        eps_centers = self.e0 - centers
        densities = self.density(centers)
        counts = densities * widths * self.time_s

        valid = (counts > 0) & (eps_centers > 0)
        if not np.any(valid):
            return (
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                0.0,
                centers,
                counts,
            )

        weights_gauss = np.zeros_like(counts)
        dlogn_de0 = np.zeros_like(counts)
        dlogn_de0[valid] = self.p / eps_centers[valid]
        if normalization == "fixed_pivot":
            dlogn_de0[valid] -= self.p / self.e1
        elif normalization != "moving":
            raise ValueError(f"Unknown normalization mode: {normalization}")

        weights_gauss[valid] = counts[valid] * dlogn_de0[valid] ** 2
        gaussian_information = float(np.sum(weights_gauss))
        gaussian_sigma = 1.0 / math.sqrt(gaussian_information)

        dcounts_de0 = np.zeros_like(counts)
        dcounts_de0[valid] = counts[valid] * dlogn_de0[valid]
        gaussian_e0_free_sigma, gaussian_scale_sigma = self._two_parameter_sigmas(
            gaussian_information,
            float(np.sum(dcounts_de0[valid])),
            float(np.sum(counts[valid])),
        )

        fisher_information = 0.0
        fisher_cross_information = 0.0
        fisher_scale_information = 0.0
        for lo, hi in zip(left, right):
            mu = self._bin_mean(lo, hi)
            derivative = self._bin_dmu_de0(lo, hi, normalization)
            fisher_information += self._bin_fisher_information_from_mu(mu, derivative)
            fisher_cross_information += derivative
            fisher_scale_information += mu
        fisher_sigma = 1.0 / math.sqrt(fisher_information)
        fisher_e0_free_sigma, fisher_scale_sigma = self._two_parameter_sigmas(
            fisher_information, fisher_cross_information, fisher_scale_information
        )
        return (
            gaussian_sigma,
            fisher_sigma,
            gaussian_e0_free_sigma,
            fisher_e0_free_sigma,
            gaussian_scale_sigma,
            fisher_scale_sigma,
            float(np.sum(counts)),
            centers,
            counts,
        )

    def _marginalized_e0_sigma(self, i_e0e0, i_e0scale, i_scalescale):
        return self._two_parameter_sigmas(i_e0e0, i_e0scale, i_scalescale)[0]

    def _two_parameter_sigmas(self, i_e0e0, i_e0scale, i_scalescale):
        if i_e0e0 <= 0 or i_scalescale <= 0:
            return float("nan"), float("nan")
        determinant = i_e0e0 * i_scalescale - i_e0scale * i_e0scale
        if determinant <= 0:
            return float("inf"), float("inf")
        e0_sigma = math.sqrt(i_scalescale / determinant)
        scale_sigma = math.sqrt(i_e0e0 / determinant)
        return e0_sigma, scale_sigma

    def _bin_mean(self, lo, hi):
        eps_hi = self.e0 - lo
        eps_lo = self.e0 - hi
        return (
            self.n1
            * self.time_s
            / self.e1**self.p
            * (eps_hi ** (self.p + 1) - eps_lo ** (self.p + 1))
            / (self.p + 1)
        )

    def _bin_dmu_de0(self, lo, hi, normalization="moving"):
        eps_hi = self.e0 - lo
        eps_lo = self.e0 - hi
        moving_derivative = (
            self.n1 * self.time_s * (eps_hi**self.p - eps_lo**self.p) / self.e1**self.p
        )
        if normalization == "moving":
            return moving_derivative
        if normalization == "fixed_pivot":
            return moving_derivative - self.p * self._bin_mean(lo, hi) / self.e1
        raise ValueError(f"Unknown normalization mode: {normalization}")

    def _bin_fisher_information(self, lo, hi):
        mu = self._bin_mean(lo, hi)
        derivative = self._bin_dmu_de0(lo, hi)
        return self._bin_fisher_information_from_mu(mu, derivative)

    def _bin_fisher_information_from_mu(self, mu, derivative):
        if mu <= 0:
            return 0.0
        return derivative * derivative / mu


class EndpointApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Tritium Endpoint Counting")
        self.geometry("1120x720")

        self.vars = {
            "E0": tk.StringVar(value="18575.0"),
            "E0_offset": tk.StringVar(value="900.0"),
            "E1": tk.StringVar(value="900.0"),
            "n1": tk.StringVar(value="2.0"),
            "p": tk.StringVar(value="2.0"),
            "time_s": tk.StringVar(value="10000.0"),
            "bin_width": tk.StringVar(value="0.5"),
            "grid_points": tk.StringVar(value="500"),
        }

        self._build_layout()
        self.compute()

    def _build_layout(self):
        root = ttk.Frame(self, padding=10)
        root.pack(fill=tk.BOTH, expand=True)

        controls = ttk.Frame(root)
        controls.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

        fields = [
            ("Endpoint E0", "E0", "eV"),
            ("Left edge offset from E0", "E0_offset", "eV"),
            ("Reference deficit E1", "E1", "eV"),
            ("Density at E0 - E1, n1", "n1", "counts / eV / s"),
            ("Power p", "p", ""),
            ("Counting time", "time_s", "s"),
            ("Bin width", "bin_width", "eV"),
            ("Plot points", "grid_points", ""),
        ]

        for row, (label, key, unit) in enumerate(fields):
            ttk.Label(controls, text=label).grid(row=row, column=0, sticky="w", pady=4)
            entry = ttk.Entry(controls, textvariable=self.vars[key], width=14)
            entry.grid(row=row, column=1, sticky="ew", pady=4, padx=(8, 4))
            ttk.Label(controls, text=unit).grid(row=row, column=2, sticky="w", pady=4)
            entry.bind("<Return>", lambda _event: self.compute())

        ttk.Button(controls, text="Compute", command=self.compute).grid(
            row=len(fields), column=0, columnspan=3, sticky="ew", pady=(12, 8)
        )

        self.result_text = tk.Text(controls, height=24, width=46, wrap=tk.WORD)
        self.result_text.grid(
            row=len(fields) + 1, column=0, columnspan=3, sticky="nsew", pady=(8, 0)
        )
        controls.columnconfigure(1, weight=1)

        plot_frame = ttk.Frame(root)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.figure = Figure(figsize=(7.6, 5.2), dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def read_model(self):
        e0 = float(self.vars["E0"].get())
        left_edge_offset = float(self.vars["E0_offset"].get())
        if left_edge_offset <= 0:
            raise ValueError("Left edge offset from E0 must be positive.")
        values = {
            "e0": e0,
            "emin": e0 - left_edge_offset,
            "e1": float(self.vars["E1"].get()),
            "n1": float(self.vars["n1"].get()),
            "p": float(self.vars["p"].get()),
            "time_s": float(self.vars["time_s"].get()),
            "bin_width": float(self.vars["bin_width"].get()),
        }
        values["grid_points"] = int(float(self.vars["grid_points"].get()))
        model = EndpointModel(**values)
        model.validate()
        return model

    def compute(self):
        try:
            model = self.read_model()
            self._update_results(model)
            self._update_plot(model)
        except Exception as exc:
            self._show_error(exc)

    def _update_results(self, model):
        total_counts = model.total_counts_integral()
        binned_counts = None

        lines = [
            "Model",
            f"n(E) = n1 * ((E0 - E) / E1)^p",
            f"fixed pivot energy = E0 - E1 = {model.epivot:g} eV",
            "",
            "Window",
            f"Emin to E0 = {model.emin:g} to {model.e0:g} eV",
            f"left edge offset from E0 = {model.window_width:g} eV",
            "",
            "Counts",
            f"integral count = {total_counts:.6g}",
        ]

        case_configs = [
            (
                "Case 1: moving n1 anchor",
                "n1 is defined at fitted E0 - E1",
                "moving",
                model.gaussian_error_integral,
                model.fisher_error_integral,
                model.gaussian_errors_integral_free_scale,
                model.fisher_errors_integral_free_scale,
            ),
            (
                "Case 2: fixed pivot anchor",
                "n1 is defined at fixed Epivot",
                "fixed_pivot",
                model.gaussian_error_integral_fixed_pivot,
                model.fisher_error_integral_fixed_pivot,
                model.gaussian_errors_integral_free_scale_fixed_pivot,
                model.fisher_errors_integral_free_scale_fixed_pivot,
            ),
        ]

        for (
            title,
            description,
            normalization,
            gaussian_integral_fn,
            fisher_integral_fn,
            gaussian_free_scale_fn,
            fisher_free_scale_fn,
        ) in case_configs:
            gaussian_integral = gaussian_integral_fn()
            fisher_integral = fisher_integral_fn()
            gaussian_integral_free_scale, gaussian_integral_scale_sigma = gaussian_free_scale_fn()
            fisher_integral_free_scale, fisher_integral_scale_sigma = fisher_free_scale_fn()
            (
                gaussian_binned,
                fisher_binned,
                gaussian_binned_free_scale,
                fisher_binned_free_scale,
                gaussian_binned_scale_sigma,
                fisher_binned_scale_sigma,
                binned_counts,
                _,
                _,
            ) = model.binned_estimates(normalization)

            lines.extend(
                [
                    "",
                    title,
                    description,
                    f"binned midpoint count = {binned_counts:.6g}",
                    "",
                    "Endpoint error, small-bin integral, fixed scale",
                    f"Gaussian propagation = {gaussian_integral:.6g} eV",
                    f"Poisson Fisher = {fisher_integral:.6g} eV",
                    "",
                    "Endpoint error, small-bin integral, free scale",
                    f"Gaussian propagation = {gaussian_integral_free_scale:.6g} eV",
                    f"Poisson Fisher = {fisher_integral_free_scale:.6g} eV",
                    f"scale, Gaussian = 1 +/- {gaussian_integral_scale_sigma:.6g}",
                    f"scale, Poisson Fisher = 1 +/- {fisher_integral_scale_sigma:.6g}",
                    f"n1, Gaussian = {model.n1:.6g} +/- {model.n1 * gaussian_integral_scale_sigma:.6g}",
                    f"n1, Poisson Fisher = {model.n1:.6g} +/- {model.n1 * fisher_integral_scale_sigma:.6g}",
                    "",
                    "Endpoint error, finite bins, fixed scale",
                    f"Gaussian midpoint bins = {gaussian_binned:.6g} eV",
                    f"Poisson Fisher bins = {fisher_binned:.6g} eV",
                    "",
                    "Endpoint error, finite bins, free scale",
                    f"Gaussian midpoint bins = {gaussian_binned_free_scale:.6g} eV",
                    f"Poisson Fisher bins = {fisher_binned_free_scale:.6g} eV",
                    f"scale, Gaussian = 1 +/- {gaussian_binned_scale_sigma:.6g}",
                    f"scale, Poisson Fisher = 1 +/- {fisher_binned_scale_sigma:.6g}",
                    f"n1, Gaussian = {model.n1:.6g} +/- {model.n1 * gaussian_binned_scale_sigma:.6g}",
                    f"n1, Poisson Fisher = {model.n1:.6g} +/- {model.n1 * fisher_binned_scale_sigma:.6g}",
                ]
            )

        self.result_text.configure(state=tk.NORMAL)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, "\n".join(lines))
        self.result_text.configure(state=tk.DISABLED)

    def _update_plot(self, model):
        energies = np.linspace(model.emin, model.e0, model.grid_points)
        densities = model.density(energies)
        density_sigma = np.sqrt(np.maximum(densities / (model.time_s * model.bin_width), 0.0))
        e1_energy = model.e0 - model.e1
        e1_density = model.density(np.array([e1_energy]))[0]

        lower = np.maximum(densities - density_sigma, 0.0)
        upper = densities + density_sigma

        self.ax.clear()
        self.ax.plot(energies, densities, color="#1f77b4", label="count density n(E)")
        self.ax.fill_between(
            energies,
            lower,
            upper,
            color="#1f77b4",
            alpha=0.22,
            label="1 sigma density band",
        )
        self.ax.axvline(model.e0, color="#333333", linestyle="--", linewidth=1.0, label="E0")
        if model.emin <= e1_energy <= model.e0:
            self.ax.scatter(
                [e1_energy],
                [e1_density],
                color="#d62728",
                s=42,
                zorder=4,
                label="E0 - E1",
            )
        self.ax.set_xlabel("electron energy E (eV)")
        self.ax.set_ylabel("count density n(E) (counts / eV / s)")
        self.ax.set_title("Endpoint count density")
        self.ax.grid(True, alpha=0.28)
        self.ax.legend(loc="best")
        self.figure.tight_layout()
        self.canvas.draw()

    def _show_error(self, exc):
        self.result_text.configure(state=tk.NORMAL)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, f"Error:\n{exc}")
        self.result_text.configure(state=tk.DISABLED)


if __name__ == "__main__":
    app = EndpointApp()
    app.mainloop()
