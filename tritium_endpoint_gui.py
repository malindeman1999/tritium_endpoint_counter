import math
import queue
import threading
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
    def __init__(
        self, e0, emin, e1, n1, p, time_s, bin_width, sigma_e, mc_runs, grid_points
    ):
        self.e0 = e0
        self.emin = emin
        self.e1 = e1
        self.n1 = n1
        self.p = p
        self.time_s = time_s
        self.bin_width = bin_width
        self.sigma_e = sigma_e
        self.mc_runs = mc_runs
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
        if self.sigma_e < 0:
            raise ValueError("Detector energy resolution sigma_E must be non-negative.")
        if self.mc_runs < 2:
            raise ValueError("Number of MC runs must be at least 2.")
        if self.grid_points < 20:
            raise ValueError("Plot points must be at least 20.")

    def density(self, energies):
        eps = np.maximum(self.e0 - energies, 0.0)
        return self.n1 * (eps / self.e1) ** self.p

    def density_energy_resolution_sigma(self, energies):
        eps = np.maximum(self.e0 - energies, 0.0)
        density_slope = (
            self.p
            * self.n1
            * eps ** (self.p - 1)
            / self.e1**self.p
        )
        counts = self.density(energies) * self.time_s * self.bin_width
        sigma_e_bin = np.zeros_like(counts)
        valid = counts > 0
        sigma_e_bin[valid] = self.sigma_e / np.sqrt(counts[valid])
        return np.abs(density_slope) * sigma_e_bin

    def total_counts_integral(self):
        width = self.window_width
        return self.n1 * self.time_s * width ** (self.p + 1) / (
            (self.p + 1) * self.e1**self.p
        )

    def gaussian_error_integral(self):
        width = self.window_width
        if abs(self.p - 1.0) < 1e-12:
            raise ValueError(
                "The Gaussian inverse-variance integral diverges at the endpoint for p=1."
            )
        information = (
            self.p**2
            * self.n1
            * self.time_s
            * width ** (self.p - 1)
            / ((self.p - 1) * self.e1**self.p)
        )
        return 1.0 / math.sqrt(information)

    def gaussian_error_integral_free_scale(self):
        return self.gaussian_errors_integral_free_scale()[0]

    def gaussian_errors_integral_free_scale(self):
        width = self.window_width
        i_e0e0 = (
            self.p**2
            * self.n1
            * self.time_s
            * width ** (self.p - 1)
            / ((self.p - 1) * self.e1**self.p)
        )
        i_e0scale = self.n1 * self.time_s * width**self.p / self.e1**self.p
        i_scalescale = self.total_counts_integral()
        return self._two_parameter_sigmas(i_e0e0, i_e0scale, i_scalescale)

    def fisher_error_integral(self):
        # For the Poisson model, Fisher information is the same expression
        # as the expected inverse-variance sum in the small-bin limit.
        return self.gaussian_error_integral()

    def fisher_error_integral_free_scale(self):
        # The same equivalence holds after marginalizing over a multiplicative scale.
        return self.gaussian_error_integral_free_scale()

    def fisher_errors_integral_free_scale(self):
        # The same equivalence holds after marginalizing over a multiplicative scale.
        return self.gaussian_errors_integral_free_scale()

    def energy_resolution_error_integral(self):
        return self.energy_resolution_errors_integral_free_scale()[0]

    def energy_resolution_errors_integral_free_scale(self):
        i_e0e0, i_e0scale, i_scalescale = self._energy_resolution_information_integral()
        fixed_scale_sigma = 1.0 / math.sqrt(i_e0e0)
        free_scale_sigma, scale_sigma = self._two_parameter_sigmas(
            i_e0e0, i_e0scale, i_scalescale
        )
        return fixed_scale_sigma, free_scale_sigma, scale_sigma

    def _energy_resolution_information_integral(self):
        if self.sigma_e == 0:
            i_e0e0 = 1.0 / self.gaussian_error_integral() ** 2
            i_e0scale = self.n1 * self.time_s * self.window_width**self.p / self.e1**self.p
            i_scalescale = self.total_counts_integral()
            return i_e0e0, i_e0scale, i_scalescale

        width = self.window_width
        eps = np.linspace(0.0, width, max(10000, self.grid_points * 20))
        denominator = eps * eps + (self.p * self.sigma_e) ** 2
        coefficient = self.n1 * self.time_s / self.e1**self.p
        i_e0e0 = coefficient * self.p**2 * np.trapz(eps**self.p / denominator, eps)
        i_e0scale = coefficient * self.p * np.trapz(eps ** (self.p + 1) / denominator, eps)
        i_scalescale = coefficient * np.trapz(eps ** (self.p + 2) / denominator, eps)
        return float(i_e0e0), float(i_e0scale), float(i_scalescale)

    def binned_midpoint_count(self):
        _, _, _, counts = self._midpoint_bins()
        return float(np.sum(counts))

    def bin_count(self):
        edges = self._bin_edges()
        return max(edges.size - 1, 0)

    def binned_errors(self):
        edges, centers, widths, counts = self._midpoint_bins()
        eps_centers = self.e0 - centers
        valid = (counts > 0) & (eps_centers > 0)
        if not np.any(valid):
            return {
                "gaussian": float("nan"),
                "fisher": float("nan"),
                "gaussian_free": float("nan"),
                "fisher_free": float("nan"),
                "gaussian_resolution": float("nan"),
                "fisher_resolution": float("nan"),
                "gaussian_resolution_free": float("nan"),
                "fisher_resolution_free": float("nan"),
            }

        dlogn_de0 = np.zeros_like(counts)
        dlogn_de0[valid] = self.p / eps_centers[valid]
        dcounts_de0 = counts * dlogn_de0

        gaussian_information = float(np.sum(counts[valid] * dlogn_de0[valid] ** 2))
        gaussian_sigma = 1.0 / math.sqrt(gaussian_information)
        gaussian_free_sigma, _ = self._two_parameter_sigmas(
            gaussian_information,
            float(np.sum(dcounts_de0[valid])),
            float(np.sum(counts[valid])),
        )

        midpoint_energy_sigma = np.zeros_like(counts)
        midpoint_energy_sigma[valid] = (
            np.abs(dcounts_de0[valid]) * self.sigma_e / np.sqrt(counts[valid])
        )
        combined_variance = counts + midpoint_energy_sigma * midpoint_energy_sigma
        combined_valid = valid & (combined_variance > 0)
        gaussian_resolution_information = float(
            np.sum(dcounts_de0[combined_valid] ** 2 / combined_variance[combined_valid])
        )
        gaussian_resolution_sigma = 1.0 / math.sqrt(gaussian_resolution_information)
        gaussian_resolution_free_sigma, _ = self._two_parameter_sigmas(
            gaussian_resolution_information,
            float(
                np.sum(
                    dcounts_de0[combined_valid]
                    * counts[combined_valid]
                    / combined_variance[combined_valid]
                )
            ),
            float(
                np.sum(
                    counts[combined_valid]
                    * counts[combined_valid]
                    / combined_variance[combined_valid]
                )
            ),
        )

        fisher_information = 0.0
        fisher_cross_information = 0.0
        fisher_scale_information = 0.0
        fisher_resolution_information = 0.0
        fisher_resolution_cross_information = 0.0
        fisher_resolution_scale_information = 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            mu = self._bin_mean(lo, hi)
            derivative = self._bin_dmu_de0(lo, hi)
            if mu <= 0:
                continue
            fisher_information += derivative * derivative / mu
            fisher_cross_information += derivative
            fisher_scale_information += mu

            energy_sigma = abs(derivative) * self.sigma_e / math.sqrt(mu)
            variance = mu + energy_sigma * energy_sigma
            fisher_resolution_information += derivative * derivative / variance
            fisher_resolution_cross_information += derivative * mu / variance
            fisher_resolution_scale_information += mu * mu / variance

        fisher_sigma = 1.0 / math.sqrt(fisher_information)
        fisher_free_sigma, _ = self._two_parameter_sigmas(
            fisher_information,
            fisher_cross_information,
            fisher_scale_information,
        )
        fisher_resolution_sigma = 1.0 / math.sqrt(fisher_resolution_information)
        fisher_resolution_free_sigma, _ = self._two_parameter_sigmas(
            fisher_resolution_information,
            fisher_resolution_cross_information,
            fisher_resolution_scale_information,
        )

        return {
            "gaussian": gaussian_sigma,
            "fisher": fisher_sigma,
            "gaussian_free": gaussian_free_sigma,
            "fisher_free": fisher_free_sigma,
            "gaussian_resolution": gaussian_resolution_sigma,
            "fisher_resolution": fisher_resolution_sigma,
            "gaussian_resolution_free": gaussian_resolution_free_sigma,
            "fisher_resolution_free": fisher_resolution_free_sigma,
        }

    def monte_carlo_errors(self):
        edges = self._bin_edges()
        mu = np.array([self._bin_mean(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])])
        derivative = np.array(
            [self._bin_dmu_de0(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])]
        )
        valid = mu > 0
        if not np.any(valid):
            return float("nan"), float("nan")

        mu = mu[valid]
        derivative = derivative[valid]
        variance = mu
        i_e0e0 = float(np.sum(derivative * derivative / variance))
        i_e0scale = float(np.sum(derivative))
        i_scalescale = float(np.sum(mu))
        information = np.array(
            [[i_e0e0, i_e0scale], [i_e0scale, i_scalescale]], dtype=float
        )
        rng = np.random.default_rng(12345)
        fixed_estimates = np.empty(self.mc_runs)
        free_estimates = np.empty(self.mc_runs)

        for index in range(self.mc_runs):
            observed = rng.poisson(mu)
            count_floor = np.maximum(observed, 1.0)
            energy_count_sigma = np.abs(derivative) * self.sigma_e / np.sqrt(count_floor)
            residual = observed - mu + rng.normal(0.0, energy_count_sigma)

            fixed_estimates[index] = float(
                np.sum(derivative * residual / variance) / i_e0e0
            )
            rhs = np.array(
                [
                    np.sum(derivative * residual / variance),
                    np.sum(mu * residual / variance),
                ],
                dtype=float,
            )
            free_estimates[index] = float(np.linalg.solve(information, rhs)[0])

        return (
            float(np.std(fixed_estimates, ddof=1)),
            float(np.std(free_estimates, ddof=1)),
        )

    def realized_monte_carlo_errors(self, progress_callback=None, cancel_event=None):
        edges = self._bin_edges()
        mu = np.array([self._bin_mean(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])])
        derivative = np.array(
            [self._bin_dmu_de0(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])]
        )
        valid = mu > 0
        if not np.any(valid):
            return float("nan"), float("nan")

        mu_valid = mu[valid]
        derivative_valid = derivative[valid]
        variance = mu_valid
        i_e0e0 = float(np.sum(derivative_valid * derivative_valid / variance))
        i_e0scale = float(np.sum(derivative_valid))
        i_scalescale = float(np.sum(mu_valid))
        information = np.array(
            [[i_e0e0, i_e0scale], [i_e0scale, i_scalescale]], dtype=float
        )

        rng = np.random.default_rng()
        expected_total = self.total_counts_integral()
        fixed_estimates = []
        free_estimates = []
        chunk_size = 1_000_000
        width = self.window_width

        for run_index in range(self.mc_runs):
            if cancel_event is not None and cancel_event.is_set():
                return None

            event_count = int(rng.poisson(expected_total))
            observed = np.zeros(edges.size - 1, dtype=float)
            completed = 0

            while completed < event_count:
                if cancel_event is not None and cancel_event.is_set():
                    return None

                current_chunk = min(chunk_size, event_count - completed)
                eps = width * rng.random(current_chunk) ** (1.0 / (self.p + 1.0))
                true_energies = self.e0 - eps
                measured_energies = true_energies + rng.normal(
                    0.0, self.sigma_e, current_chunk
                )
                observed += np.histogram(measured_energies, bins=edges)[0]
                completed += current_chunk

                if progress_callback is not None:
                    progress_callback(run_index, completed, event_count)

            residual = observed[valid] - mu_valid
            fixed_estimates.append(
                float(np.sum(derivative_valid * residual / variance) / i_e0e0)
            )
            rhs = np.array(
                [
                    np.sum(derivative_valid * residual / variance),
                    np.sum(mu_valid * residual / variance),
                ],
                dtype=float,
            )
            free_estimates.append(float(np.linalg.solve(information, rhs)[0]))

            if progress_callback is not None:
                progress_callback(run_index + 1, 0, 0)

        return (
            float(np.std(fixed_estimates, ddof=1)),
            float(np.std(free_estimates, ddof=1)),
        )

    def _midpoint_bins(self):
        edges = self._bin_edges()
        centers = 0.5 * (edges[:-1] + edges[1:])
        widths = edges[1:] - edges[:-1]
        densities = self.density(centers)
        counts = densities * widths * self.time_s
        return edges, centers, widths, counts

    def _bin_edges(self):
        edges = np.arange(self.emin, self.e0, self.bin_width)
        if edges.size == 0 or edges[-1] < self.e0:
            edges = np.append(edges, self.e0)
        return edges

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

    def _bin_dmu_de0(self, lo, hi):
        eps_hi = self.e0 - lo
        eps_lo = self.e0 - hi
        return (
            self.n1 * self.time_s * (eps_hi**self.p - eps_lo**self.p) / self.e1**self.p
        )

    def _two_parameter_sigmas(self, i_e0e0, i_e0scale, i_scalescale):
        if i_e0e0 <= 0 or i_scalescale <= 0:
            return float("nan"), float("nan")
        determinant = i_e0e0 * i_scalescale - i_e0scale * i_e0scale
        if determinant <= 0:
            return float("inf"), float("inf")
        e0_sigma = math.sqrt(i_scalescale / determinant)
        scale_sigma = math.sqrt(i_e0e0 / determinant)
        return e0_sigma, scale_sigma

class EndpointApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Tritium Endpoint Counting")
        self.geometry("1120x720")
        self.realized_mc_cancel_event = None
        self.realized_mc_queue = None
        self.realized_mc_thread = None
        self.realized_mc_window = None
        self.realized_mc_status = None
        self.realized_mc_run_status = None
        self.realized_mc_current_progress = None
        self.realized_mc_total_progress = None
        self.realized_mc_total_runs = 0

        self.vars = {
            "E0": tk.StringVar(value="18575.0"),
            "E0_offset": tk.StringVar(value="900.0"),
            "E1": tk.StringVar(value="900.0"),
            "n1": tk.StringVar(value="2.0"),
            "p": tk.StringVar(value="2.0"),
            "time_s": tk.StringVar(value="40000.0"),
            "bin_width": tk.StringVar(value="0.5"),
            "sigma_e": tk.StringVar(value="1.0"),
            "mc_runs": tk.StringVar(value="100"),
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
            ("Detector resolution sigma_E", "sigma_e", "eV"),
            ("Number of MC runs", "mc_runs", ""),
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
        self.realized_mc_button = ttk.Button(
            controls, text="Run Realized MC", command=self.run_realized_monte_carlo
        )
        self.realized_mc_button.grid(
            row=len(fields) + 1, column=0, columnspan=3, sticky="ew", pady=(0, 8)
        )

        self.result_text = tk.Text(controls, height=24, width=46, wrap=tk.WORD)
        self.result_text.grid(
            row=len(fields) + 2, column=0, columnspan=3, sticky="nsew", pady=(8, 0)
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
            "sigma_e": float(self.vars["sigma_e"].get()),
            "mc_runs": int(float(self.vars["mc_runs"].get())),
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

    def run_realized_monte_carlo(self):
        try:
            model = self.read_model()
        except Exception as exc:
            self._show_error(exc)
            return

        if self.realized_mc_thread is not None and self.realized_mc_thread.is_alive():
            return

        self.realized_mc_cancel_event = threading.Event()
        self.realized_mc_queue = queue.Queue()
        self._show_realized_mc_progress(model)
        self.realized_mc_button.configure(state=tk.DISABLED)

        def progress_callback(run_index, completed, total):
            self.realized_mc_queue.put(("progress", run_index, completed, total))

        def worker():
            try:
                result = model.realized_monte_carlo_errors(
                    progress_callback=progress_callback,
                    cancel_event=self.realized_mc_cancel_event,
                )
                if result is None:
                    self.realized_mc_queue.put(("cancelled",))
                else:
                    self.realized_mc_queue.put(("done", model, result[0], result[1]))
            except Exception as exc:
                self.realized_mc_queue.put(("error", exc))

        self.realized_mc_thread = threading.Thread(target=worker, daemon=True)
        self.realized_mc_thread.start()
        self.after(100, self._poll_realized_mc_queue)

    def _show_realized_mc_progress(self, model):
        self.realized_mc_window = tk.Toplevel(self)
        self.realized_mc_window.title("Realized Monte Carlo")
        self.realized_mc_window.resizable(False, False)
        self.realized_mc_window.protocol("WM_DELETE_WINDOW", self._cancel_realized_monte_carlo)
        self.realized_mc_total_runs = model.mc_runs

        frame = ttk.Frame(self.realized_mc_window, padding=14)
        frame.grid(row=0, column=0, sticky="nsew")

        self.realized_mc_status = tk.StringVar(value="Starting realized Monte Carlo...")
        self.realized_mc_run_status = tk.StringVar(value=f"Runs: 0 / {model.mc_runs:g}")
        ttk.Label(frame, textvariable=self.realized_mc_status, width=46).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8)
        )
        ttk.Label(frame, text="Current run").grid(row=1, column=0, sticky="w")
        self.realized_mc_current_progress = ttk.Progressbar(
            frame, length=320, mode="determinate", maximum=100.0
        )
        self.realized_mc_current_progress.grid(row=1, column=1, sticky="ew", padx=(8, 0))
        ttk.Label(frame, textvariable=self.realized_mc_run_status).grid(
            row=2, column=0, sticky="w", pady=(8, 0)
        )
        self.realized_mc_total_progress = ttk.Progressbar(
            frame, length=320, mode="determinate", maximum=float(model.mc_runs)
        )
        self.realized_mc_total_progress.grid(row=2, column=1, sticky="ew", padx=(8, 0), pady=(8, 0))
        ttk.Button(frame, text="Cancel", command=self._cancel_realized_monte_carlo).grid(
            row=3, column=0, columnspan=2, sticky="ew", pady=(14, 0)
        )

    def _cancel_realized_monte_carlo(self):
        if self.realized_mc_cancel_event is not None:
            self.realized_mc_cancel_event.set()
        if self.realized_mc_status is not None:
            self.realized_mc_status.set("Cancelling...")

    def _poll_realized_mc_queue(self):
        if self.realized_mc_queue is None:
            return

        try:
            while True:
                message = self.realized_mc_queue.get_nowait()
                self._handle_realized_mc_message(message)
        except queue.Empty:
            pass

        if self.realized_mc_thread is not None and self.realized_mc_thread.is_alive():
            self.after(100, self._poll_realized_mc_queue)

    def _handle_realized_mc_message(self, message):
        message_type = message[0]
        if message_type == "progress":
            _, run_index, completed, total = message
            if total > 0:
                current_percent = 100.0 * completed / total
                total_progress = run_index + completed / total
                self.realized_mc_current_progress["value"] = current_percent
                self.realized_mc_total_progress["value"] = total_progress
                self.realized_mc_status.set(
                    f"Run {run_index + 1:g}: {completed:g} / {total:g} electrons"
                )
                self.realized_mc_run_status.set(
                    f"Runs: {run_index:g} / {self.realized_mc_total_runs:g}"
                )
            else:
                self.realized_mc_current_progress["value"] = 0.0
                self.realized_mc_total_progress["value"] = run_index
                self.realized_mc_run_status.set(
                    f"Runs: {run_index:g} / {self.realized_mc_total_runs:g}"
                )
        elif message_type == "done":
            _, model, fixed_error, free_error = message
            self._finish_realized_monte_carlo()
            self._append_realized_monte_carlo_result(model, fixed_error, free_error)
        elif message_type == "cancelled":
            self._finish_realized_monte_carlo()
        elif message_type == "error":
            _, exc = message
            self._finish_realized_monte_carlo()
            self._show_error(exc)

    def _finish_realized_monte_carlo(self):
        if self.realized_mc_window is not None and self.realized_mc_window.winfo_exists():
            self.realized_mc_window.destroy()
        self.realized_mc_window = None
        self.realized_mc_button.configure(state=tk.NORMAL)

    def _append_realized_monte_carlo_result(self, model, fixed_error, free_error):
        lines = [
            "",
            "",
            f"Realized Monte Carlo Bins: {model.bin_count():g} bins, Number of runs {model.mc_runs:g}",
            "-------------------",
            "Endpoint error, fixed scale",
            f"Total endpoint error = {fixed_error:.6g} eV",
            "",
            "",
            "Endpoint error, free scale",
            f"Total endpoint error = {free_error:.6g} eV",
        ]
        self.result_text.configure(state=tk.NORMAL)
        if self.result_text.get("end-2c", "end-1c") not in ("\n", ""):
            self.result_text.insert(tk.END, "\n")
        self.result_text.insert(tk.END, "\n".join(lines))
        self.result_text.configure(state=tk.DISABLED)

    def _update_results(self, model):
        total_counts = model.total_counts_integral()
        binned_counts = model.binned_midpoint_count()
        bin_count = model.bin_count()
        gaussian_integral = model.gaussian_error_integral()
        fisher_integral = model.fisher_error_integral()
        gaussian_integral_free_scale, _ = model.gaussian_errors_integral_free_scale()
        fisher_integral_free_scale, _ = model.fisher_errors_integral_free_scale()
        resolution_integral, resolution_integral_free_scale, _ = (
            model.energy_resolution_errors_integral_free_scale()
        )
        binned_errors = model.binned_errors()
        monte_carlo_fixed, monte_carlo_free = model.monte_carlo_errors()
        resolution_contribution = math.sqrt(
            max(resolution_integral * resolution_integral - gaussian_integral * gaussian_integral, 0.0)
        )
        resolution_contribution_free_scale = math.sqrt(
            max(
                resolution_integral_free_scale * resolution_integral_free_scale
                - gaussian_integral_free_scale * gaussian_integral_free_scale,
                0.0,
            )
        )
        binned_resolution_contribution = math.sqrt(
            max(
                binned_errors["gaussian_resolution"] * binned_errors["gaussian_resolution"]
                - binned_errors["gaussian"] * binned_errors["gaussian"],
                0.0,
            )
        )
        binned_resolution_contribution_free_scale = math.sqrt(
            max(
                binned_errors["gaussian_resolution_free"]
                * binned_errors["gaussian_resolution_free"]
                - binned_errors["gaussian_free"] * binned_errors["gaussian_free"],
                0.0,
            )
        )

        lines = [
            "Model",
            f"n(E) = n1 * ((E0 - E) / E1)^p",
            f"fixed pivot energy = E0 - E1 = {model.epivot:g} eV",
            f"detector single-count energy resolution sigma_E = {model.sigma_e:g} eV",
            "",
            "Window",
            f"Emin to E0 = {model.emin:g} to {model.e0:g} eV",
            f"left edge offset from E0 = {model.window_width:g} eV",
            "",
            "Counts",
            f"integral count = {total_counts:.6g}",
            "",
            "Case 1: moving n1 anchor",
            "n1 is defined at fitted E0 - E1",
            f"binned midpoint count = {binned_counts:.6g}",
            "",
            "Small Bin Integral",
            "-------------------",
            "Endpoint error, fixed scale",
            f"Gaussian propagation = {gaussian_integral:.6g} eV",
            f"Poisson Fisher = {fisher_integral:.6g} eV",
            f"Energy Resolution Contribution = {resolution_contribution:.6g} eV",
            f"Gaussian + Energy Res = {resolution_integral:.6g} eV",
            f"Poisson Fisher + Energy Res = {resolution_integral:.6g} eV",
            "",
            "",
            "Endpoint error, free scale",
            f"Gaussian propagation = {gaussian_integral_free_scale:.6g} eV",
            f"Poisson Fisher = {fisher_integral_free_scale:.6g} eV",
            f"Energy Resolution Contribution = {resolution_contribution_free_scale:.6g} eV",
            f"Gaussian + Energy Res = {resolution_integral_free_scale:.6g} eV",
            f"Poisson Fisher + Energy Res = {resolution_integral_free_scale:.6g} eV",
            "",
            "",
            f"Finite Bins: {bin_count:g} bins",
            "-------------------",
            "Endpoint error, fixed scale",
            f"Gaussian propagation = {binned_errors['gaussian']:.6g} eV",
            f"Poisson Fisher = {binned_errors['fisher']:.6g} eV",
            f"Energy Resolution Contribution = {binned_resolution_contribution:.6g} eV",
            f"Gaussian + Energy Res = {binned_errors['gaussian_resolution']:.6g} eV",
            f"Poisson Fisher + Energy Res = {binned_errors['fisher_resolution']:.6g} eV",
            "",
            "",
            "Endpoint error, free scale",
            f"Gaussian propagation = {binned_errors['gaussian_free']:.6g} eV",
            f"Poisson Fisher = {binned_errors['fisher_free']:.6g} eV",
            f"Energy Resolution Contribution = {binned_resolution_contribution_free_scale:.6g} eV",
            f"Gaussian + Energy Res = {binned_errors['gaussian_resolution_free']:.6g} eV",
            f"Poisson Fisher + Energy Res = {binned_errors['fisher_resolution_free']:.6g} eV",
            "",
            "",
            f"Monte Carlo Bins: {bin_count:g} bins, Number of runs {model.mc_runs:g}",
            "-------------------",
            "Endpoint error, fixed scale",
            f"Total endpoint error = {monte_carlo_fixed:.6g} eV",
            "",
            "",
            "Endpoint error, free scale",
            f"Total endpoint error = {monte_carlo_free:.6g} eV",
        ]

        self.result_text.configure(state=tk.NORMAL)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, "\n".join(lines))
        self.result_text.configure(state=tk.DISABLED)

    def _update_plot(self, model):
        energies = np.linspace(model.emin, model.e0, model.grid_points)
        densities = model.density(energies)
        density_sigma = np.sqrt(np.maximum(densities / (model.time_s * model.bin_width), 0.0))
        energy_density_sigma = model.density_energy_resolution_sigma(energies)
        combined_density_sigma = np.sqrt(
            density_sigma * density_sigma + energy_density_sigma * energy_density_sigma
        )
        e1_energy = model.e0 - model.e1
        e1_density = model.density(np.array([e1_energy]))[0]

        lower = np.maximum(densities - density_sigma, 0.0)
        upper = densities + density_sigma
        combined_lower = np.maximum(densities - combined_density_sigma, 0.0)
        combined_upper = densities + combined_density_sigma

        self.ax.clear()
        self.ax.plot(energies, densities, color="#1f77b4", label="count density n(E)")
        if model.sigma_e > 0:
            self.ax.fill_between(
                energies,
                combined_lower,
                combined_upper,
                color="#ff7f0e",
                alpha=0.16,
                label="counting + sigma_E band",
                zorder=0,
            )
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
        self.ax.set_xlim(model.emin - model.sigma_e, model.e0 + model.sigma_e)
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
