"""Statistics for one histogram: signal shapes, Poisson sampling and the likelihood-ratio Z-scan."""
import numpy as np
import scipy

import signals


class Workspace:

    def __init__(self, bkg_hist, bin_edges, inj_sig, hypo_sig, seed=None, tol=1e-4):
        self.bkg_hist = np.asarray(bkg_hist, dtype=float)
        self.bin_edges = np.asarray(bin_edges, dtype=float)
        self.bin_widths = np.diff(self.bin_edges)
        self.bin_centers = self.bin_edges[:-1] + self.bin_widths / 2
        self.tol = tol
        self.rng = np.random.default_rng(seed)

        # Signal shapes: function from signals.py, width in units of the local bin width,
        # and extra parameters ([lo, hi] lists are drawn uniformly once per histogram)
        self.inj_sig_func = getattr(signals, inj_sig["function"])
        self.inj_width_bins = inj_sig["width"]
        self.inj_sig_params = self._draw_params(inj_sig)

        self.hypo_sig_func = getattr(signals, hypo_sig["function"])
        self.hypo_width_bins = hypo_sig["width"]
        self.hypo_sig_params = self._draw_params(hypo_sig)

        self.mu = 0.0             # signal strength
        self.data = None          # observed (Poisson-fluctuated) histogram
        self.inj_sig_hist = None  # normalised injected signal shape
        self.hypo_sig_hist = None # normalised signal hypothesis shape

    def _draw_params(self, sig):
        params = {}
        for name, value in (sig.get("parameters") or {}).items():
            params[name] = self.rng.uniform(*value) if isinstance(value, (list, tuple)) else value
        return params

    def asimov(self, pdf, mean, width, params):
        """Histogram of `pdf` (area normalised to 1): pdf at bin centre times bin width."""
        hist = pdf(self.bin_centers, mean, width, params) * self.bin_widths
        return hist / np.sum(hist)

    def set_injected_signal(self, mean, bin_index):
        width = self.bin_widths[bin_index] * self.inj_width_bins
        self.inj_sig_hist = self.asimov(self.inj_sig_func, mean, width, self.inj_sig_params)

    def set_hypothesis_signal(self, bin_index):
        mean = self.bin_centers[bin_index]
        width = self.bin_widths[bin_index] * self.hypo_width_bins
        self.hypo_sig_hist = self.asimov(self.hypo_sig_func, mean, width, self.hypo_sig_params)

    def sample(self):
        """Poisson-fluctuate background + mu * injected signal."""
        return self.rng.poisson(self.bkg_hist + self.mu * self.inj_sig_hist)

    def nll(self, mu):
        """Poisson negative log-likelihood of self.data for bkg + mu * hypothesis (constant term dropped)."""
        n_exp = np.clip(self.bkg_hist + mu * self.hypo_sig_hist, 1e-12, None)
        return -np.sum(self.data * np.log(n_exp) - n_exp)

    def fit(self):
        """Best-fit signal strength mu_hat; returns (mu_hat, nll at mu_hat)."""
        bracket = np.sum(np.abs(self.data - self.bkg_hist))
        res = scipy.optimize.minimize_scalar(self.nll, bracket=(0, bracket), tol=self.tol,
                                             options={"maxiter": 500000})
        if not res.success:
            print(f"Fit did not converge: {res.message}")
        return res.x, res.fun

    def hypo_test(self):
        """Two-sided significance Z of the hypothesis signal in self.data (negative for a deficit)."""
        nll_null = self.nll(0.0)
        mu_hat, nll_alt = self.fit()
        q0 = 2 * (nll_null - nll_alt)
        return np.sqrt(q0) if mu_hat >= 0 else -np.sqrt(q0)

    def z_for_injected_mu(self, mu_inj):
        """Z of the un-fluctuated (Asimov) data bkg + mu_inj * injected signal."""
        self.data = self.bkg_hist + mu_inj * self.inj_sig_hist
        return self.hypo_test()

    def mu_for_wanted_z(self, wanted_z):
        """Signal strength whose Asimov significance equals wanted_z, or None if not found."""
        res = scipy.optimize.minimize_scalar(lambda mu: abs(self.z_for_injected_mu(mu) - wanted_z),
                                             bounds=(0.0, 1e6), method="bounded",
                                             options={"xatol": self.tol})
        if not res.success or abs(self.z_for_injected_mu(res.x) - wanted_z) > 1e-2:
            print("Could not find mu for the wanted Z. Skipping this sample.")
            return None
        return res.x

    def z_scan(self):
        """Z of a signal hypothesis centred on every bin, given self.data. None if a fit fails."""
        z = []
        for j in range(len(self.bin_centers)):
            self.set_hypothesis_signal(j)
            z_j = self.hypo_test()
            if np.isnan(z_j):
                print("Z is NaN. Skipping this histogram.")
                return None
            z.append(z_j)
        return np.array(z)
