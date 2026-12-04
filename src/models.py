"""The four VaR / ES models. Losses are positive, and the forecast for day t only uses data before t."""

import logging
import warnings
from abc import ABC, abstractmethod
from collections import deque

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import optimize, stats

log = logging.getLogger(__name__)

A99, A975 = 0.99, 0.975
WINDOW = 500
REFIT = 21
NU_BOUNDS = (2.1, 100.0)


class BaseRiskModel(ABC):

    name = "base"

    def __init__(self, window=WINDOW):
        self.window = window
        self.tail_sampler_ = None
        self.diagnostics_ = {}

    def forecast(self, returns):
        if len(returns) <= self.window:
            raise ValueError("Series is not longer than the estimation window.")
        if returns.isna().any():
            raise ValueError("Returns contain NaN.")
        cols = self._forecast(returns.to_numpy(dtype=float))
        index = returns.index[self.window:]
        loss = -returns.to_numpy(dtype=float)[self.window:]
        return pd.DataFrame({"loss": loss, **cols}, index=index)

    @abstractmethod
    def _forecast(self, r):
        pass


def empirical_risk(sample):
    """VaR99, VaR97.5, ES97.5 and the tail from a sample of losses."""
    q99, q975 = np.quantile(sample, [A99, A975])
    tail = sample[sample > q975]
    if tail.size == 0:  # only possible with ties at the maximum
        tail = np.array([q975])
    return float(q99), float(q975), float(tail.mean()), tail


class HistoricalSimulation(BaseRiskModel):

    name = "HS"

    def _forecast(self, r):
        losses, w = -r, self.window
        n = len(r) - w
        v99, v975, es = np.empty(n), np.empty(n), np.empty(n)
        tails = []
        for i in range(n):
            v99[i], v975[i], es[i], tail = empirical_risk(losses[i:i + w])
            tails.append(tail)
        self.tail_sampler_ = lambda d, u: tails[d][(u * tails[d].size).astype(int)]
        return {"var_99": v99, "var_975": v975, "es_975": es}


class NormalVarCov(BaseRiskModel):

    name = "Normal"

    def _forecast(self, r):
        losses, w = pd.Series(-r), self.window
        mu = losses.rolling(w).mean().shift(1).to_numpy()[w:]
        sd = losses.rolling(w).std(ddof=1).shift(1).to_numpy()[w:]
        z99, z975 = stats.norm.ppf([A99, A975])
        self.tail_sampler_ = lambda d, u: mu[d] + sd[d] * stats.norm.ppf(A975 + (1 - A975) * u)
        return {
            "var_99": mu + sd * z99,
            "var_975": mu + sd * z975,
            "es_975": mu + sd * stats.norm.pdf(z975) / (1 - A975),
        }


def fit_t_dof(sample, start=6.0):
    x = (sample - sample.mean()) / sample.std(ddof=1)

    def nll(theta):
        nu, loc, log_s = theta
        return -float(stats.t.logpdf(x, nu, loc=loc, scale=np.exp(log_s)).sum())

    res = optimize.minimize(
        nll, x0=np.array([start, 0.0, np.log(0.8)]), method="L-BFGS-B",
        bounds=[NU_BOUNDS, (-1.0, 1.0), (-4.0, 2.0)],
    )
    if not res.success:
        log.warning("Student-t MLE did not converge: %s; keeping nu=%.2f", res.message, start)
        return start
    return float(np.clip(res.x[0], *NU_BOUNDS))


def em_location_scale(losses, nu, w):
    """Second Student-t version, used to check the result doesn't depend on how I scale it."""
    n = losses.size - w
    mu_out, s_out = np.empty(n), np.empty(n)
    mu, s = float(np.median(losses[:w])), float(losses[:w].std())
    for i in range(n):
        x, k = losses[i:i + w], nu[i]
        for _ in range(100):
            u = (k + 1) / (k + ((x - mu) / s) ** 2)
            new_mu = float((u * x).sum() / u.sum())
            new_s = float(np.sqrt((u * (x - new_mu) ** 2).mean()))
            done = abs(new_s - s) <= 1e-8 * s
            mu, s = new_mu, new_s
            if done:
                break
        mu_out[i], s_out[i] = mu, s
    return mu_out, s_out


class StudentTVarCov(BaseRiskModel):

    name = "Student-t"

    def __init__(self, window=WINDOW, scale="moment"):
        super().__init__(window)
        if scale not in ("moment", "mle"):
            raise ValueError("scale must be 'moment' or 'mle'")
        self.scale = scale

    def _forecast(self, r):
        losses, w = -r, self.window
        n = len(r) - w
        nu = np.empty(n)
        current = 6.0
        for i in range(n):
            if i % REFIT == 0:
                current = fit_t_dof(losses[i:i + w], current)
            nu[i] = current
        roll = pd.Series(losses).rolling(w)
        mu = roll.mean().shift(1).to_numpy()[w:]
        s = roll.std(ddof=1).shift(1).to_numpy()[w:] * np.sqrt((nu - 2) / nu)
        if self.scale == "mle":
            mu, s = em_location_scale(losses, nu, w)
        q99, q975 = stats.t.ppf(A99, nu), stats.t.ppf(A975, nu)
        es_std = stats.t.pdf(q975, nu) / (1 - A975) * (nu + q975**2) / (nu - 1)
        self.tail_sampler_ = lambda d, u: mu[d] + s[d] * stats.t.ppf(A975 + (1 - A975) * u, nu[d])
        self.diagnostics_ = {"refits": int(np.ceil(n / REFIT)), "fallbacks": 0,
                             "median_nu": float(np.median(nu)),
                             "pct_days_nu_at_floor": 100 * float(np.mean(nu <= NU_BOUNDS[0] + 1e-6))}
        return {"var_99": mu + s * q99, "var_975": mu + s * q975, "es_975": mu + s * es_std, "nu": nu}


def gjr_filter(y, p):
    """Run the GARCH recursion over one window."""
    c, phi, omega, alpha, gamma, beta = p[:6]
    eps = y[1:] - c - phi * y[:-1]
    tau = min(75, eps.size)
    weights = 0.94 ** np.arange(tau)
    backcast = float(np.dot(weights / weights.sum(), eps[:tau] ** 2))
    s2 = np.empty_like(eps)
    s2[0] = omega + (alpha + 0.5 * gamma + beta) * backcast
    for i in range(1, eps.size):
        s2[i] = omega + (alpha + gamma * (eps[i - 1] < 0)) * eps[i - 1] ** 2 + beta * s2[i - 1]
    return eps, s2


class FHSGJRGARCH(BaseRiskModel):

    name = "FHS-GJR-GARCH"
    SCALE = 100.0

    def __init__(self, window=WINDOW, refit=REFIT, max_persistence=0.9999):
        super().__init__(window)
        self.refit = refit
        self.max_persistence = max_persistence

    def _fit(self, y):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # convergence is checked explicitly below
                res = arch_model(
                    y, mean="AR", lags=1, vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False
                ).fit(disp="off", show_warning=False)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            log.warning("GARCH fit raised %s", exc)
            return None
        p = np.asarray(res.params, dtype=float)
        omega, alpha, gamma, beta = p[2:6]
        persistence = alpha + 0.5 * gamma + beta
        if res.convergence_flag != 0 or not np.isfinite(p).all() or omega <= 0 or persistence >= self.max_persistence:
            log.warning("GARCH fit rejected (flag=%s, omega=%.3g, persistence=%.5f)",
                        res.convergence_flag, omega, persistence)
            return None
        return p

    def _forecast(self, r):
        y, w = r * self.SCALE, self.window
        n = len(r) - w
        out = {k: np.empty(n) for k in
               ("var_99", "var_975", "es_975", "cond_mean", "cond_vol", "oos_std_resid", "nu")}
        tails = []
        params = None
        buffer = deque(maxlen=w - 1)  # standardised LOSS residuals
        eps_prev = s2_prev = 0.0
        refits = fallbacks = 0
        self.fallback_positions_ = []

        for i in range(n):
            t = i + w
            if i % self.refit == 0:
                window = y[t - w:t]
                refits += 1
                fitted = self._fit(window)
                if fitted is None:
                    fallbacks += 1
                    self.fallback_positions_.append(t)
                    if params is None:  # no earlier vector exists: conservative defaults
                        v = window.var()
                        fitted = np.array([window.mean(), 0.0, 0.05 * v, 0.03, 0.10, 0.87, 8.0])
                    else:
                        fitted = params
                    log.warning("Using fallback parameters at observation %d", t)
                params = fitted
                eps, s2 = gjr_filter(window, params)
                buffer = deque(-eps / np.sqrt(s2), maxlen=w - 1)
                eps_prev, s2_prev = eps[-1], s2[-1]

            c, phi, omega, alpha, gamma, beta, nu = params
            mu = c + phi * y[t - 1]
            s2 = omega + (alpha + gamma * (eps_prev < 0)) * eps_prev**2 + beta * s2_prev
            sigma = np.sqrt(s2)

            q99, q975, es, tail = empirical_risk(np.fromiter(buffer, float, len(buffer)))
            out["var_99"][i] = (-mu + sigma * q99) / self.SCALE
            out["var_975"][i] = (-mu + sigma * q975) / self.SCALE
            out["es_975"][i] = (-mu + sigma * es) / self.SCALE
            out["cond_mean"][i] = mu / self.SCALE
            out["cond_vol"][i] = sigma / self.SCALE
            out["nu"][i] = nu
            tails.append((-mu + sigma * tail) / self.SCALE)

            # Day t is realised only after its forecast has been recorded.
            eps_t = y[t] - mu
            z_t = -eps_t / sigma
            out["oos_std_resid"][i] = z_t
            buffer.append(z_t)
            eps_prev, s2_prev = eps_t, s2

        self.tail_sampler_ = lambda d, u: tails[d][(u * tails[d].size).astype(int)]
        self.diagnostics_ = {"refits": refits, "fallbacks": fallbacks,
                             "median_nu": float(np.median(out["nu"]))}
        return out


def all_models(window=WINDOW):
    return [cls(window) for cls in (HistoricalSimulation, NormalVarCov, StudentTVarCov, FHSGJRGARCH)]
