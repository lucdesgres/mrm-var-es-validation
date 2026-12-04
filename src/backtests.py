"""Backtests. Note: ES isn't elicitable on its own, only together with VaR, so Z2 checks calibration and doesn't rank models."""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

from .models import A975

BASEL_WINDOW = 250


def _loglik(n0, n1, p):
    return float(xlogy(n0, 1 - p) + xlogy(n1, p))


def kupiec_pof(hits, p=0.01):
    hits = np.asarray(hits, dtype=bool)
    t, x = hits.size, int(hits.sum())
    lr = max(0.0, -2 * (_loglik(t - x, x, p) - _loglik(t - x, x, x / t)))
    return lr, float(stats.chi2.sf(lr, 1))


def christoffersen(hits, p=0.01):
    h = np.asarray(hits, dtype=int)
    prev, cur = h[:-1], h[1:]
    n00 = int(((prev == 0) & (cur == 0)).sum())
    n01 = int(((prev == 0) & (cur == 1)).sum())
    n10 = int(((prev == 1) & (cur == 0)).sum())
    n11 = int(((prev == 1) & (cur == 1)).sum())
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    restricted = _loglik(n00 + n10, n01 + n11, pi)
    free = _loglik(n00, n01, pi01) + _loglik(n10, n11, pi11)
    lr_ind = max(0.0, -2 * (restricted - free))
    lr_uc, _ = kupiec_pof(h, p)
    lr_cc = lr_uc + lr_ind
    return {
        "lr_ind": lr_ind, "p_ind": float(stats.chi2.sf(lr_ind, 1)),
        "lr_cc": lr_cc, "p_cc": float(stats.chi2.sf(lr_cc, 2)),
        "pi01": pi01, "pi11": pi11, "n11": n11,
    }


def acerbi_szekely_z2(
    loss, var, es, sampler,
    alpha=A975, n_sims=10_000, seed=42,
):
    """Z2 below 0 means tail losses were bigger than the model said. p-value from simulation."""
    loss, var, es = (np.asarray(a, dtype=float) for a in (loss, var, es))
    if np.any(es <= 0):
        raise ValueError("Z2 requires strictly positive ES forecasts.")
    t, q = loss.size, 1 - alpha
    z_obs = 1 - float(np.sum(loss * (loss > var) / es)) / (t * q)
    rng = np.random.default_rng(seed)
    total = np.zeros(n_sims)
    for day in range(t):
        sims = np.flatnonzero(rng.random(n_sims) < q)
        if sims.size:
            total[sims] += sampler(day, rng.random(sims.size)) / es[day]
    z_sim = 1 - total / (t * q)
    p_value = (1 + int(np.sum(z_sim <= z_obs))) / (n_sims + 1)
    return z_obs, float(p_value)


def rolling_exceptions(frame, window=BASEL_WINDOW):
    hits = (frame["loss"] > frame["var_99"]).astype(int)
    return hits.rolling(window).sum().dropna()


def basel_zones(frame):
    c = rolling_exceptions(frame)
    return {
        "max_250d": int(c.max()),
        "latest_250d": int(c.iloc[-1]),
        "pct_green": 100 * float((c <= 4).mean()),
        "pct_yellow": 100 * float(((c >= 5) & (c <= 9)).mean()),
        "pct_red": 100 * float((c >= 10).mean()),
    }


def es_overlay_scalar(frame, alpha=A975):
    """Smallest multiplier that gets Z2 back to 0. Fitted on the same data, so only a rough buffer."""
    loss, var, es = (frame[c].to_numpy() for c in ("loss", "var_975", "es_975"))
    for k in np.arange(100, 301) / 100:
        if 1 - np.sum(loss * (loss > k * var) / (k * es)) / (loss.size * (1 - alpha)) >= 0:
            return float(k)
    raise ValueError("No overlay scalar below 3.0 restores calibration.")


def run_backtests(frame, sampler, seed=42):
    hits = (frame["loss"] > frame["var_99"]).to_numpy()
    lr_uc, p_uc = kupiec_pof(hits)
    z2, p_z2 = acerbi_szekely_z2(
        frame["loss"].to_numpy(), frame["var_975"].to_numpy(), frame["es_975"].to_numpy(),
        sampler, seed=seed,
    )
    return {
        "n_obs": int(hits.size),
        "exceptions_99": int(hits.sum()),
        "expected_99": 0.01 * hits.size,
        "rate_99_pct": 100 * float(hits.mean()),
        "rate_975_pct": 100 * float((frame["loss"] > frame["var_975"]).mean()),
        "lr_uc": lr_uc, "p_uc": p_uc,
        **christoffersen(hits),
        "z2": z2, "p_z2": p_z2,
        "mean_var_99_pct": 100 * float(frame["var_99"].mean()),
        "mean_es_975_pct": 100 * float(frame["es_975"].mean()),
        **basel_zones(frame),
    }
