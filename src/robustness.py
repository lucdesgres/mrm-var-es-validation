"""Checks on the weak spots: other settings, the buffer on unseen data, and the 2020 spike."""
import numpy as np
import pandas as pd
from scipy import stats

from .backtests import acerbi_szekely_z2, christoffersen, es_overlay_scalar, kupiec_pof
from .models import FHSGJRGARCH, BaseRiskModel, empirical_risk

SETTINGS = [(250, 21), (500, 5), (500, 21), (500, 63), (750, 21), (1000, 21)]


def settings_check(series, seed=42):
    """FHS with other window lengths and refit frequencies, all scored on the same days."""
    start = series.index[max(w for w, _ in SETTINGS)]
    rows = []
    for window, refit in SETTINGS:
        model = FHSGJRGARCH(window, refit=refit)
        full = model.forecast(series)
        offset = full.index.get_loc(start)
        f = full.loc[start:]
        hits = (f["loss"] > f["var_99"]).to_numpy()
        sampler = lambda day, u: model.tail_sampler_(day + offset, u)
        z2, p_z2 = acerbi_szekely_z2(f["loss"], f["var_975"], f["es_975"], sampler, seed=seed)
        rows.append({"window": window, "refit_days": refit, "n_obs": len(f),
                     "exceptions_99": int(hits.sum()), "expected_99": 0.01 * len(f),
                     "p_uc": kupiec_pof(hits)[1], "p_cc": christoffersen(hits)["p_cc"],
                     "z2": z2, "p_z2": p_z2, "max_var_99_pct": 100 * float(f["var_99"].max()),
                     "fallbacks": model.diagnostics_["fallbacks"]})
    return rows


def overlay_holdout(frame, sampler, seed=42):
    """Pick the buffer on the first half of the test days, then judge it on the second half."""
    half = len(frame) // 2
    first, second = frame.iloc[:half], frame.iloc[half:]
    k = es_overlay_scalar(first)
    out = {"calibration_end": first.index[-1].date().isoformat(), "k_first_half": k}
    for label, mult in (("raw", 1.0), ("buffered", k)):
        z2, p = acerbi_szekely_z2(second["loss"], mult * second["var_975"], mult * second["es_975"],
                                  lambda day, u: mult * sampler(day + half, u), seed=seed)
        hits = (second["loss"] > mult * second["var_99"]).to_numpy()
        cc = christoffersen(hits)
        out[f"exceptions_{label}"] = int(hits.sum())
        out["expected"] = 0.01 * len(second)
        out[f"p_uc_{label}"] = kupiec_pof(hits)[1]
        out[f"p_ind_{label}"] = cc["p_ind"]
        out[f"p_cc_{label}"] = cc["p_cc"]
        out[f"z2_second_half_{label}"] = z2
        out[f"p_second_half_{label}"] = p
    return out


def peak_breakdown(frame):
    """Split the largest 99% VaR into its mean, volatility and residual-quantile parts."""
    day = frame["var_99"].idxmax()
    row = frame.loc[day]
    mean_part = -row["cond_mean"]
    return {"date": day.date().isoformat(), "var_99_pct": 100 * float(row["var_99"]),
            "from_mean_pct": 100 * float(mean_part), "cond_vol_pct": 100 * float(row["cond_vol"]),
            "residual_quantile": float((row["var_99"] - mean_part) / row["cond_vol"])}


def ljung_box_p(x, lags=10):
    """p-value for autocorrelation up to `lags` (small means volatility structure is left over)."""
    x = np.asarray(x) - np.mean(x)
    n = len(x)
    rho = np.array([np.dot(x[k:], x[:-k]) / np.dot(x, x) for k in range(1, lags + 1)])
    q = n * (n + 2) * np.sum(rho**2 / (n - np.arange(1, lags + 1)))
    return float(stats.chi2.sf(q, lags))


class EWMAFHS(BaseRiskModel):
    """Simpler benchmark: filtered historical simulation with a fixed 0.94 EWMA volatility."""

    name = "EWMA-FHS"

    def _forecast(self, r):
        losses, w = -r, self.window
        s2 = np.empty(len(r))
        s2[0] = r[:w].var()
        for t in range(1, len(r)):
            s2[t] = 0.94 * s2[t - 1] + 0.06 * r[t - 1] ** 2
        z = losses / np.sqrt(s2)
        n = len(r) - w
        v99, v975, es = np.empty(n), np.empty(n), np.empty(n)
        tails = []
        for i in range(n):
            q99, q975, mean_tail, tail = empirical_risk(z[i:i + w])
            vol = np.sqrt(s2[i + w])
            v99[i], v975[i], es[i] = vol * q99, vol * q975, vol * mean_tail
            tails.append(vol * tail)
        self.tail_sampler_ = lambda d, u: tails[d][(u * tails[d].size).astype(int)]
        return {"var_99": v99, "var_975": v975, "es_975": es}


def current_status(frame, sampler, days=1000, seed=42):
    """The quarterly monitoring tests, run on the latest `days` test days."""
    f = frame.iloc[-days:]
    offset = len(frame) - days
    hits = (f["loss"] > f["var_99"]).to_numpy()
    z2, p = acerbi_szekely_z2(f["loss"], f["var_975"], f["es_975"], lambda d, u: sampler(d + offset, u), seed=seed)
    return {"days": days, "exceptions_99": int(hits.sum()), "p_uc": kupiec_pof(hits)[1],
            "p_cc": christoffersen(hits)["p_cc"], "z2": z2, "p_z2": p}


def seed_range(frame, sampler, seeds=20):
    """How much the Z2 p-value moves with the simulation seed."""
    ps = [acerbi_szekely_z2(frame["loss"], frame["var_975"], frame["es_975"], sampler, seed=s)[1]
          for s in range(seeds)]
    return {"seeds": f"0-{seeds - 1}", "p_z2_min": min(ps), "p_z2_max": max(ps)}


def buffered_clustering(frame, k):
    """Independence and conditional coverage on the full sample with the buffer on 99% VaR."""
    cc = christoffersen((frame["loss"] > k * frame["var_99"]).to_numpy())
    return {"multiplier": k, "p_ind": cc["p_ind"], "p_cc": cc["p_cc"]}


def guard_check(series):
    """FHS in the 2008 window if the persistence limit is switched off."""
    rows = []
    for label, limit in (("with limit", 0.9999), ("no limit", np.inf)):
        model = FHSGJRGARCH(max_persistence=limit)
        f = model.forecast(series[:"2009-03-31"]).loc["2008-09-01":]
        rows.append({"guard": label, "n_days": len(f), "exceptions_99": int((f["loss"] > f["var_99"]).sum()),
                     "mean_var_99_pct": 100 * float(f["var_99"].mean())})
    return rows
