"""Results in the 2008, 2020 and 2022 windows."""

import numpy as np
import pandas as pd
from scipy import stats

REGIMES = {
    "2008 GFC": ("2008-09-01", "2009-03-31"),
    "2020 COVID": ("2020-02-19", "2020-04-30"),
    "2022 Rate Shock": ("2022-01-03", "2022-10-31"),
}


def stress_summary(frame):
    rows = []
    for regime, (start, end) in REGIMES.items():
        s = frame.loc[start:end]
        if s.empty:
            raise ValueError(f"No out-of-sample data for {regime}.")
        worst = s["loss"].idxmax()
        tail = s[s["loss"] > s["var_975"]]
        rows.append({
            "regime": regime,
            "n_days": len(s),
            "exceptions_99": int((s["loss"] > s["var_99"]).sum()),
            "expected_99": 0.01 * len(s),
            "rate_99_pct": 100 * float((s["loss"] > s["var_99"]).mean()),
            "max_loss_pct": 100 * float(s.at[worst, "loss"]),
            "max_loss_date": worst.date().isoformat(),
            "var_99_that_day_pct": 100 * float(s.at[worst, "var_99"]),
            "max_loss_over_var": float(s.at[worst, "loss"] / s.at[worst, "var_99"]),
            "n_beyond_var_975": len(tail),
            # one-sided binomial: chance of at least this many if the model were right
            "p_beyond_var_975": float(stats.binom.sf(len(tail) - 1, len(s), 0.025)),
            # 0.0 when no day breached VaR97.5 (see n_beyond_var_975)
            "mean_es_shortfall_pct": 100 * float((tail["loss"] - tail["es_975"]).mean()) if len(tail) else 0.0,
        })
    return rows


def ghosting_summary(hs, fhs, days=250):
    rows = []
    for regime in ("2008 GFC", "2020 COVID"):
        end = pd.Timestamp(REGIMES[regime][1])
        idx = hs.index[hs.index > end][:days]
        h, f = hs.loc[idx], fhs.loc[idx]
        rows.append({
            "after": regime,
            "n_days": len(idx),
            "hs_mean_var_99_pct": 100 * float(h["var_99"].mean()),
            "fhs_mean_var_99_pct": 100 * float(f["var_99"].mean()),
            "hs_over_fhs": float(h["var_99"].mean() / f["var_99"].mean()),
            "hs_exceptions": int((h["loss"] > h["var_99"]).sum()),
            "fhs_exceptions": int((f["loss"] > f["var_99"]).sum()),
        })
    return rows


def correlation_by_regime(prices):
    px = prices[["SPY", "TLT"]].dropna()
    r = (px / px.shift(1) - 1).dropna()
    periods = {"Full sample": (None, None), **REGIMES}
    rows = []
    for name, (start, end) in periods.items():
        s = r.loc[start:end]
        port = 0.6 * s["SPY"] + 0.4 * s["TLT"]
        rows.append({
            "period": name,
            "corr_spy_tlt": float(np.corrcoef(s["SPY"], s["TLT"])[0, 1]),
            "spy_return_pct": 100 * float((1 + s["SPY"]).prod() - 1),
            "tlt_return_pct": 100 * float((1 + s["TLT"]).prod() - 1),
            "port_return_pct": 100 * float((1 + port).prod() - 1),
            "port_ann_vol_pct": 100 * float(port.std() * np.sqrt(252)),
        })
    return rows
