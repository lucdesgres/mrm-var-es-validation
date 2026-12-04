"""Charts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .backtests import rolling_exceptions
from .stress import REGIMES

DPI = 300
HS_C, FHS_C, LOSS_C = "red", "steelblue", "silver"
LINE = {"HS": HS_C, "Normal": "green", "Student-t": "orange", "FHS-GJR-GARCH": FHS_C}

def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def _title(asset):
    return {"SP500": "S&P 500", "Portfolio_60_40": "60/40 SPY/TLT"}.get(asset, asset)


def plot_exceedances(asset, results, out):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, sharey=True)
    for ax, (name, color) in zip(axes, (("HS", HS_C), ("FHS-GJR-GARCH", FHS_C))):
        f = results[name]
        hit = f["loss"] > f["var_99"]
        ax.vlines(f.index, 0, 100 * f["loss"].clip(lower=0), color=LOSS_C, lw=0.5, label="Daily loss")
        ax.plot(f.index, 100 * f["var_99"], color=color, lw=1.1, label="99% VaR")
        ax.scatter(f.index[hit], 100 * f["loss"][hit], s=13, color="black", marker="x",
                   lw=0.8, zorder=3, label=f"Exception (n={int(hit.sum())})")
        ax.set_title(f"{name}", loc="left")
        ax.set_ylabel("Loss (%)")
        ax.legend(loc="upper left", ncol=3)
    top = max(100 * results[n][["loss", "var_99"]].to_numpy().max() for n in ("HS", "FHS-GJR-GARCH"))
    axes[0].set_ylim(0, 1.15 * top)  # shared axis: set once, after both panels
    fig.suptitle(f"{_title(asset)}: out-of-sample losses vs 99% VaR")
    fig.tight_layout()
    _save(fig, out / f"exceedances_{asset}.png")


def plot_rolling_violations(asset, results, out):
    counts = {name: rolling_exceptions(f) for name, f in results.items()}
    top = max(12, int(max(c.max() for c in counts.values())) + 2)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for lo, hi, color, label in ((0, 4.5, "green", "Green"), (4.5, 9.5, "yellow", "Yellow"),
                                 (9.5, top, "red", "Red")):
        ax.axhspan(lo, hi, color=color, alpha=0.13, lw=0)
        ax.text(1.005, (lo + hi) / 2, label, transform=ax.get_yaxis_transform(), va="center")
    for name, c in counts.items():
        ax.step(c.index, c, where="post", color=LINE[name], lw=1.1, label=name)
    ax.axhline(2.5, color="black", lw=0.8, ls=":", label="Expected (2.5)")
    ax.set_ylim(0, top)
    ax.set_ylabel("Exceptions in trailing 250 days")
    ax.set_title(f"{_title(asset)}: Basel traffic-light monitoring (99% VaR)")
    ax.legend(loc="upper right", ncol=5, fontsize=8)
    _save(fig, out / f"rolling_violations_{asset}.png")


def plot_garch_qq(asset, fhs, out):
    z = np.sort(fhs["oos_std_resid"].to_numpy())
    p = (np.arange(1, z.size + 1) - 0.5) / z.size
    nu = float(fhs["nu"].median())
    refs = (("Normal", stats.norm.ppf(p)),
            (f"Student-t (median nu = {nu:.1f}, unit variance)",
             stats.t.ppf(p, nu) * np.sqrt((nu - 2) / nu)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    lim = [min(z[0], min(q[0] for _, q in refs)) - 0.3, max(z[-1], max(q[-1] for _, q in refs)) + 0.3]
    for ax, (label, q) in zip(axes, refs):
        ax.scatter(q, z, s=6, color=FHS_C, alpha=0.6)
        ax.plot(lim, lim, color="black", lw=0.8)
        ax.set(xlim=lim, ylim=lim, title=label, xlabel="Theoretical quantile")
    axes[0].set_ylabel("Empirical quantile (loss positive)")
    fig.suptitle(f"{_title(asset)}: out-of-sample GJR-GARCH standardised residuals")
    fig.tight_layout()
    _save(fig, out / f"garch_qq_{asset}.png")


def plot_stress_regimes(asset, results, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, (regime, (start, end)) in zip(axes, REGIMES.items()):
        base = results["HS"].loc[start:end]
        ax.bar(base.index, 100 * base["loss"], color=LOSS_C, width=1.0, label="Daily loss (gain < 0)")
        for name in ("HS", "FHS-GJR-GARCH"):
            f = results[name].loc[start:end]
            hit = f["loss"] > f["var_99"]
            ax.plot(f.index, 100 * f["var_99"], color=LINE[name], lw=1.3, label=f"{name} 99% VaR")
            ax.scatter(f.index[hit], 100 * f["loss"][hit], s=28 if name == "HS" else 16,
                       facecolors="none" if name == "HS" else LINE[name],
                       edgecolors=LINE[name], zorder=3, label=f"{name} exception")
        ax.set_title(regime)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=max(1, len(base) // 60)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[0].set_ylabel("Loss (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5)
    fig.suptitle(f"{_title(asset)}: stress regimes")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, out / f"stress_regimes_{asset}.png")
