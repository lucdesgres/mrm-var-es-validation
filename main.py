"""Run everything: python main.py"""

import argparse
import hashlib
import json
import logging
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from src import data, plotting, robustness, stress
from src.backtests import es_overlay_scalar, run_backtests
from src.models import StudentTVarCov, all_models

SEED = 42
ROOT = Path(__file__).resolve().parent
TABLES, FIGURES = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures"
log = logging.getLogger("main")


def to_markdown(df):
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.2e}" if 0 < abs(v) < 1e-3 else f"{v:.3f}"
        return str(v)

    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([head, sep, *body]) + "\n"


def write_table(rows, name):
    df = pd.DataFrame(rows)
    if df.isna().any().any():
        raise ValueError(f"NaN in table {name}:\n{df}")
    df.to_csv(TABLES / f"{name}.csv", index=False, float_format="%.8g")
    (TABLES / f"{name}.md").write_text(to_markdown(df))


def check_lookahead(returns, n_days=700, cut=600):
    """Scramble future returns and check that earlier forecasts don't change."""
    cols = ["var_99", "var_975", "es_975"]
    for asset, series in returns.items():
        base = series.iloc[:n_days]
        shocked = base.copy()
        shocked.iloc[cut:] = np.random.default_rng(SEED).normal(0, 0.2, len(base) - cut)
        for a, b in zip(all_models(), all_models()):
            fa, fb = a.forecast(base), b.forecast(shocked)
            n = cut - a.window + 1  # includes the forecast made FOR day `cut`
            if not np.array_equal(fa[cols].to_numpy()[:n], fb[cols].to_numpy()[:n]):
                raise AssertionError(f"Look-ahead detected: {a.name} on {asset}")
            if np.allclose(fa[cols].to_numpy()[n:], fb[cols].to_numpy()[n:]):
                raise AssertionError(f"Check has no power: {a.name} on {asset}")
            log.info("No look-ahead: %s / %s", asset, a.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--check-lookahead", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    np.random.seed(SEED)

    prices = data.load_prices(refresh=args.refresh_data)
    returns = data.build_returns(prices)
    if args.check_lookahead:
        check_lookahead(returns)
        return

    TABLES.mkdir(parents=True, exist_ok=True)
    backtest_rows, stress_rows, ghost_rows, diag_rows = [], [], [], []
    sens_rows, fhs_rows = [], []
    setting_rows, holdout_rows, peak_rows = [], [], []
    extra_rows, bench_rows, status_rows, buffer_rows, guard_rows = [], [], [], [], []
    seed_rows = []
    for asset, series in returns.items():
        results = {}
        for model in all_models():
            log.info("%s: %s", asset, model.name)
            frame = model.forecast(series)
            if frame.isna().any().any() or not np.isfinite(frame.to_numpy()).all():
                raise ValueError(f"Non-finite forecasts: {model.name} on {asset}")
            results[model.name] = frame
            key = {"asset": asset, "model": model.name}
            backtest_rows.append({**key, **run_backtests(frame, model.tail_sampler_, seed=SEED)})
            stress_rows.extend({**key, **row} for row in stress.stress_summary(frame))
            if model.diagnostics_:
                diag_rows.append({**key, **{k: model.diagnostics_.get(k, 0) for k in
                                            ("refits", "fallbacks", "median_nu", "pct_days_nu_at_floor")}})
            if model.name == "FHS-GJR-GARCH":
                holdout_rows.append({"asset": asset, **robustness.overlay_holdout(frame, model.tail_sampler_, SEED)})
                peak_rows.append({"asset": asset, **robustness.peak_breakdown(frame)})
                status_rows.extend({"asset": asset, **robustness.current_status(frame, model.tail_sampler_, d, SEED)}
                                   for d in (500, 750, 1000))
                seed_rows.append({"asset": asset, **robustness.seed_range(frame, model.tail_sampler_)})
                buffer_rows.append({"asset": asset, **robustness.buffered_clustering(frame, 1.05)})
                extra_rows.append({"asset": asset, "ljung_box10_sq_resid_p":
                                   robustness.ljung_box_p(frame["oos_std_resid"] ** 2)})
                v = frame["var_99"]
                fhs_rows.append({
                    "asset": asset,
                    "median_var_99_pct": 100 * float(v.median()),
                    "max_var_99_pct": 100 * float(v.max()),
                    "max_var_date": v.idxmax().date().isoformat(),
                    "p99_abs_daily_change_pp": 100 * float(v.diff().abs().quantile(0.99)),
                    "latest_var_99_pct": 100 * float(v.iloc[-1]),
                    "es_overlay_scalar": es_overlay_scalar(frame),
                    "fallback_dates": " ".join(series.index[i].date().isoformat()
                                               for i in model.fallback_positions_) or "none",
                })
        setting_rows.extend({"asset": asset, **row} for row in robustness.settings_check(series, SEED))
        bench = robustness.EWMAFHS()
        res = run_backtests(bench.forecast(series), bench.tail_sampler_, seed=SEED)
        bench_rows.append({"asset": asset, **{k: res[k] for k in
                           ("exceptions_99", "p_uc", "p_ind", "p_cc", "z2", "p_z2", "max_250d", "mean_var_99_pct")}})
        guard_rows.extend({"asset": asset, **row} for row in robustness.guard_check(series))
        sens = StudentTVarCov(scale="mle")
        res = run_backtests(sens.forecast(series), sens.tail_sampler_, seed=SEED)
        sens_rows.append({"asset": asset, **{k: res[k] for k in
                          ("exceptions_99", "rate_99_pct", "p_uc", "p_cc", "z2", "p_z2", "mean_var_99_pct")}})
        ghost_rows.extend({"asset": asset, **row}
                          for row in stress.ghosting_summary(results["HS"], results["FHS-GJR-GARCH"]))
        pd.concat(results, names=["model", "date"])[["loss", "var_99", "var_975", "es_975"]].to_csv(
            TABLES / f"forecasts_{asset}.csv", float_format="%.8g")
        plotting.plot_exceedances(asset, results, FIGURES)
        plotting.plot_rolling_violations(asset, results, FIGURES)
        plotting.plot_garch_qq(asset, results["FHS-GJR-GARCH"], FIGURES)
        plotting.plot_stress_regimes(asset, results, FIGURES)

    write_table(backtest_rows, "backtest_summary")
    write_table(stress_rows, "stress_summary")
    write_table(ghost_rows, "hs_ghosting")
    write_table(stress.correlation_by_regime(prices), "correlation_by_regime")
    write_table(diag_rows, "model_diagnostics")
    write_table(sens_rows, "student_t_sensitivity")
    write_table(fhs_rows, "fhs_capital_profile")
    write_table(setting_rows, "fhs_settings_check")
    write_table(holdout_rows, "overlay_holdout")
    write_table(peak_rows, "fhs_peak_breakdown")
    write_table(extra_rows, "fhs_residual_check")
    write_table(bench_rows, "ewma_benchmark")
    write_table(status_rows, "fhs_current_status")
    write_table(buffer_rows, "buffer_clustering")
    write_table(guard_rows, "fhs_guard_check_2008")
    write_table(seed_rows, "fhs_z2_seed_range")
    first = next(iter(returns.values()))
    (TABLES / "run_info.json").write_text(json.dumps({
        "first_price_date": prices.index[0].date().isoformat(),
        "last_price_date": prices.index[-1].date().isoformat(),
        "first_oos_date_sp500": first.index[500].date().isoformat(),
        "market_data_sha256": hashlib.sha256(data.CACHE.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "seed": SEED,
    }, indent=2) + "\n")
    log.info("Done: %s", TABLES)


if __name__ == "__main__":
    main()
