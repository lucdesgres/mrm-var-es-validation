import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

from src.backtests import acerbi_szekely_z2, christoffersen, kupiec_pof
from src.models import all_models, gjr_filter


def test_kupiec_by_hand():
    hits = np.zeros(1000, bool)
    hits[:20] = True
    by_hand = -2 * (980 * np.log(0.99) + 20 * np.log(0.01) - 980 * np.log(0.98) - 20 * np.log(0.02))
    assert np.isclose(kupiec_pof(hits)[0], by_hand)


def test_no_exceptions_does_not_crash():
    lr, p = kupiec_pof(np.zeros(250, bool))
    assert np.isclose(lr, -2 * 250 * np.log(0.99)) and 0 < p < 1
    assert christoffersen(np.zeros(250, bool))["lr_ind"] == 0


def test_clustering_is_detected():
    spread, bunched = np.zeros(1000, bool), np.zeros(1000, bool)
    spread[::100] = True
    bunched[500:510] = True
    assert christoffersen(bunched)["p_ind"] < 0.001 < christoffersen(spread)["p_ind"]


def test_z2_accepts_a_true_model_and_rejects_a_low_one():
    loss = np.random.default_rng(1).standard_normal(5000)
    var = np.full(5000, stats.norm.ppf(0.975))
    es = np.full(5000, stats.norm.pdf(var[0]) / 0.025)
    sampler = lambda day, u: stats.norm.ppf(0.975 + 0.025 * u)
    assert acerbi_szekely_z2(loss, var, es, sampler, n_sims=2000)[1] > 0.05
    assert acerbi_szekely_z2(1.3 * loss, var, es, sampler, n_sims=2000)[1] < 0.01


def test_garch_recursion_matches_arch():
    y = np.random.default_rng(2).standard_t(6, 500)
    res = arch_model(y, mean="AR", lags=1, vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False).fit(disp="off")
    eps, s2 = gjr_filter(y, res.params)
    assert np.allclose(eps, res.resid[1:])
    # the starting value differs slightly, so compare after it has died out
    assert np.allclose(np.sqrt(s2)[100:], res.conditional_volatility[101:], rtol=1e-3)


def test_forecasts_ignore_today_and_the_future():
    rng = np.random.default_rng(3)
    base = pd.Series(rng.standard_t(5, 700) * 0.01, index=pd.bdate_range("2010-01-01", periods=700))
    changed = base.copy()
    changed.iloc[600:] = rng.normal(0, 0.2, 100)
    for a, b in zip(all_models(), all_models()):
        cols = ["var_99", "var_975", "es_975"]
        assert np.array_equal(a.forecast(base)[cols].iloc[:101], b.forecast(changed)[cols].iloc[:101])
