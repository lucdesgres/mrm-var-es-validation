# VaR and Expected Shortfall Model Validation

A follow-up to my [portfolio risk simulator](https://github.com/lucdesgres/portfolio-risk-simulator). There I backtested VaR on the same data I built it on. Here every forecast is out of sample, and I test four models, loosely following how a bank's model validation team works, on the S&P 500 and a 60/40 SPY/TLT portfolio (rebalanced daily).

## Key Results

Data runs from January 2006 to 3 December 2026, which gives 4,762 test days. A correct 99% VaR should be broken about 48 times.

| Asset | Model | Exceedances | Kupiec p | Christoffersen p | Z2 p |
|---|---|---|---|---|---|
| S&P 500 | Historical | 74 | <0.001 | <0.001 | <0.001 |
| S&P 500 | Normal | 128 | <0.001 | <0.001 | <0.001 |
| S&P 500 | Student-t | 143 | <0.001 | <0.001 | <0.001 |
| S&P 500 | FHS GJR-GARCH | 53 | 0.442 | 0.659 | 0.138 |
| 60/40 | Historical | 64 | 0.023 | <0.001 | <0.001 |
| 60/40 | Normal | 104 | <0.001 | <0.001 | <0.001 |
| 60/40 | Student-t | 87 | <0.001 | <0.001 | <0.001 |
| 60/40 | FHS GJR-GARCH | 61 | 0.062 | 0.005 | 0.041 |

- Filtered historical simulation (FHS) is the only one of the four I would approve, with conditions. For the 60/40 only for 12 months
- It passes on the S&P 500, though only just on the Expected Shortfall test in the second half of the sample (p = 0.053)
- On the 60/40 the exceedances cluster and the Expected Shortfall test narrowly fails. In the second half of the sample it fails all the tests
- A 1.05 multiplier helps the Expected Shortfall there but does not fix the clustering
- With a 250 day window FHS fails on both assets. The 60/40 results change with the window and refit frequency
- A simpler FHS with EWMA volatility passes the 60/40 Expected Shortfall test, so the GARCH model is not clearly better there (both fail the clustering test)
- It reacts very hard in a crash. S&P 500 99% VaR reached 25.0% on 17 March 2020
- Historical simulation stays high long after a crisis. In the year after the 2008 window its VaR was about twice the FHS one, with no exceedances
- In 2022 stocks and bonds fell together (correlation +0.02, against -0.30 over the whole sample) and the 60/40 lost 24% between January and October. FHS had no 99% exceedances there, so counting exceedances alone misses this

The full write-up is in [memo.pdf](memo.pdf) (source: [memo.tex](memo.tex)).

## Charts

![S&P 500 exceedances](outputs/figures/exceedances_SP500.png)
![60/40 rolling exceedances](outputs/figures/rolling_violations_Portfolio_60_40.png)
![S&P 500 stress periods](outputs/figures/stress_regimes_SP500.png)
![S&P 500 QQ plot](outputs/figures/garch_qq_SP500.png)

The same charts for both assets are in [outputs/figures](outputs/figures).

## Method Notes and Limitations

Each forecast uses a 500 day window ending the day before. Returns are simple returns and losses are positive. The models forecast 99% VaR, 97.5% VaR and 97.5% Expected Shortfall. Student-t degrees of freedom and the GARCH parameters are refit every 21 days.

On the S&P 500 the Student-t model does badly partly because its degrees of freedom often hit the lower limit of 2.1 (on the 60/40 this is rare and it still fails). I tried a second way of scaling it. It improves, but still fails.

This is not a full FRTB validation: no liquidity horizons, stressed calibration or P&L attribution. The 60/40 is modelled as one return series, so the model has no direct view of the correlation between stocks and bonds. The 1.05 multiplier is fitted on the same data it is judged on, and a multiplier chosen on data up to June 2017 (1.02) passes only the Expected Shortfall test afterwards, not the coverage or clustering tests. The S&P 500 series has no dividends. It's a personal project, and since I built and checked the models myself it isn't a truly independent validation.

## Tools and Methods

- Python (pandas, numpy, scipy, arch, matplotlib), data from yfinance
- Historical, Normal, Student-t and filtered historical simulation with AR(1)-GJR-GARCH(1,1)
- Kupiec, Christoffersen, Acerbi-Szekely Z2 and the Basel traffic light

## Project Structure

- data/market_data.csv holds the cached prices
- src/ has the data, models, backtests, stress periods and charts
- tests/ has checks of the test statistics, the GARCH recursion and look-ahead
- main.py runs everything
- outputs/tables and outputs/figures hold the results
- memo.pdf is the two page findings memo, built from memo.tex

## Reproducing This Project

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
python main.py --check-lookahead
python -m pytest tests
```

The last command checks that changing future prices doesn't change earlier forecasts. Compile memo.tex with pdflatex or Overleaf. `python main.py --refresh-data` downloads new prices, which changes the numbers.
