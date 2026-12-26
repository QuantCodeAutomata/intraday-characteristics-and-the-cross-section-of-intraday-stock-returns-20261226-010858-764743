# Results

Replication of Fred Liu and Lars Stentoft, "Intraday Characteristics and the Cross-Section of
Intraday Stock Returns" (December 9, 2026).

## Summary

**The paper's magnitudes are not reproduced.** The run uses the 50 most traded stocks on three days
per month instead of about 2,099 stocks on every day. In this sample:

- **Characteristics.** Short-term reversal and quoted-depth signals predict the next five-minute
  return with the paper's signs, but with about a third of the paper's size. 38 of 174 sorts pass the
  Bonferroni threshold, against 138 in the paper.
- **Models.** Out-of-sample R2 is close to zero or negative for every model. Forecast-sorted
  portfolios still earn 4.7 to 22.4% per month before costs, against 43.9 to 92.1%.
- **Net returns.** GBT earns 4.8% per month after the effective spread, against 24.7%. The random
  forest and all five networks lose money, against gains of 20 to 28% in the paper. The paper's main
  finding, that nonlinear models beat linear ones after costs, does not hold here.
- **Part of the cause is identified.** The characteristic returns come mostly from stocks with wide
  spreads, which the 50-stock universe leaves out, and several statistics move toward the paper as
  the universe grows. For the models a large part of the gap remains without an identified cause.

## Configuration

| Item | Paper | Executed |
|---|---|---|
| Test months | January 2005 to December 2025 (252) | the same |
| Training data from | December 2003 | the same |
| Trading days | 5,238 | 756 (three consecutive full days per month) |
| Stocks per day | 2,099 on average | 50 with the largest dollar volume |
| Stock-intervals tested | | 2,836,090 |
| Re-estimation of the models | monthly | every 12 months |
| Parameter search | each horizon and target | five-minute transaction return only, then reused |
| Network seeds | 10 | 1 |
| Random forest trees | 300 | 100 |
| Horizons | 5, 10, 15, 20, 25, 30 minutes | 5, 15, 30 minutes |
| Observations in the SHAP averages | all | every tenth cross-section |

Training windows, parameter grids, lags and thresholds are the paper's; interpretations and
substitutes are listed under "Deviations from the paper". The data are trades and NBBO quotes from the Massive REST API.

**Reading the tables.** Returns and coefficients are in percent per month, R2 in percent, and t is the
Newey-West statistic. A value is *reproduced* within 10% of the paper's with the same sign, *not
reproduced* if the sign differs or the difference exceeds 50%, and *partially reproduced* ("partially")
in between. Tallies are given as reproduced / partially / not reproduced.

**Sharpe ratios.** A month is observed through three days and scaled to 21, which adds noise to monthly
returns and lowers the monthly Sharpe ratio (SR). "SR, daily" is annualized from the sampled days and
does not have this problem; the paper reports only the monthly version.

## Experiment 1: Quintile long-short portfolio sorts on 174 intraday characteristics (five-minute horizon)

Stocks are sorted into quintiles on one characteristic every five minutes. The table reports Q5 minus
Q1 with six-factor alphas (Table 1, Figure 2, Table IA3).

| Statistic | Replication | Paper | Verdict |
|---|---:|---:|---|
| significant at 5% | 84.00 | 154.00 | partially |
| beyond Bonferroni | 38.00 | 138.00 | not reproduced |
| \|t\| > 10 | 10.00 | 52.00 | not reproduced |
| alphas beyond Bonferroni | 39.00 | 141.00 | not reproduced |
| largest \|alpha - mean\| (pp) | 1.21 | 0.80 | not reproduced |
| correlation of returns across signals | 0.81 |  |  |
| share of same signs, paper signals beyond Bonferroni | 0.69 |  |  |
| signals tested | 174.00 | 174.00 | reproduced |

| Signal | Return | t | Alpha | t (alpha) | SR | SR, daily | Paper return | Paper t | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| lagRet1 | -19.18 | -14.31 | -18.81 | -14.00 | -3.39 | -11.09 | -53.53 | -18.30 | not reproduced |
| lagCumRet2 | -16.83 | -13.26 | -16.77 | -12.75 | -3.04 | -9.21 | -45.48 | -20.90 | not reproduced |
| DepthImb_Sh_50p | 8.14 | 12.50 | 7.58 | 11.70 | 2.81 | 7.49 | 21.56 | 26.70 | not reproduced |
| DepthImb_Sh_Total | 8.16 | 12.73 | 7.59 | 11.84 | 2.83 | 7.50 | 21.32 | 28.10 | not reproduced |
| OrdImb_BVC | -13.21 | -12.18 | -12.56 | -13.25 | -3.14 | -10.44 | -13.27 | -10.80 | reproduced |
| Sec_BowleySkew | -7.10 | -9.17 | -6.81 | -8.63 | -2.15 | -6.38 | -20.65 | -17.30 | not reproduced |
| OrdImb_Num_Odd | -3.32 | -2.56 | -4.01 | -3.34 | -0.79 | -2.56 | -15.94 | -14.50 | not reproduced |
| Lambda_Buy | -2.38 | -3.33 | -1.98 | -2.55 | -0.76 | -2.19 | 8.13 | 16.50 | not reproduced |
| Turnover_Total | 0.93 | 0.80 | 1.23 | 1.22 | 0.18 | -0.34 | 5.92 | 11.00 | not reproduced |
| yday_Ret | 0.30 | 0.27 | 0.51 | 0.47 | 0.06 | 0.30 | 3.28 | 11.20 | not reproduced |

Long-short returns of all 174 signals: 12 / 35 / 127.

- Reversal (`lagRet1`, `lagCumRet2`) and depth imbalance have the paper's signs and are highly
  significant, at 36 to 38% of the paper's size. `OrdImb_BVC` matches the paper.
- `Lambda_Buy` has the opposite sign. `Turnover_Total` and `yday_Ret` are not significant.
- Factor alphas stay close to raw returns, with a largest difference of 1.21 points against 0.80.

**Causes checked.** The sorts were repeated in June 2006, 2010, 2014 and 2018 for larger universes:

| Statistic | Top 50 | Top 200 | Top 500 | Top 1000 | Paper |
|---|---:|---:|---:|---:|---:|
| stocks per interval | 49.65 | 187.21 | 386.16 | 533.45 |  |
| mean \|return\| over signals | 4.21 | 3.73 | 3.83 | 4.23 | 5.17 |
| slope of returns on the paper's returns | 0.45 | 0.58 | 0.59 | 0.68 | 1.00 |
| correlation with the paper's returns | 0.70 | 0.86 | 0.86 | 0.89 | 1.00 |
| signals with the paper's sign (%), paper's \|t\| beyond Bonferroni | 59.85 | 77.37 | 78.83 | 81.75 | 100.00 |
| long-short return lagRet1 | -27.61 | -28.82 | -27.57 | -31.83 | -53.53 |
| long-short return lagCumRet2 | -30.30 | -30.22 | -30.04 | -32.91 | -45.48 |
| long-short return DepthImb_Sh_Total | 5.25 | 12.46 | 14.24 | 18.41 | 21.32 |
| long-short return OrdImb_BVC | -13.58 | -16.66 | -15.01 | -14.13 | -13.27 |
| long-short return Sec_BowleySkew | -8.35 | -11.92 | -12.80 | -13.93 | -20.65 |
| long-short return Turnover_Total | 0.38 | 1.95 | 2.62 | 3.89 | 5.92 |
| long-short return EffectiveSpread | -1.20 | 0.44 | 1.73 | 0.76 | 3.30 |
| long-short return Impact_HL | -0.46 | -3.71 | -2.08 | 1.35 | 2.48 |
| long-short return Lambda_Buy | -2.07 | -1.07 | 1.10 | 3.60 | 8.13 |
| long-short return Size | 0.09 | -1.16 | -0.20 | -3.79 | -4.33 |

Agreement with the paper improves with the number of stocks: the slope on the paper's returns rises from
0.45 to 0.68 and the correlation from 0.70 to 0.89. `lagRet1` moves little (-27.6 to -31.8), so adding
stocks up to the largest 1,000 does not close its gap. Splitting those 1,000 stocks by effective spread
shows where the effect sits:

| Statistic | Narrow spreads | Middle | Wide spreads | Paper |
|---|---:|---:|---:|---:|
| stocks per interval | 178.15 | 177.80 | 177.49 |  |
| mean \|return\| over signals | 2.42 | 3.58 | 7.99 | 5.17 |
| slope of returns on the paper's returns | 0.28 | 0.46 | 1.25 | 1.00 |
| correlation with the paper's returns | 0.71 | 0.74 | 0.89 | 1.00 |
| signals with the paper's sign (%), paper's \|t\| beyond Bonferroni | 60.58 | 74.45 | 75.18 | 100.00 |
| long-short return lagRet1 | -13.66 | -18.55 | -62.24 | -53.53 |
| long-short return lagCumRet2 | -13.61 | -21.99 | -63.07 | -45.48 |
| long-short return DepthImb_Sh_Total | 11.06 | 18.98 | 25.34 | 21.32 |
| long-short return OrdImb_BVC | -8.66 | -7.58 | -23.34 | -13.27 |
| long-short return Sec_BowleySkew | -4.52 | -6.37 | -30.81 | -20.65 |
| long-short return Turnover_Total | 0.19 | 1.27 | 8.81 | 5.92 |
| long-short return EffectiveSpread | -0.26 | 0.33 | -0.57 | 3.30 |
| long-short return Impact_HL | -0.11 | -0.68 | -4.42 | 2.48 |
| long-short return Lambda_Buy | -0.39 | 1.77 | 5.00 | 8.13 |
| long-short return Size | -0.49 | 0.08 | -3.71 | -4.33 |

In the widest-spread tercile `lagRet1` returns -62.2, beyond the paper's -53.5, against -13.7 in the
narrowest. The 50 largest stocks trade at narrow spreads. The universe therefore explains part of the
smaller returns; the paper's full universe was not run.

The number of sampled days explains part of the low counts. With one, two and three days per month, 23,
35 and 38 sorts pass Bonferroni, but the median |t| does not rise (1.74, 1.63, 1.81; paper 7.55).

Files: `exp1_all_signals.csv`, `exp1_table1_top5.csv`, `exp1_counts.csv`, `exp1_figure2.png`,
`universe_size_sorts.csv`, `universe_size_spread_terciles.csv`, `days_per_month.csv`.

## Experiment 2: Fama-MacBeth regressions of raw and cost-adjusted five-minute returns on 174 intraday characteristics

The next five-minute return is regressed on one ranked characteristic at a time, with and without ten
controls, before and after the effective spread (Tables 2, 3 and IA4).

| Statistic | Replication | Paper | Verdict |
|---|---:|---:|---|
| raw beyond Bonferroni | 49.00 | 127.00 | not reproduced |
| raw_controls beyond Bonferroni | 35.00 | 136.00 | not reproduced |
| raw_controls \|t\| > 10 | 4.00 | 88.00 | not reproduced |
| raw mean adjusted R2 (%) | 1.68 | 0.46 | not reproduced |
| raw_controls mean adjusted R2 (%) | 11.33 | 3.12 | not reproduced |
| significant sign flips with controls | 4.00 | 19.00 | not reproduced |
| net_controls beyond Bonferroni | 32.00 | 137.00 | not reproduced |
| beyond Bonferroni raw and net | 30.00 | 125.00 | not reproduced |
| median compression ratio | 0.88 | 0.71 | partially |
| compression ratio, first quartile | 0.82 | 0.48 | not reproduced |
| compression ratio, third quartile | 0.95 | 0.81 | partially |
| correlation of raw coefficients with the paper's | 0.80 |  |  |
| correlation of raw_controls coefficients with the paper's | 0.50 |  |  |
| correlation of net coefficients with the paper's | 0.74 |  |  |
| correlation of net_controls coefficients with the paper's | 0.46 |  |  |
| the same for raw_controls, unidentified coefficients included | 0.03 |  |  |
| the same for net_controls, unidentified coefficients included | 0.00 |  |  |
| signals not identified with controls | 4.00 |  |  |

Raw returns:

| Signal | No controls | t | Paper | Verdict | Controls | t  | Paper  | Verdict  |
|---|---:|---:|---:|---|---:|---:|---:|---|
| lagRet1 | -21.98 | -18.99 | -60.54 | not reproduced | -27.83 | -22.16 | -71.36 | not reproduced |
| DepthImb_Sh_Total | 10.24 | 15.41 | 25.28 | not reproduced | 10.01 | 15.68 | 23.94 | not reproduced |
| OrdImb_Sh_Total | -7.48 | -10.61 | -9.89 | partially | 0.31 | 0.44 | 12.63 | not reproduced |
| Sec_MaxRetTop5 | -4.44 | -3.44 | -3.79 | partially | 0.91 | 0.40 | 46.10 | not reproduced |
| OrdImb_BVC | -14.97 | -18.42 | -15.18 | reproduced | -8.31 | -9.21 | 14.93 | not reproduced |
| Sec_BowleySkew | -8.44 | -12.01 | -25.76 | not reproduced | 4.04 | 5.03 | 11.47 | not reproduced |
| OrdImb_Num_Odd_RetailQMid | -1.42 | -1.40 | -9.46 | not reproduced | -0.81 | -0.85 | -11.30 | not reproduced |
| OrdImb_Sh_OFF | 1.44 | 2.13 | 4.69 | not reproduced | 7.33 | 8.50 | 7.95 | reproduced |

Cost-adjusted returns (compression is the cost-adjusted over the raw coefficient, both with controls):

| Signal | No controls | t | Paper | Verdict | Controls | t  | Paper  | Verdict  | Compression |
|---|---:|---:|---:|---|---:|---:|---:|---|---:|
| lagRet1 | -15.21 | -14.34 | -24.08 | partially | -20.02 | -17.43 | -30.12 | partially | 0.72 |
| DepthImb_Sh_Total | 8.80 | 14.51 | 19.20 | not reproduced | 8.50 | 14.62 | 18.35 | not reproduced | 0.85 |
| OrdImb_Sh_Total | -5.58 | -8.71 | -2.00 | not reproduced | -0.45 | -0.69 | 6.66 | not reproduced |  |
| Sec_MaxRetTop5 | -3.40 | -2.99 | -0.70 | not reproduced | 0.68 | 0.32 | 16.38 | not reproduced |  |
| OrdImb_BVC | -12.25 | -16.65 | -7.60 | not reproduced | -8.05 | -9.78 | 2.91 | not reproduced | 0.97 |
| Sec_BowleySkew | -5.74 | -8.99 | -10.49 | partially | 2.57 | 3.53 | 3.37 | partially | 0.64 |
| OrdImb_Num_Odd_RetailQMid | -0.32 | -0.34 | -1.25 | not reproduced | 0.17 | 0.19 | -2.09 | not reproduced |  |
| OrdImb_Sh_OFF | 1.45 | 2.33 | 6.70 | not reproduced | 6.56 | 8.32 | 9.04 | partially | 0.90 |

Coefficients of all signals: raw returns without controls 7 / 47 / 120; with controls 7 / 22 / 145; cost-adjusted returns without controls 6 / 39 / 129; with controls 7 / 39 / 128.

- `lagRet1` and `DepthImb_Sh_Total` keep their sign and significance with controls and after costs, as
  in the paper, at less than half of the paper's size on raw returns.
- The paper's sign changes with controls for `OrdImb_Sh_Total` and `Sec_MaxRetTop5` appear in sign only,
  with insignificant coefficients. `OrdImb_BVC` stays negative instead of turning positive.
- Costs remove less of the predictability than in the paper (median compression 0.88 against 0.71).

**Cause checked.** The regressions were repeated on the four months of the universe check:

| Statistic | Top 50 | Top 200 | Top 500 | Top 1000 | Paper |
|---|---:|---:|---:|---:|---:|
| raw beyond Bonferroni | 5.00 | 23.00 | 22.00 | 22.00 | 127.00 |
| raw_controls beyond Bonferroni | 1.00 | 9.00 | 10.00 | 15.00 | 136.00 |
| raw_controls \|t\| > 10 | 0.00 | 0.00 | 0.00 | 0.00 | 88.00 |
| raw mean adjusted R2 (%) | 1.40 | 1.14 | 0.92 | 0.75 | 0.46 |
| raw_controls mean adjusted R2 (%) | 10.50 | 7.46 | 6.00 | 4.69 | 3.12 |
| significant sign flips with controls | 0.00 | 0.00 | 0.00 | 0.00 | 19.00 |
| net_controls beyond Bonferroni | 1.00 | 7.00 | 7.00 | 10.00 | 137.00 |
| beyond Bonferroni raw and net | 1.00 | 7.00 | 6.00 | 10.00 | 125.00 |
| median compression ratio | 0.90 | 0.81 | 0.77 | 0.74 | 0.71 |
| compression ratio, first quartile | 0.84 | 0.78 | 0.73 | 0.63 | 0.48 |
| compression ratio, third quartile | 0.96 | 0.88 | 0.84 | 0.80 | 0.81 |
| correlation of raw coefficients with the paper's | 0.72 | 0.86 | 0.87 | 0.89 |  |
| correlation of raw_controls coefficients with the paper's | 0.35 | 0.63 | 0.47 | 0.53 |  |
| correlation of net coefficients with the paper's | 0.60 | 0.77 | 0.79 | 0.82 |  |
| correlation of net_controls coefficients with the paper's | 0.29 | 0.51 | 0.30 | 0.36 |  |
| signals not identified with controls | 4.00 | 4.00 | 3.00 | 3.00 |  |
| raw coefficient lagRet1 | -31.44 | -31.79 | -31.58 | -35.82 | -60.54 |
| raw coefficient DepthImb_Sh_Total | 10.76 | 15.58 | 17.15 | 21.13 | 25.28 |
| raw coefficient OrdImb_Sh_Total | -11.86 | -10.69 | -10.05 | -8.23 | -9.89 |
| raw coefficient OrdImb_BVC | -17.09 | -18.01 | -15.88 | -15.32 | -15.18 |
| raw coefficient Sec_MaxRetTop5 | -4.69 | -3.46 | -2.98 | -3.53 | -3.79 |
| raw_controls coefficient lagRet1 | -35.53 | -38.01 | -39.31 | -43.58 | -71.36 |
| raw_controls coefficient DepthImb_Sh_Total | 9.35 | 15.57 | 17.62 | 22.14 | 23.94 |
| raw_controls coefficient OrdImb_Sh_Total | 5.30 | 2.10 | 2.31 | 6.29 | 12.63 |
| raw_controls coefficient OrdImb_BVC | -7.14 | -5.89 | -2.52 | -0.64 | 14.93 |
| raw_controls coefficient Sec_MaxRetTop5 | 2.41 | 12.71 | 10.62 | 15.22 | 46.10 |

R2, the compression ratios and the depth coefficient move toward the paper at every step from 50 to
1,000 stocks. The high R2 and the weak compression of the main run thus come at least partly from its
small, liquid universe. The `lagRet1` coefficients reach only about 60% of the paper's, and the counts
in this check are low because it covers twelve days.

Files: `exp2_all_signals.csv`, `exp2_table2_top5.csv`, `exp2_table3_top5.csv`, `exp2_counts.csv`,
`exp2_coefficients_*.png`, `universe_size_regressions.csv`.

## Experiment 3: Out-of-sample machine learning forecasts at 5 to 30 minutes: accuracy, quintile sorts, cost-aware sign strategy and six-factor alphas

Thirteen models and three median ensembles are trained on twelve months and tested on the following
months (Tables 4, 5, 6 and 12, Figure 5). H-L is the gross return of the forecast-sorted quintiles. L+S
is the net return of the strategy that trades only when the forecast exceeds the spread. DM compares
squared errors with LMED; positive values favor the model. The paper's DM values are not tabulated here.

Five minutes:

| Model | R2 | Paper | Verdict | DM t | H-L | t | Paper  | Verdict  | Short | Long | L+S | t  | SR | Paper   | Verdict   |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| AR1 | 0.02 | 0.12 | not reproduced | 0.85 | 19.30 | 14.31 | 53.60 | not reproduced | 2.02 | 1.47 | 3.49 | 2.74 | 0.63 | -0.30 | not reproduced |
| LS | -0.22 | -0.06 | not reproduced | -6.22 | 18.52 | 16.01 | 56.30 | not reproduced | -1.35 | -2.42 | -3.77 | -3.84 | -0.89 | -3.60 | reproduced |
| RID | -0.18 | -0.06 | not reproduced | -6.21 | 18.69 | 15.95 | 57.60 | not reproduced | -1.08 | -2.04 | -3.12 | -3.37 | -0.74 | -2.40 | partially |
| LAS | -0.00 | 0.11 | not reproduced | -2.55 | 17.98 | 12.10 | 62.00 | not reproduced | 2.05 | 1.58 | 3.63 | 3.61 | 0.80 | 3.40 | reproduced |
| EN | -0.01 | 0.08 | not reproduced | -4.02 | 16.17 | 10.27 | 61.80 | not reproduced | 1.27 | 0.60 | 1.87 | 1.84 | 0.40 | 2.70 | partially |
| PCR | 0.00 | 0.09 | not reproduced | -0.56 | 15.32 | 11.88 | 43.90 | not reproduced | 1.99 | 2.10 | 4.09 | 3.37 | 0.80 | 7.90 | partially |
| RF | -0.52 | 1.02 | not reproduced | -5.03 | 10.58 | 9.80 | 83.30 | not reproduced | -6.88 | -6.19 | -13.07 | -10.96 | -2.54 | 27.30 | not reproduced |
| GBT | -0.05 | 1.12 | not reproduced | -1.40 | 22.42 | 14.79 | 87.40 | not reproduced | 1.30 | 3.50 | 4.80 | 2.56 | 0.57 | 24.70 | not reproduced |
| NN1 | -0.46 | 0.67 | not reproduced | -5.03 | 17.79 | 13.79 | 81.50 | not reproduced | -2.36 | -2.85 | -5.22 | -5.10 | -1.18 | 20.20 | not reproduced |
| NN2 | -0.42 | 0.81 | not reproduced | -4.92 | 15.73 | 13.29 | 88.10 | not reproduced | -2.61 | -3.39 | -5.99 | -5.56 | -1.31 | 23.50 | not reproduced |
| NN3 | -0.91 | 0.85 | not reproduced | -3.71 | 11.78 | 10.51 | 90.10 | not reproduced | -2.48 | -4.87 | -7.35 | -6.40 | -1.45 | 24.20 | not reproduced |
| NN4 | -0.47 | 0.86 | not reproduced | -4.63 | 8.09 | 8.02 | 90.10 | not reproduced | -4.49 | -3.24 | -7.73 | -6.34 | -1.55 | 26.20 | not reproduced |
| NN5 | -0.64 | 0.83 | not reproduced | -5.22 | 4.74 | 5.76 | 88.80 | not reproduced | -3.57 | -3.28 | -6.84 | -5.99 | -1.45 | 28.00 | not reproduced |
| LMED | 0.01 | 0.18 | not reproduced |  | 20.89 | 16.23 | 64.40 | not reproduced | 2.70 | 1.77 | 4.47 | 4.59 | 1.04 | 7.00 | partially |
| NLMED | -0.03 | 0.91 | not reproduced | -1.37 | 19.53 | 13.48 | 92.10 | not reproduced | 1.47 | 2.64 | 4.11 | 3.56 | 0.76 | 28.60 | not reproduced |
| MED | 0.02 | 0.72 | not reproduced | 1.63 | 21.72 | 15.28 | 86.50 | not reproduced | 2.93 | 2.55 | 5.48 | 5.59 | 1.15 | 25.20 | not reproduced |

Fifteen and thirty minutes (all models are in `exp3_performance.csv`):

| Minutes | Model | R2 | Paper | Verdict | H-L | t | Paper  | Verdict  | L+S | t  | Paper   | Verdict   |
|---:|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---|
| 15 | AR1 | -0.00 | 0.05 | not reproduced | 7.78 | 12.93 | 18.90 | not reproduced | 1.06 | 1.53 | -0.10 | not reproduced |
| 15 | LMED | -0.15 | 0.10 | not reproduced | 7.44 | 9.31 | 22.60 | not reproduced | -1.02 | -1.59 | 2.40 | not reproduced |
| 15 | RF | -0.84 | 0.59 | not reproduced | 3.83 | 5.94 | 27.20 | not reproduced | -8.22 | -11.81 | 11.90 | not reproduced |
| 15 | GBT | -0.43 | 0.62 | not reproduced | 7.28 | 7.50 | 30.70 | not reproduced | -2.72 | -2.87 | 11.40 | not reproduced |
| 15 | NN5 | -2.40 | -75.85 | not reproduced | 0.70 | 1.22 | 29.80 | not reproduced | -6.67 | -7.18 | 10.50 | not reproduced |
| 15 | NLMED | -0.30 | 0.51 | not reproduced | 6.05 | 7.11 | 32.30 | not reproduced | -1.49 | -1.75 | 12.00 | not reproduced |
| 15 | MED | -0.12 | 0.43 | not reproduced | 7.38 | 8.51 | 30.70 | not reproduced | -0.48 | -0.68 | 10.20 | not reproduced |
| 30 | AR1 | -0.04 | 0.03 | not reproduced | 3.11 | 7.42 | 9.20 | not reproduced | 0.95 | 1.70 | 0.10 | not reproduced |
| 30 | LMED | -0.38 | 0.06 | not reproduced | 3.43 | 4.82 | 11.50 | not reproduced | -0.49 | -0.73 | 0.80 | not reproduced |
| 30 | RF | -1.12 | 0.44 | not reproduced | 2.30 | 3.89 | 13.40 | not reproduced | -4.51 | -6.17 | 9.00 | not reproduced |
| 30 | GBT | -0.93 | 0.45 | not reproduced | 3.15 | 3.86 | 15.90 | not reproduced | -2.28 | -2.24 | 8.40 | not reproduced |
| 30 | NN5 | -10.92 | -25.79 | not reproduced | -0.19 | -0.40 | 14.60 | not reproduced | -4.70 | -6.45 | 6.90 | not reproduced |
| 30 | NLMED | -0.82 | 0.37 | not reproduced | 2.92 | 3.87 | 16.40 | not reproduced | -2.06 | -2.71 | 7.60 | not reproduced |
| 30 | MED | -0.29 | 0.34 | not reproduced | 3.97 | 5.19 | 15.80 | not reproduced | -0.86 | -1.21 | 6.30 | not reproduced |

Six-factor alphas of L+S at five minutes:

| Model | L+S | Alpha | t | Paper alpha | Verdict | Adj. R2 |
|---|---:|---:|---:|---:|---|---:|
| AR1 | 3.49 | 3.33 | 2.76 | -0.40 | not reproduced | 4.60 |
| LS | -3.77 | -3.59 | -3.56 | -3.20 | partially | -0.39 |
| RID | -3.12 | -2.81 | -2.93 | -2.30 | partially | -0.80 |
| LAS | 3.63 | 3.17 | 3.27 | 3.60 | partially | 1.92 |
| EN | 1.87 | 1.43 | 1.52 | 2.70 | partially | -0.79 |
| PCR | 4.09 | 3.53 | 2.97 | 7.90 | not reproduced | 0.78 |
| RF | -13.07 | -13.42 | -10.74 | 27.30 | not reproduced | 0.40 |
| GBT | 4.80 | 3.92 | 2.29 | 25.20 | not reproduced | 7.88 |
| NN1 | -5.22 | -5.89 | -5.58 | 20.50 | not reproduced | 2.06 |
| NN2 | -5.99 | -6.20 | -5.54 | 23.80 | not reproduced | -0.07 |
| NN3 | -7.35 | -7.10 | -5.91 | 24.60 | not reproduced | 1.96 |
| NN4 | -7.73 | -7.45 | -6.24 | 26.70 | not reproduced | 3.42 |
| NN5 | -6.84 | -6.77 | -6.18 | 28.30 | not reproduced | 8.12 |
| LMED | 4.47 | 4.09 | 4.41 | 7.20 | partially | 1.53 |
| NLMED | 4.11 | 3.36 | 2.78 | 29.00 | not reproduced | 1.94 |
| MED | 5.48 | 4.86 | 4.90 | 25.40 | not reproduced | 0.69 |

Over all models and executed horizons: R2 0 / 0 / 48; H-L 0 / 0 / 48; L+S 2 / 10 / 36.

- All sixteen H-L returns are positive and significant at five minutes, so the forecasts do rank stocks,
  but not by enough to give a positive R2 or to cover costs in most models.
- Nonlinear models as a group do not beat linear ones; only GBT has a positive net return. No DM statistic is significantly positive, and deeper
  networks do worse, where the paper finds that net returns rise with depth.
- GBT has the highest H-L, and the MED ensemble the highest L+S.
- At 15 and 30 minutes only AR1 has a positive net return among the models shown.
- The six factors do not explain net returns: alphas differ from them by at most 0.88 points
  (paper: 0.5) and the largest adjusted R2 is 8.1% (paper: 10.1%).

**Causes checked.** The GBT results resemble those the paper reports for its most liquid stocks. In the
paper's tercile with the narrowest spreads, GBT has an R2 of -0.13% and a net return of 3.82%, against
-0.05% and 4.8% here. The other checks change one setting at a time.

Length of the training window (test years 2008, 2012, 2016 and 2020):

| Statistic | 6 months | 12 months | 24 months | Paper |
|---|---:|---:|---:|---:|
| LS R2 | -0.69 | -0.29 | -0.10 | -0.06 |
| LS HL | 15.29 | 22.17 | 22.75 | 56.30 |
| LS LS | -15.75 | -4.64 | 2.35 | -3.60 |
| GBT R2 | -0.28 | -0.10 | 0.02 | 1.12 |
| GBT HL | 23.61 | 26.37 | 30.21 | 87.40 |
| GBT LS | 0.66 | 9.80 | 10.87 | 24.70 |
| NN3 R2 | -2.38 | -0.26 | -0.18 | 0.85 |
| NN3 HL | 5.17 | 9.88 | 16.62 | 90.10 |
| NN3 LS | -25.06 | -7.00 | -0.28 | 24.20 |

A longer window raises R2 and H-L for all three models, which suggests that the small training sample
(about 135,000 rows) contributes to the gap. The next check adds rows through more stocks instead.

Number of stocks, with one estimation window (training from December 2008, tests from January to June
2010; the characteristic returns in the table cover all these months):

| Statistic | Top 25 | Top 50 | Top 100 | Top 200 | Paper |
|---|---:|---:|---:|---:|---:|
| stocks per interval | 24.92 | 49.75 | 99.08 | 193.43 |  |
| mean \|return\| over signals | 7.98 | 6.61 | 6.37 | 6.13 | 5.10 |
| slope of returns on the paper's returns | 0.46 | 0.45 | 0.46 | 0.47 | 1.00 |
| correlation with the paper's returns | 0.48 | 0.57 | 0.60 | 0.63 | 1.00 |
| signals with the paper's sign (%), paper's \|t\| beyond Bonferroni | 64.34 | 69.77 | 76.74 | 79.84 | 100.00 |
| long-short return lagRet1 | -22.45 | -17.61 | -15.14 | -14.01 | -53.53 |
| long-short return lagCumRet2 | -26.61 | -23.75 | -18.51 | -19.09 | -45.48 |
| long-short return DepthImb_Sh_Total | 18.24 | 14.18 | 17.53 | 18.27 | 21.32 |
| long-short return OrdImb_BVC | -20.92 | -25.40 | -19.87 | -20.28 | -13.27 |
| long-short return Sec_BowleySkew | -9.77 | -7.32 | -4.52 | -3.59 | -20.65 |
| long-short return Turnover_Total | 15.91 | 10.84 | 11.57 | 12.24 | 5.92 |
| long-short return EffectiveSpread | 4.09 | 7.38 | 9.86 | 9.38 | 3.30 |
| long-short return Impact_HL | -4.50 | -1.34 | -0.98 | -1.11 | 2.48 |
| long-short return Lambda_Buy | -5.56 | -5.71 | 0.53 | -0.84 | 8.13 |
| long-short return Size | -9.31 | -5.79 | -9.35 | -6.78 | -4.33 |
| LS R2 | -0.60 | -0.39 | -0.19 | -0.15 | -0.06 |
| LS HL | 28.44 | 24.22 | 28.79 | 31.11 | 56.30 |
| LS LS | -10.38 | -8.13 | -1.75 | 0.50 | -3.60 |
| GBT R2 | 0.15 | 0.14 | -0.02 | -0.10 | 1.12 |
| GBT HL | 41.55 | 37.42 | 32.59 | 34.17 | 87.40 |
| GBT LS | 1.70 | 1.83 | 4.45 | 7.56 | 24.70 |
| NN3 R2 | -1.03 | -0.85 | -0.23 | -0.29 | 0.85 |
| NN3 HL | 10.95 | 17.07 | 21.99 | 23.32 | 90.10 |
| NN3 LS | -15.72 | -13.11 | -8.84 | -9.20 | 24.20 |

Results are mixed. R2 and H-L are higher with 200 than with 25 stocks for LS and NN3, but lower for GBT,
whose net return rises. A larger training sample is therefore a likely but not a confirmed cause.

Two further checks on the same four test years:

- **Leaf size of the random forest**, which the paper does not specify. With at least 1, 100 and 1,000
  rows per leaf, L+S is -6.2, 6.3 and 12.0% and R2 is -0.34, 0.00 and 0.05%. The main run keeps 1. The
  poor random forest result therefore depends strongly on this choice, but a larger leaf still leaves it
  far below the paper.
- **Calendar variables.** Without them, R2 improves in all four years for LS (-0.29 to -0.12%), GBT
  (-0.10 to -0.02%) and NN3 (-0.26 to -0.07%), but stays negative.

These checks do not account for the whole gap. The rest has no identified cause.

Files: `exp3_performance.csv`, `exp3_alphas.csv`, `exp3_figure5.png`, `exp3_horizons.png`,
`training_rows.csv`, `universe_size_forecasts.csv`, `forest_leaf.csv`, `calendar_variables.csv`.

## Experiment 4: GBT signal importance (TreeSHAP) and time-of-day predictability and profitability

Importance is each signal's share of the mean absolute SHAP value of the five-minute GBT forecasts
(Figures 6 to 9). Accuracy and net returns are then measured by half hour (Figures 10 and 11).

| Statistic | Replication | Paper | Verdict |
|---|---:|---:|---|
| cumulative share of the top 1 (%) | 6.84 |  |  |
| cumulative share of the top 5 (%) | 16.68 |  |  |
| cumulative share of the top 10 (%) | 23.67 | 35.00 | partially |
| cumulative share of the top 25 (%) | 37.44 |  |  |
| cumulative share of the top 50 (%) | 55.46 | 70.00 | partially |
| category share, Past Returns (%) | 15.14 | 24.30 | partially |
| category share, Quoted Depth (%) | 11.13 | 21.00 | partially |
| category share, Order Flow (%) | 6.45 | 14.10 | not reproduced |
| category share, Seasonality and Calendar (%) | 22.64 | 11.30 | not reproduced |
| category share, Liquidity (%) | 8.13 | 6.30 | partially |
| category share, Intraday Risk (%) | 5.42 | 5.80 | reproduced |
| category share, Off-Exchange and Odd Lots (%) | 3.76 | 5.50 | partially |
| category share, Realized and Systematic (%) | 14.55 | 4.30 | not reproduced |
| category share, Spreads (%) | 7.09 | 4.20 | not reproduced |
| category share, Trading Activity (%) | 5.67 | 3.70 | not reproduced |
| rank of lagRet1 | 2.00 | 1.00 | not reproduced |
| rank of BarOfDay | 1.00 | 2.00 | not reproduced |
| signals in the top 15 of all three sessions | 11.00 | 15.00 | not reproduced |
| largest yearly share of Quoted Depth (%) | 20.22 | 38.00 | partially |
| year of the largest share of Quoted Depth | 2006.00 | 2007.00 | not reproduced |

| Rank | Signal | Category | Share (%) | Rank, open | Rank, midday | Rank, close |
|---:|---|---|---:|---:|---:|---:|
| 1 | BarOfDay | Seasonality and Calendar | 6.84 | 1 | 1 | 1 |
| 2 | lagRet1 | Past Returns | 3.58 | 2 | 2 | 2 |
| 3 | lagCumRet2 | Past Returns | 2.69 | 3 | 3 | 3 |
| 4 | DepthImb_Num_5p | Quoted Depth | 1.80 | 6 | 4 | 4 |
| 5 | EOM_Buy | Seasonality and Calendar | 1.76 | 4 | 5 | 10 |
| 6 | EOM_ReversalDown | Seasonality and Calendar | 1.68 | 5 | 6 | 8 |
| 7 | OrdImb_BVC | Order Flow | 1.58 | 7 | 7 | 5 |
| 8 | Realized_SemiBeta_Positive | Realized and Systematic | 1.29 | 9 | 8 | 15 |
| 9 | DepthImb_Sh_REGION | Quoted Depth | 1.23 | 11 | 9 | 13 |
| 10 | EOM_Sell | Seasonality and Calendar | 1.20 | 8 | 11 | 6 |
| 11 | lagCumRet3 | Past Returns | 1.14 | 12 | 10 | 12 |
| 12 | DoW_Tue | Seasonality and Calendar | 1.11 | 10 | 13 | 20 |
| 13 | EOM_ReversalUp | Seasonality and Calendar | 1.10 | 13 | 12 | 16 |
| 14 | DoW_Thu | Seasonality and Calendar | 1.04 | 14 | 14 | 19 |
| 15 | DepthImb_Num_10p | Quoted Depth | 0.95 | 16 | 15 | 21 |

| Half hour ending | R2 | Paper | Verdict | L+S | t | Paper  | Verdict  | SR | Paper   | Verdict   |
|---|---:|---:|---|---:|---:|---:|---|---:|---:|---|
| 10:30 | 0.01 | 0.95 | not reproduced | 1.12 | 2.07 | 2.63 | not reproduced | 0.43 | 2.86 | not reproduced |
| 11:00 | -0.10 | 1.08 | not reproduced | 1.12 | 1.92 | 2.03 | partially | 0.44 | 2.85 | not reproduced |
| 11:30 | 0.04 | 1.11 | not reproduced | 0.31 | 0.68 | 1.50 | not reproduced | 0.15 | 2.92 | not reproduced |
| 12:00 | -0.05 | 1.36 | not reproduced | 0.20 | 0.62 | 1.72 | not reproduced | 0.14 | 3.58 | not reproduced |
| 12:30 | -0.08 | 1.42 | not reproduced | 0.41 | 1.15 | 1.32 | not reproduced | 0.26 | 2.75 | not reproduced |
| 13:00 | 0.02 | 1.46 | not reproduced | 0.49 | 1.48 | 1.48 | not reproduced | 0.35 | 3.06 | not reproduced |
| 13:30 | -0.11 | 1.53 | not reproduced | -0.03 | -0.10 | 1.39 | not reproduced | -0.02 | 3.08 | not reproduced |
| 14:00 | 0.02 | 1.48 | not reproduced | -0.10 | -0.39 | 1.52 | not reproduced | -0.09 | 3.36 | not reproduced |
| 14:30 | -0.05 | 1.31 | not reproduced | 0.09 | 0.29 | 1.47 | not reproduced | 0.07 | 3.37 | not reproduced |
| 15:00 | -0.11 | 1.49 | not reproduced | 0.20 | 0.78 | 1.81 | not reproduced | 0.17 | 4.06 | not reproduced |
| 15:30 | -0.02 | 1.16 | not reproduced | -0.19 | -0.67 | 1.74 | not reproduced | -0.15 | 4.36 | not reproduced |
| 16:00 | -0.37 | 1.04 | not reproduced | 0.26 | 0.79 | 2.56 | not reproduced | 0.16 | 4.40 | not reproduced |

- `BarOfDay` and `lagRet1` are the two leading signals in both studies, in reversed order. Past returns
  and quoted depth matter less here, and calendar and realized-risk signals more.
- Four end-of-month and two day-of-week variables enter the top 15. The calendar check of Experiment 3
  shows that calendar variables lower accuracy here, so at least part of
  their importance does not reflect predictability.
  Whether the sampling of three days per month causes this was not isolated.
- Net returns are highest in the first hour, as in the paper, but there is no rise at the close, so the
  U-shape is not reproduced. The paper's midday peak in R2 is absent.

Files: `exp4_summary.csv`, `exp4_signal_importance.csv`, `exp4_half_hours.csv`, `exp4_figure6.png` to
`exp4_figure11.png`.

## Experiment 5: Economic sources: conditional tercile sorts of the GBT sign strategy

Stocks are split into terciles on a conditioning variable every five minutes, and the GBT strategy is
evaluated in each (Tables 7 to 11). `Release` compares days without an earnings release (T1), the day
before (T2) and the release day (T3). The table shows net returns at five minutes; R2 and the 15- and
30-minute results are in the file.

| Variable | Metric | Months | T1 | T2 | T3 | T3-T1 | t | Paper | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| PriceImpactLag | LS | 252 | 1.01 | 0.13 | 4.28 | 3.27 | 1.60 | 6.41 | partially |
| ITI(13D) | LS | 240 | -0.29 | 0.46 | 0.98 | 1.26 | 0.72 | 1.87 | partially |
| ITI(impatient) | LS | 240 | 0.63 | 0.99 | 1.48 | 0.84 | 0.50 | 1.41 | partially |
| ITI(short) | LS | 240 | 0.87 | 0.78 | 1.71 | 0.84 | 0.50 | 2.72 | not reproduced |
| QIDRes | LS | 117 | 0.41 | -1.28 | -0.11 | -0.52 | -0.28 | 3.86 | not reproduced |
| MIA | LS | 168 | 2.75 | 0.87 | 1.35 | -1.40 | -0.67 | 5.30 | not reproduced |
| CPIE(PIN) | LS | 96 | 2.16 | 4.32 | 2.40 | 0.24 | 0.10 | 2.01 | not reproduced |
| CPIE(DY) | LS | 96 | 4.24 | 4.72 | 0.23 | -4.01 | -1.44 | 2.44 | not reproduced |
| RealizedSpreadLag | LS | 252 | 3.42 | 1.00 | 1.30 | -2.11 | -1.13 | 21.77 | not reproduced |
| SD_ShImb | LS | 252 | 1.12 | 2.14 | 3.88 | 2.76 | 1.05 | 28.89 | not reproduced |
| HFOIV | LS | 156 | 2.78 | 1.70 | 0.18 | -2.60 | -1.20 | 16.32 | not reproduced |
| OrdImb_Sh_Total | short | 252 | -0.01 | 0.06 | 1.08 | 1.09 | 0.91 | -14.38 | not reproduced |
| OrdImb_Sh_Total | long | 252 | 2.99 | 1.26 | -1.23 | -4.23 | -2.74 | 8.78 | not reproduced |
| OrdImb_Sh_Total | LS | 252 | 2.98 | 1.32 | -0.15 | -3.13 | -1.56 | -5.60 | partially |
| lagRet1 | short | 252 | -1.38 | 0.18 | 2.04 | 3.42 | 2.39 | -11.74 | not reproduced |
| lagRet1 | long | 252 | 4.75 | -0.78 | -1.13 | -5.87 | -3.41 | 6.05 | not reproduced |
| lagRet1 | LS | 252 | 3.36 | -0.60 | 0.91 | -2.46 | -1.32 | -5.69 | not reproduced |
| Size | LS | 252 | 3.91 | 2.30 | 0.74 | -3.16 | -1.25 | -43.88 | not reproduced |
| PriceDelay1 | LS | 252 | 3.24 | 1.37 | 1.60 | -1.65 | -0.94 | 19.55 | not reproduced |
| Release | LS | 161 | 5.07 | 0.47 | -0.45 | -5.52 | -2.30 | -17.10 | not reproduced |
| EffectiveSpread | LS | 252 | -0.54 | 1.51 | 5.21 | 5.75 | 2.01 | 58.45 | not reproduced |
| RelSpreadSum_all | LS | 252 | 0.51 | 1.17 | 4.02 | 3.51 | 1.42 | 33.17 | not reproduced |
| SD_EffSpread | LS | 252 | -0.76 | 1.38 | 4.51 | 5.28 | 2.16 | 50.85 | not reproduced |
| Illiq_Amihud | LS | 252 | 1.17 | 1.09 | 4.57 | 3.40 | 1.46 | 51.82 | not reproduced |
| Price | LS | 252 | 5.89 | 1.09 | -1.89 | -7.78 | -3.95 | -47.53 | not reproduced |
| Sec_RV | LS | 252 | 0.19 | 1.40 | 5.39 | 5.21 | 1.73 | 55.55 | not reproduced |
| IdioVol | LS | 252 | 0.40 | 1.45 | 4.61 | 4.21 | 1.43 | 46.35 | not reproduced |
| Realized_Jump | LS | 252 | -0.18 | -0.39 | 4.96 | 5.14 | 2.15 | 26.91 | not reproduced |
| OrdImb_Sh_RetailSubpenny | short | 228 | 1.12 | -1.43 | 0.16 | -0.96 | -0.65 | -6.42 | not reproduced |
| OrdImb_Sh_RetailSubpenny | long | 228 | -0.78 | 1.08 | 1.72 | 2.49 | 2.04 | 7.05 | not reproduced |
| OrdImb_Sh_RetailSubpenny | LS | 228 | 0.34 | -0.35 | 1.88 | 1.54 | 0.85 | 0.63 | not reproduced |
| OrdImb_Num_RetailSubpenny | short | 228 | -0.83 | -1.10 | 1.14 | 1.98 | 1.32 | -6.58 | not reproduced |
| OrdImb_Num_RetailSubpenny | long | 228 | 1.07 | 1.00 | 2.19 | 1.12 | 0.64 | 7.83 | not reproduced |
| OrdImb_Num_RetailSubpenny | LS | 228 | 0.23 | -0.10 | 3.33 | 3.10 | 1.34 | 1.25 | not reproduced |
| OrdImb_Sh_RetailQMid | short | 228 | 0.60 | 0.10 | -0.32 | -0.92 | -0.67 | -13.74 | not reproduced |
| OrdImb_Sh_RetailQMid | long | 228 | 0.06 | 0.26 | 2.11 | 2.05 | 1.56 | 13.45 | not reproduced |
| OrdImb_Sh_RetailQMid | LS | 228 | 0.66 | 0.36 | 1.80 | 1.13 | 0.59 | -0.29 | not reproduced |
| OrdImb_Num_RetailQMid | short | 228 | 0.64 | -0.70 | 0.59 | -0.05 | -0.03 | -13.95 | not reproduced |
| OrdImb_Num_RetailQMid | long | 228 | 0.69 | 0.68 | 1.56 | 0.87 | 0.53 | 14.86 | not reproduced |
| OrdImb_Num_RetailQMid | LS | 228 | 1.33 | -0.02 | 2.15 | 0.83 | 0.39 | 0.91 | reproduced |

Verdicts of T3-T1 over R2 and returns: 5 minutes 1 / 5 / 62; 15 minutes 1 / 5 / 62; 30 minutes 3 / 11 / 54.
Variables whose L+S difference has the paper's sign: 5 minutes 21 of 28; 15 minutes 9 of 28; 30 minutes 7 of 28.
Correlation of these differences with the paper's: 5 minutes 0.79; 15 minutes -0.22; 30 minutes -0.25.

- **Costs of arbitrage.** All eight variables have the paper's sign at five minutes: profits are higher
  for stocks that are costlier or riskier to trade. The differences are 3 to 8 points, against 27 to 58,
  and only four of the eight have |t| above 1.96.
- **Attention.** Days without earnings releases are more profitable than release days, as in the paper.
  The difference by size has the paper's sign but is not significant.
  `PriceDelay1` has the opposite sign.
- **Information and inventory.** `RealizedSpreadLag` and `HFOIV` have the opposite sign and `SD_ShImb` is
  not significant, so the paper's conclusion that inventory risk dominates is not supported here.
- **Direction and retail flow.** The long and short legs shift opposite to the paper for order imbalance
  and past returns. The retail share imbalances shift both legs in the paper's direction, only weakly.
- At 15 and 30 minutes the pattern across variables does not match the paper.

The 50 largest stocks differ much less in spreads, volatility and size than the paper's universe. This
fits the smaller differences, but these sorts were not repeated on a larger universe, so the cause is
not identified.

Files: `exp5_conditional.csv`, `exp5_differentials.png`.

## Experiment 6: Robustness: one-second execution latency and midquote returns

The models are re-estimated on returns that start one second after the forecast and on midquote returns
(Tables 13 to 15).

One second of latency, five minutes:

| Model | R2 | Paper | Verdict | DM t | H-L | t | Paper  | Verdict  | Short | Long | L+S | t  | SR | Paper   | Verdict   |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| AR1 | 0.01 | 0.09 | not reproduced | 1.00 | 15.35 | 11.65 | 47.00 | not reproduced | 2.47 | 1.76 | 4.23 | 3.21 | 0.73 | 0.80 | not reproduced |
| LS | -0.24 | -0.14 | not reproduced | -6.42 | 15.02 | 13.72 | 50.20 | not reproduced | -1.34 | -2.83 | -4.17 | -4.54 | -1.01 | -1.80 | not reproduced |
| RID | -0.19 | -0.09 | not reproduced | -6.60 | 15.54 | 13.72 | 50.50 | not reproduced | -1.32 | -2.34 | -3.66 | -4.00 | -0.88 | -1.20 | not reproduced |
| LAS | -0.01 | 0.05 | not reproduced | -2.53 | 14.38 | 10.36 | 54.80 | not reproduced | 1.73 | 0.79 | 2.52 | 2.65 | 0.61 | 4.60 | partially |
| EN | -0.02 | 0.04 | not reproduced | -3.49 | 13.27 | 9.19 | 54.40 | not reproduced | 1.26 | 0.43 | 1.69 | 1.92 | 0.40 | 3.50 | not reproduced |
| PCR | -0.00 | 0.07 | not reproduced | -0.06 | 12.71 | 10.62 | 39.90 | not reproduced | 1.85 | 1.69 | 3.54 | 3.03 | 0.71 | 8.20 | not reproduced |
| RF | -0.59 | 0.85 | not reproduced | -5.23 | 8.45 | 7.92 | 75.10 | not reproduced | -5.35 | -6.58 | -11.94 | -7.91 | -1.89 | 26.90 | not reproduced |
| GBT | -0.08 | 0.95 | not reproduced | -1.67 | 18.47 | 12.68 | 79.30 | not reproduced | 0.49 | 2.49 | 2.97 | 1.79 | 0.40 | 25.10 | not reproduced |
| NN1 | -0.54 | 0.54 | not reproduced | -4.22 | 16.00 | 12.76 | 73.60 | not reproduced | -1.94 | -3.24 | -5.18 | -4.90 | -1.13 | 21.00 | not reproduced |
| NN2 | -0.26 | 0.67 | not reproduced | -7.61 | 12.43 | 11.72 | 79.60 | not reproduced | -2.57 | -3.13 | -5.69 | -5.50 | -1.23 | 23.10 | not reproduced |
| NN3 | -0.91 | 0.71 | not reproduced | -3.81 | 8.64 | 7.96 | 81.50 | not reproduced | -1.86 | -5.14 | -7.00 | -5.12 | -1.24 | 24.40 | not reproduced |
| NN4 | -0.40 | 0.65 | not reproduced | -4.66 | 8.06 | 7.52 | 81.40 | not reproduced | -2.59 | -2.87 | -5.46 | -4.35 | -1.02 | 25.40 | not reproduced |
| NN5 | -1.07 | 0.70 | not reproduced | -5.72 | 3.49 | 4.40 | 80.60 | not reproduced | -5.49 | -4.93 | -10.42 | -8.84 | -2.06 | 27.90 | not reproduced |
| LMED | -0.00 | 0.14 | not reproduced |  | 16.92 | 13.54 | 57.50 | not reproduced | 2.04 | 1.64 | 3.67 | 3.89 | 0.86 | 8.40 | not reproduced |
| NLMED | -0.03 | 0.77 | not reproduced | -1.22 | 15.91 | 12.09 | 83.90 | not reproduced | 1.72 | 0.71 | 2.43 | 2.11 | 0.48 | 28.50 | not reproduced |
| MED | 0.01 | 0.60 | not reproduced | 1.53 | 17.90 | 13.94 | 78.50 | not reproduced | 1.77 | 1.43 | 3.20 | 3.17 | 0.70 | 25.10 | not reproduced |

Change against immediate execution (points):

| Model | Change in R2 | Paper | Change in H-L | Paper   | Change in L+S | Paper    |
|---|---:|---:|---:|---:|---:|---:|
| AR1 | -0.01 | -0.03 | -3.96 | -6.60 | 0.74 | 1.10 |
| LS | -0.02 | -0.08 | -3.50 | -6.10 | -0.40 | 1.80 |
| RID | -0.01 | -0.03 | -3.15 | -7.10 | -0.54 | 1.20 |
| LAS | -0.01 | -0.06 | -3.59 | -7.20 | -1.11 | 1.20 |
| EN | -0.01 | -0.04 | -2.90 | -7.40 | -0.18 | 0.80 |
| PCR | -0.01 | -0.02 | -2.61 | -4.00 | -0.55 | 0.30 |
| RF | -0.08 | -0.17 | -2.14 | -8.20 | 1.13 | -0.40 |
| GBT | -0.02 | -0.17 | -3.95 | -8.10 | -1.82 | 0.40 |
| NN1 | -0.08 | -0.13 | -1.79 | -7.90 | 0.04 | 0.80 |
| NN2 | 0.17 | -0.14 | -3.30 | -8.50 | 0.30 | -0.40 |
| NN3 | -0.00 | -0.14 | -3.13 | -8.60 | 0.35 | 0.20 |
| NN4 | 0.07 | -0.21 | -0.04 | -8.70 | 2.27 | -0.80 |
| NN5 | -0.43 | -0.13 | -1.25 | -8.20 | -3.58 | -0.10 |
| LMED | -0.01 | -0.04 | -3.97 | -6.90 | -0.80 | 1.40 |
| NLMED | -0.00 | -0.14 | -3.62 | -8.20 | -1.68 | -0.10 |
| MED | -0.01 | -0.12 | -3.82 | -8.00 | -2.28 | -0.10 |

Midquote returns, five minutes:

| Model | R2 | Paper | Verdict | DM t | H-L | t | Paper  | Verdict  | Short | Long | L+S | t  | SR | Paper   | Verdict   |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| AR1 | -0.01 | 0.00 | not reproduced | -1.08 | 6.21 | 4.43 | 9.90 | partially | 3.08 | 1.52 | 4.60 | 3.60 | 0.87 | 6.30 | partially |
| LS | -0.22 | -0.12 | not reproduced | -6.36 | 18.45 | 16.09 | 42.50 | not reproduced | -0.89 | -2.20 | -3.09 | -3.54 | -0.78 | 3.10 | not reproduced |
| RID | -0.17 | -0.11 | not reproduced | -6.27 | 18.97 | 16.05 | 43.70 | not reproduced | -0.62 | -1.61 | -2.23 | -2.41 | -0.53 | 3.70 | not reproduced |
| LAS | -0.00 | -0.02 | not reproduced | -2.18 | 17.33 | 12.48 | 47.70 | not reproduced | 2.75 | 1.27 | 4.02 | 4.45 | 0.95 | 13.00 | not reproduced |
| EN | -0.01 | -0.01 | partially | -3.82 | 16.00 | 11.71 | 48.30 | not reproduced | 1.62 | 0.99 | 2.61 | 2.77 | 0.62 | 9.70 | not reproduced |
| PCR | 0.01 | 0.05 | not reproduced | -0.36 | 15.86 | 12.76 | 37.80 | not reproduced | 2.60 | 1.93 | 4.54 | 3.93 | 0.95 | 12.00 | not reproduced |
| RF | -0.53 | 0.56 | not reproduced | -5.74 | 11.60 | 10.89 | 67.70 | not reproduced | -4.80 | -5.49 | -10.30 | -6.92 | -1.59 | 28.20 | not reproduced |
| GBT | -0.05 | 0.48 | not reproduced | -1.51 | 21.47 | 14.85 | 73.80 | not reproduced | 1.12 | 1.92 | 3.04 | 2.06 | 0.45 | 30.10 | not reproduced |
| NN1 | -0.51 | 0.28 | not reproduced | -4.22 | 19.31 | 14.94 | 68.90 | not reproduced | -1.79 | -3.14 | -4.94 | -4.79 | -1.13 | 26.30 | not reproduced |
| NN2 | -0.32 | 0.37 | not reproduced | -6.69 | 15.41 | 13.69 | 73.70 | not reproduced | -2.22 | -3.46 | -5.67 | -5.61 | -1.19 | 28.50 | not reproduced |
| NN3 | -0.93 | 0.17 | not reproduced | -3.55 | 12.11 | 9.02 | 75.00 | not reproduced | -3.09 | -4.35 | -7.44 | -6.73 | -1.60 | 29.80 | not reproduced |
| NN4 | -0.89 | 0.08 | not reproduced | -3.34 | 9.47 | 10.09 | 75.50 | not reproduced | -3.88 | -3.69 | -7.57 | -6.39 | -1.56 | 31.80 | not reproduced |
| NN5 | -0.98 | -0.46 | not reproduced | -6.12 | 2.95 | 3.48 | 74.50 | not reproduced | -5.08 | -4.26 | -9.34 | -8.18 | -1.87 | 34.10 | not reproduced |
| LMED | 0.01 | 0.07 | not reproduced |  | 20.42 | 16.56 | 49.80 | not reproduced | 3.52 | 2.21 | 5.73 | 5.96 | 1.29 | 18.30 | not reproduced |
| NLMED | -0.01 | 0.43 | not reproduced | -0.84 | 19.83 | 14.35 | 78.00 | not reproduced | 2.80 | 1.66 | 4.46 | 3.49 | 0.79 | 34.00 | not reproduced |
| MED | 0.02 | 0.31 | not reproduced | 1.24 | 21.76 | 15.34 | 73.90 | not reproduced | 4.17 | 3.28 | 7.45 | 6.47 | 1.41 | 32.40 | not reproduced |

Midquote returns, fifteen and thirty minutes:

| Minutes | Model | R2 | Paper | Verdict | H-L | t | Paper  | Verdict  | L+S | t  | Paper   | Verdict   |
|---:|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---|
| 15 | AR1 | -0.02 | 0.00 | not reproduced | 3.28 | 5.16 | 3.20 | reproduced | 1.57 | 2.28 | 1.90 | partially |
| 15 | LMED | -0.15 | 0.04 | not reproduced | 6.76 | 8.58 | 17.40 | not reproduced | -1.02 | -1.52 | 5.10 | not reproduced |
| 15 | RF | -0.81 | 0.39 | not reproduced | 3.59 | 5.76 | 23.30 | not reproduced | -7.24 | -9.00 | 11.40 | not reproduced |
| 15 | GBT | -0.44 | 0.36 | not reproduced | 6.50 | 6.95 | 26.90 | not reproduced | -3.15 | -3.50 | 13.70 | not reproduced |
| 15 | NN5 | -3.41 | -293.67 | not reproduced | -0.23 | -0.33 | 25.60 | not reproduced | -6.48 | -8.93 | 14.40 | not reproduced |
| 15 | NLMED | -0.34 | 0.31 | not reproduced | 5.33 | 5.75 | 28.00 | not reproduced | -2.64 | -3.48 | 14.10 | not reproduced |
| 15 | MED | -0.13 | 0.25 | not reproduced | 6.65 | 7.55 | 26.60 | not reproduced | -0.34 | -0.49 | 12.90 | not reproduced |
| 30 | AR1 | -0.05 | 0.00 | not reproduced | 1.17 | 2.81 | 1.50 | partially | 0.43 | 0.70 | 0.80 | partially |
| 30 | LMED | -0.38 | 0.04 | not reproduced | 3.25 | 4.64 | 9.00 | not reproduced | -0.50 | -0.73 | 2.10 | not reproduced |
| 30 | RF | -1.20 | 0.33 | not reproduced | 1.26 | 2.37 | 11.60 | not reproduced | -4.99 | -7.46 | 8.90 | not reproduced |
| 30 | GBT | -0.94 | 0.31 | not reproduced | 2.90 | 3.51 | 14.10 | not reproduced | -2.33 | -2.41 | 9.60 | not reproduced |
| 30 | NN5 | -5.68 | -0.08 | not reproduced | 0.25 | 0.48 | 12.40 | not reproduced | -4.47 | -6.34 | 7.90 | not reproduced |
| 30 | NLMED | -0.76 | 0.27 | not reproduced | 1.90 | 2.95 | 14.40 | not reproduced | -2.90 | -3.89 | 8.70 | not reproduced |
| 30 | MED | -0.29 | 0.24 | not reproduced | 3.42 | 4.72 | 13.60 | not reproduced | -0.85 | -1.25 | 7.60 | not reproduced |

Conditional sorts of GBT on midquote returns, five minutes (R2 is in the file):

| Variable | Metric | Months | T1 | T2 | T3 | T3-T1 | t | Paper | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| PriceImpactLag | LS | 252 | 0.70 | 0.27 | 2.65 | 1.95 | 0.94 | 12.99 | not reproduced |
| ITI(13D) | LS | 240 | -1.14 | 0.98 | -0.45 | 0.70 | 0.45 | 2.81 | not reproduced |
| ITI(impatient) | LS | 240 | -0.50 | 0.94 | 1.07 | 1.57 | 0.92 | 0.50 | not reproduced |
| ITI(short) | LS | 240 | 0.67 | -0.30 | 0.79 | 0.12 | 0.07 | 3.87 | not reproduced |
| QIDRes | LS | 117 | 0.19 | 0.84 | 0.73 | 0.55 | 0.31 | 5.02 | not reproduced |
| MIA | LS | 168 | 1.60 | 0.72 | 1.75 | 0.16 | 0.09 | 6.28 | not reproduced |
| CPIE(PIN) | LS | 96 | 1.64 | 4.38 | 2.82 | 1.18 | 0.51 | 3.66 | not reproduced |
| CPIE(DY) | LS | 96 | 3.25 | 3.64 | 1.03 | -2.22 | -0.81 | 5.70 | not reproduced |
| RealizedSpreadLag | LS | 252 | 1.58 | 1.23 | 1.39 | -0.20 | -0.10 | 19.65 | not reproduced |
| SD_ShImb | LS | 252 | 0.17 | 0.98 | 3.23 | 3.06 | 1.28 | 45.66 | not reproduced |
| HFOIV | LS | 156 | 3.18 | 2.58 | -0.89 | -4.07 | -2.05 | 21.89 | not reproduced |
| OrdImb_Sh_Total | short | 252 | -0.05 | -0.06 | 1.25 | 1.31 | 1.05 | 0.63 | not reproduced |
| OrdImb_Sh_Total | long | 252 | 1.91 | 0.50 | -2.10 | -4.02 | -2.89 | -5.69 | partially |
| OrdImb_Sh_Total | LS | 252 | 1.86 | 0.44 | -0.85 | -2.71 | -1.50 | -5.07 | partially |
| lagRet1 | short | 252 | -1.15 | 0.46 | 2.17 | 3.32 | 2.36 | 7.86 | not reproduced |
| lagRet1 | long | 252 | 4.65 | -1.00 | -2.16 | -6.80 | -4.24 | -13.44 | partially |
| lagRet1 | LS | 252 | 3.50 | -0.55 | 0.02 | -3.48 | -1.87 | -5.58 | partially |
| Size | LS | 252 | 2.47 | 1.96 | -0.35 | -2.81 | -1.30 | -57.73 | not reproduced |
| PriceDelay1 | LS | 252 | 1.33 | 2.07 | -0.80 | -2.13 | -1.18 | 27.56 | not reproduced |
| Release | LS | 161 | 2.51 | 0.54 | -0.23 | -2.74 | -1.32 | -7.43 | not reproduced |
| EffectiveSpread | LS | 252 | -1.15 | 0.42 | 4.30 | 5.45 | 2.04 | 70.01 | not reproduced |
| RelSpreadSum_all | LS | 252 | -0.11 | 0.99 | 2.71 | 2.82 | 1.25 | 42.36 | not reproduced |
| SD_EffSpread | LS | 252 | -1.22 | -0.48 | 4.42 | 5.63 | 2.31 | 60.90 | not reproduced |
| Illiq_Amihud | LS | 252 | 0.19 | 0.63 | 3.03 | 2.84 | 1.29 | 60.34 | not reproduced |
| Price | LS | 252 | 5.49 | 0.17 | -2.15 | -7.64 | -4.21 | -56.65 | not reproduced |
| Sec_RV | LS | 252 | -1.26 | 0.55 | 4.59 | 5.86 | 2.13 | 64.34 | not reproduced |
| IdioVol | LS | 252 | 0.28 | 1.09 | 3.33 | 3.05 | 1.20 | 58.53 | not reproduced |
| Realized_Jump | LS | 252 | -0.47 | -0.22 | 3.62 | 4.09 | 1.83 | 36.00 | not reproduced |
| OrdImb_Sh_RetailSubpenny | short | 228 | 1.05 | -1.23 | 0.71 | -0.34 | -0.24 | -1.45 | not reproduced |
| OrdImb_Sh_RetailSubpenny | long | 228 | -2.14 | 0.86 | 0.19 | 2.33 | 2.24 | 3.07 | partially |
| OrdImb_Sh_RetailSubpenny | LS | 228 | -1.09 | -0.37 | 0.90 | 1.99 | 1.22 | 1.62 | partially |
| OrdImb_Num_RetailSubpenny | short | 228 | -0.22 | 0.25 | 0.88 | 1.10 | 0.76 | 1.02 | reproduced |
| OrdImb_Num_RetailSubpenny | long | 228 | 0.51 | 0.50 | 0.32 | -0.19 | -0.14 | 2.78 | not reproduced |
| OrdImb_Num_RetailSubpenny | LS | 228 | 0.29 | 0.75 | 1.20 | 0.91 | 0.42 | 3.80 | not reproduced |
| OrdImb_Sh_RetailQMid | short | 228 | 0.38 | 0.11 | 0.18 | -0.21 | -0.17 | -4.63 | not reproduced |
| OrdImb_Sh_RetailQMid | long | 228 | -1.00 | -0.50 | 1.43 | 2.43 | 2.04 | 4.44 | partially |
| OrdImb_Sh_RetailQMid | LS | 228 | -0.62 | -0.39 | 1.60 | 2.22 | 1.33 | -0.19 | not reproduced |
| OrdImb_Num_RetailQMid | short | 228 | -0.04 | 0.35 | 0.64 | 0.67 | 0.48 | -2.13 | not reproduced |
| OrdImb_Num_RetailQMid | long | 228 | 0.95 | -0.21 | -0.06 | -1.02 | -0.68 | 2.75 | not reproduced |
| OrdImb_Num_RetailQMid | LS | 228 | 0.92 | 0.14 | 0.57 | -0.34 | -0.17 | 0.62 | not reproduced |

Verdicts of T3-T1 over R2 and returns: 1 / 9 / 58.

- **Latency** lowers H-L in every model, as in the paper. The relative loss is larger: 18.5% for NLMED
  against 8.9%. NLMED's net return falls from 4.11 to 2.43%, while the paper finds it unchanged.
- **Bid-ask bounce.** On midquotes, H-L of AR1 falls from 19.3 to 6.2% (paper: 53.6 to 9.9%), while GBT
  (21.5%) and NLMED (19.8%) keep almost all of theirs. This supports the paper's reading that the
  richer models do not depend on the bounce.
- **Net returns** of the ensembles remain positive on midquotes and exceed those on transaction prices
  (NLMED 4.46 against 4.11%), as in the paper. GBT's falls to 3.04%, where the paper's rises.
- **Conditional sorts.** The long leg on past returns and order imbalance shifts as in the paper; the
  differences by cost of arbitrage keep their sign at 5 to 14% of the paper's size.

The levels differ from the paper for the reasons examined in Experiment 3.

Files: `exp6_latency_performance.csv`, `exp6_latency_change.csv`, `exp6_midquote_performance.csv`,
`exp6_midquote_conditional.csv`, `exp6_differentials.png`, `exp6_horizons.png`.

## Deviations from the paper

### Reduced configuration

The paper's configuration exceeds the replication's time limit, so the counts in the configuration table
were reduced.

- **Universe:** cut by dollar volume over the five sessions before each month. The paper keeps every
  eligible stock and gives no ranking.
- **Days:** three consecutive full days per month, at positions that rotate over the months. Monthly log
  returns are scaled by 21/3, and alphas use the daily factors of the sampled days, scaled likewise.
- **Estimated cost of the full run:** the download takes about 0.15 seconds per stock-day, or about 20
  days for 2,099 stocks on every day. One estimation window takes about 10 minutes for 135,000 rows. If
  23% of the firm-intervals of 2,099 stocks pass the activity screen (footnote 12), the training sample
  is about 70 times larger. With 252 windows and 13 targets, the models then need more than four years
  of single-process computing, before the ten seeds and 300 trees. Both figures are linear
  extrapolations.
- **Command:** `./reproduce.sh --full`, or `--full` with `data.data_loader` and each of `exp.exp1` to
  `exp.exp6`.

### Data

- **Trades and quotes** come from the Massive REST API instead of NYSE Daily TAQ.
- **Exchange-level quotes** are not available, only NBBO records with the exchange at each side. Depth,
  depth imbalance, quote counts and cumulative-depth spreads use the latest NBBO record of each exchange.
  For liquid stocks nearly all of these lie within 0.5% of the midpoint, so `DepthImb_Sh_50p` and
  `DepthImb_Sh_Total` almost coincide. With controls, four depth signals are too close to a control for
  their coefficient to be identified; they are left blank and counted as not reproduced.
- **CRSP** is replaced by Massive reference data as of each date, delisted names included, and SEC EDGAR
  for the state of incorporation and share counts. Listings without a security type are accepted when
  EDGAR shows an operating company.
- **Prices for the $1 screen and the volume ranking** are Massive's unadjusted daily summaries, because
  the screen needs prices as they were quoted.
- **Stocks left out for lack of a reference record:** GOOGL (21 months, April 2014 to December 2015), SBC
  (11), LU (3), ATH (3) and SSCC (1), or 39 of 13,250 stock-months. The other names without a
  record are funds, notes or foreign issuers.
- **Missing share counts:** 422 stock-months in 66 names, above all BRK.B (134), YHOO (98) and MER (41).
  The stocks stay in the sample; only signals scaled by shares outstanding are missing. All gaps are
  listed in `universe_gaps.csv`.
- **Earnings releases** are Form 8-K filings with item 2.02 on EDGAR instead of I/B/E/S announcements.
  The groups cover issuers with such filings, not firms with analyst coverage. Months without a release
  in the sampled days are left out, which leaves 161 of 252 months.
- **Published measures** (ITI, HFOIV, QIDRes, MIA, CPIE) are the authors' public files. They are linked
  through the symbols and PERMNOs of the QIDRes file, which covers 2010 to 2019; stocks outside it have
  no value.

### Details the paper does not specify

- Bulk volume classification uses a Student t distribution with 0.25 degrees of freedom (Easley et al.
  2016). Price delay uses four lagged market returns.
- Trades more than 10% from the midpoint and quotes with a spread above 25% are dropped.
- Venue groups are NYSE (NYSE, American, Arca), Nasdaq (Nasdaq, BX, PSX) and regional (all other
  exchanges).
- Sorts use only stocks with an observed signal, and ties are broken at random. Missing values enter
  regressions as 0.5, as the paper states.
- A controlled coefficient is reported only if the signal keeps at least 1% of its variance after the
  controls in at least half of the intervals.
- Linear Huber models are solved exactly instead of by stochastic gradient descent, and the principal
  components are exact instead of randomized.
- Trees use 63 histogram bins, and random forest leaves may hold a single row.
- TreeSHAP uses the path-dependent background.

### Gaps to the paper

Most compared values are not reproduced. The checks identify the narrow-spread universe as a cause of
part of the gap in Experiments 1 and 2. For Experiment 3 they point to the training sample size without
confirming it. The remainder, including the losses of the networks, the random forest and the 15- and
30-minute strategies, has no identified cause. Because the paper's configuration was not run, these
results neither confirm nor contradict the paper's magnitudes for its full universe.

## Not reproduced

- **10-, 20- and 25-minute horizons** of the tables by horizon: compute time.
  The code runs them with `--full`.
- **Analyst coverage** (Table 9): I/B/E/S data are not available from the sources used.
- **News** (Table 9 and its midquote version): the classified Dow Jones news of Boudoukh et al. (2019) are
  not available, and the provider's own news starts only in 2016, after that sample ends.
- **Figure 1** (stocks, trades and dollar volume per year): it describes the full universe, which was not
  downloaded.
