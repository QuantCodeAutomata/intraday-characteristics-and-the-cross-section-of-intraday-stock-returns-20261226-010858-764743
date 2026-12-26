"""Values reported in the paper, and the verdict of a comparison with them.

``SIGNAL_TABLE`` holds, for each characteristic, the monthly long-short return and its
t-statistic (Table IA3) and the monthly Fama-MacBeth coefficients on raw returns without and
with controls and on cost-adjusted returns without and with controls (Table IA4), in percent.
"""

import math

SIGNAL_TABLE = """
EODReversal1500Ret -0.38 -4.7 -0.49 -0.61 -0.44 -0.52
IntradayCumRet -13.53 -15.9 -16.30 -10.23 -6.75 -4.86
MorningONRet -0.26 -4.2 -0.32 -0.40 -0.30 -0.35
MorningRet -0.66 -2.8 -0.87 -0.96 -0.68 -0.86
RestofDay1530Ret -0.55 -6.8 -0.69 -0.76 -0.56 -0.61
SecondLastHalfHourRet -0.80 -14.2 -0.97 -0.70 -0.59 -0.45
lagCumRet2 -45.48 -20.9 -52.03 -25.96 -20.83 -10.94
lagCumRet3 -37.75 -19.3 -43.59 -19.18 -16.28 -6.46
lagCumRet4 -32.54 -18.4 -38.27 -16.39 -13.95 -5.10
lagCumRet5 -30.27 -19.4 -36.13 -17.19 -13.64 -6.34
lagCumRet6 -26.73 -19.4 -32.46 -15.06 -11.86 -5.15
lagRet1 -53.53 -18.3 -60.54 -71.36 -24.08 -30.12
lagRet2 -8.99 -13.3 -10.71 -15.59 -6.25 -8.81
lagRet3 -0.31 -0.5 -0.75 -1.38 0.54 -0.00
lagRet4 -0.36 -0.6 -0.62 -0.95 0.08 -0.31
lagRet5 -3.24 -8.7 -3.91 -4.78 -2.69 -3.45
lagRet6 1.78 5.5 2.21 1.41 1.94 1.27
OrdImbDiff_Num_Total -3.94 -5.7 -4.73 11.66 -0.15 5.62
OrdImbDiff_Sh_Total -1.45 -2.7 -1.90 10.35 0.94 5.03
OrdImb_BVC -13.27 -10.8 -15.18 14.93 -7.60 2.91
OrdImb_Num_Large100k -1.64 -7.4 -3.76 -4.43 -2.20 -3.30
OrdImb_Num_Large20k -2.96 -7.6 -4.02 1.06 -1.02 -0.01
OrdImb_Num_Large50k -2.45 -9.9 -3.49 -1.99 -1.56 -1.87
OrdImb_Num_NASD -12.46 -14.6 -15.22 -2.56 -6.69 -4.17
OrdImb_Num_NYSE -9.01 -9.6 -11.15 0.46 -3.90 -1.08
OrdImb_Num_REGION -7.35 -9.0 -9.59 -0.38 -3.12 -0.92
OrdImb_Num_Total -13.09 -11.1 -15.83 -0.21 -4.85 -0.97
OrdImb_Sh_Large100k -1.80 -7.5 -3.72 -5.40 -2.24 -3.75
OrdImb_Sh_Large20k -3.09 -7.5 -3.97 -1.92 -1.10 -1.39
OrdImb_Sh_Large50k -2.69 -10.0 -3.56 -3.85 -1.69 -2.78
OrdImb_Sh_NASD -9.76 -12.3 -12.00 -1.22 -4.64 -2.61
OrdImb_Sh_NYSE -7.27 -8.5 -9.20 1.61 -2.88 -0.43
OrdImb_Sh_REGION -5.14 -7.3 -6.98 1.64 -1.69 0.42
OrdImb_Sh_Total -7.88 -8.1 -9.89 12.63 -2.00 6.66
ShImb_Total -8.45 -8.1 -10.54 -0.89 -2.30 -0.85
MidLiq_Sh_OFF 1.56 7.6 0.95 0.31 1.00 0.56
OneShare_FreqOff -2.35 -7.0 -1.64 -2.05 -1.84 -1.62
OneShare_Num -2.74 -10.0 -3.75 -7.49 -3.47 -5.87
OrdImbAbs_Num_RetailSubpenny 1.40 9.0 1.54 1.79 1.60 1.57
OrdImbAbs_Sh_RetailSubpenny 1.52 10.7 2.53 2.45 2.03 1.91
OrdImb_Num_OFF 2.15 1.7 1.74 8.68 6.37 9.64
OrdImb_Num_Odd -15.94 -14.5 -19.20 -3.46 -6.58 -0.94
OrdImb_Num_Odd_RetailQMid -6.96 -18.4 -9.46 -11.30 -1.25 -2.09
OrdImb_Num_Odd_RetailSubpenny -4.52 -15.5 -6.47 -4.38 -1.98 -1.21
OrdImb_Num_RetailQMid 2.42 2.7 1.95 2.26 6.27 6.21
OrdImb_Num_RetailSubpenny -0.68 -1.2 -1.62 0.87 1.56 2.11
OrdImb_Sh_OFF 4.46 6.2 4.69 7.95 6.70 9.04
OrdImb_Sh_Odd -12.34 -11.6 -15.01 0.18 -4.95 0.30
OrdImb_Sh_Odd_RetailQMid -5.36 -16.7 -7.19 -7.89 -0.56 -1.02
OrdImb_Sh_Odd_RetailSubpenny -3.29 -14.5 -4.68 -2.75 -1.22 -0.53
OrdImb_Sh_RetailQMid 4.40 7.3 5.49 6.38 7.69 7.85
OrdImb_Sh_RetailSubpenny 0.99 2.7 1.65 3.35 3.22 3.49
EffectiveSpread 3.30 6.1 -0.32 1.64 0.75 0.70
RealizedSpreadLag -1.02 -4.2 -1.97 -6.16 -1.56 -4.41
RelSpreadImb_100k 0.65 1.4 -0.34 3.19 0.69 3.68
RelSpreadImb_20k -0.75 -1.8 -1.78 -0.46 -0.65 1.09
RelSpreadImb_50k 0.18 0.4 -0.83 1.71 0.24 2.72
RelSpreadImb_all 0.60 2.1 0.40 -1.45 0.95 0.70
RelSpreadSum_100k 4.02 8.1 1.02 2.59 1.65 1.94
RelSpreadSum_20k 4.00 8.0 0.94 3.33 1.64 2.53
RelSpreadSum_50k 4.07 8.2 1.00 2.97 1.67 2.24
RelSpreadSum_all 3.79 7.8 0.81 1.90 1.37 1.28
Spread_Buy 6.35 13.9 3.66 1.95 2.27 2.03
Spread_CHL 3.49 7.2 0.14 -0.12 0.92 0.09
Spread_FHT 3.92 8.2 1.17 10.78 1.93 9.16
Spread_HL 2.53 7.4 0.44 -0.18 0.68 0.04
Spread_Roll 1.14 3.3 -1.53 0.21 -0.21 0.87
Spread_Sell -0.11 -0.2 -3.66 -1.20 -0.52 -0.74
FracZeroRet 1.77 8.6 2.66 9.88 2.08 6.72
FracZeroRet_PosVol -0.64 -3.0 -0.43 0.19 0.22 0.86
Illiq_Amihud 2.46 4.8 -0.65 -0.39 0.65 1.21
Impact_CHL 2.28 4.6 -1.10 -1.90 0.14 -0.67
Impact_FHT 2.54 5.6 -0.17 6.85 0.94 9.34
Impact_HL 2.48 6.9 0.04 -0.21 0.49 0.05
Impact_Roll 0.71 2.0 -1.94 -0.91 -0.46 0.50
Lambda 2.09 4.5 -1.12 -2.19 0.01 -1.25
Lambda_Buy 8.13 16.5 7.93 5.79 4.93 4.19
Lambda_Sell -6.25 -10.5 -9.00 -7.35 -5.47 -5.71
MidLiq_Sh_Total 1.90 9.4 1.45 1.26 1.40 1.40
OrdImbAbsDiff_Num_Total 0.90 6.1 1.10 1.54 0.65 0.97
OrdImbAbsDiff_Sh_Total 0.95 6.5 1.19 1.02 0.72 0.68
OrdImbAbs_Num_Total 3.36 13.2 3.07 4.01 2.50 2.83
OrdImbAbs_Sh_Total 3.99 15.9 3.96 4.37 3.17 3.21
PSLiquidity 0.14 0.9 -0.16 0.03 0.14 0.22
Price -2.93 -6.0 0.02 0.54 -1.16 -0.78
PriceImpactLag 1.45 4.9 0.72 1.60 1.07 1.18
SD_EffSpread 3.90 7.4 0.49 6.36 1.27 4.44
SD_OrdImb_Num 1.11 5.2 0.95 -0.84 0.45 -0.72
SD_OrdImb_Sh 1.04 3.1 -0.44 -0.17 0.57 0.66
SD_ShImb 5.39 10.4 2.39 -1.27 2.84 -1.65
Size -4.33 -7.8 -0.96 1.91 -1.82 0.64
VPIN 3.60 14.4 4.04 4.31 3.25 3.40
BBO_Num_NASD -0.99 -4.3 -0.22 -1.93 -0.54 -1.58
BBO_Num_NYSE -1.89 -8.3 -1.05 -2.58 -1.25 -2.10
BBO_Num_REGION -1.11 -4.6 -0.65 -2.67 -0.88 -2.06
BBO_Num_Total -1.67 -7.0 -0.82 -2.80 -1.08 -2.25
DepthImb_Num_10p 6.66 18.8 7.75 9.81 7.11 7.64
DepthImb_Num_20p 8.42 18.3 12.02 13.15 10.54 10.67
DepthImb_Num_30p 8.78 16.3 14.06 14.80 12.20 12.24
DepthImb_Num_50p 8.49 14.1 16.29 16.75 13.88 13.94
DepthImb_Num_5p 2.95 8.7 2.51 5.54 2.82 3.92
DepthImb_Sh_10p 12.53 23.0 13.66 2.58 11.50 3.03
DepthImb_Sh_20p 17.17 26.3 19.70 5.16 16.01 5.90
DepthImb_Sh_30p 19.21 26.6 22.39 7.10 17.93 7.84
DepthImb_Sh_50p 21.56 26.7 25.27 11.31 19.84 11.40
DepthImb_Sh_5p 6.48 13.6 6.36 0.09 5.79 0.32
DepthImb_Sh_NASD 13.46 28.2 17.64 4.55 13.38 3.35
DepthImb_Sh_NYSE 16.00 20.4 19.41 4.76 15.25 4.23
DepthImb_Sh_REGION 9.10 18.4 13.50 -0.63 10.78 0.50
DepthImb_Sh_Total 21.32 28.1 25.28 23.94 19.20 18.35
Depth_Sh_Total -0.32 -1.3 -0.70 -0.41 -0.39 -0.03
Sec_AbsRet 3.36 6.1 -0.33 -1.52 0.72 -1.74
Sec_BowleySkew -20.65 -17.3 -25.76 11.47 -10.49 3.37
Sec_ExShortfall1 5.96 9.6 2.51 -14.11 1.96 -6.16
Sec_ExShortfall5 5.92 9.6 2.48 -22.95 1.96 -9.49
Sec_IQR 2.77 5.9 -0.53 -0.48 0.32 -0.61
Sec_JarqueBera 0.71 3.3 -0.19 -0.89 -0.07 -0.66
Sec_Kurt 1.66 6.6 0.77 0.16 0.75 0.14
Sec_MaxRet 1.28 2.2 -2.79 15.72 -0.14 6.62
Sec_MaxRetTop5 0.52 0.9 -3.79 46.10 -0.70 16.38
Sec_RV 3.53 5.9 -0.44 -6.01 0.77 -3.44
Sec_Skew -6.54 -9.6 -7.00 -0.15 -0.97 1.65
Sec_TailRisk -0.07 -0.3 -0.98 -0.99 -0.58 -0.88
Sec_VaR1 5.88 9.5 2.44 -19.22 1.95 -8.06
Sec_VaR5 5.86 9.8 2.49 -27.27 1.99 -9.81
Beta_Sq -0.30 -0.8 -2.38 -2.62 -1.51 -2.11
Coskew -1.65 -7.1 -1.83 -0.79 -1.12 -0.43
Dimson_LagBeta 1.37 4.3 0.89 0.70 0.78 0.42
IdioVol 2.13 4.0 -2.09 -6.90 -0.52 -4.95
Realized_BPV 1.75 3.3 -2.44 -7.57 -0.81 -5.49
Realized_Beta 0.28 0.8 -0.27 -0.03 -0.03 -0.20
Realized_Jump 2.22 5.9 -0.44 -0.33 0.35 -0.01
Realized_Kurt 0.30 1.3 -1.03 -0.92 -0.48 -0.52
Realized_Q5 -3.34 -6.2 0.39 4.29 -0.20 3.18
Realized_Q95 0.30 0.6 -3.94 -7.78 -1.44 -5.48
Realized_Quarticity 2.03 3.9 -2.18 -5.56 -0.63 -3.95
Realized_SemiBeta_MarketMinus 0.26 0.6 -3.57 -4.11 -1.23 -2.93
Realized_SemiBeta_MarketPlus 3.38 7.8 -0.04 -2.40 0.37 -1.38
Realized_SemiBeta_Negative 3.48 7.2 0.55 -1.83 0.34 -1.68
Realized_SemiBeta_Positive -1.72 -3.7 -5.65 -6.60 -2.72 -4.67
Realized_SemiVarDown 3.67 6.7 -0.14 -3.52 0.31 -2.80
Realized_SemiVarUp 0.10 0.2 -4.28 -8.57 -1.56 -5.74
Realized_SignedJump -9.46 -15.9 -11.84 -9.58 -4.83 -4.32
Realized_Skew -7.21 -15.6 -9.36 -7.24 -3.82 -3.20
Realized_TailRisk 0.69 3.5 0.22 0.73 -0.27 -0.01
Realized_Var 2.00 3.6 -2.22 -7.21 -0.63 -5.19
AR1OrdImbSign 0.59 3.8 0.04 -0.47 0.27 -0.14
AR1Ret 1.51 8.2 2.05 0.19 1.22 -0.06
Abs_NumDiff 2.84 12.0 3.27 1.42 2.13 0.76
Abs_ShDiff 2.02 9.1 1.82 1.06 1.86 1.39
AlgoTrade_Num 0.53 1.7 -0.08 0.74 0.39 1.05
InfoDiscrete -2.80 -13.4 -3.26 -3.66 -2.33 -2.21
PriceDelay1 1.48 5.0 -0.57 -0.95 0.19 -0.45
PriceDelay2 0.60 2.9 -0.37 -0.55 0.02 -0.25
QuotetoTradeRatio_Num -3.10 -8.6 -1.01 -0.52 -1.31 -0.68
QuotetoTradeRatio_Sh -1.57 -6.1 -0.62 0.46 -0.75 0.28
SD_Num 3.08 10.1 3.12 1.58 2.15 0.88
SD_Sh 3.42 9.7 1.83 0.78 2.14 1.28
SD_Turnover 5.63 10.8 2.72 0.09 3.10 -0.56
Trade_Num_Total 0.57 2.7 0.06 -4.51 -0.05 -3.04
Trade_Sh_Total 2.06 7.0 0.68 -0.53 1.16 0.87
Turnover_Total 5.92 11.0 2.91 6.57 3.25 5.07
VR_15_1 1.80 10.6 2.38 1.24 1.41 0.57
VR_15_5 1.34 10.1 1.71 1.50 1.08 0.86
VR_5_1 1.68 8.5 2.31 0.48 1.37 0.08
yday_EffectiveSpread_SW 1.97 5.4 -0.54 -1.12 0.23 -0.70
yday_IntradayRet -3.31 -9.9 -3.95 -4.56 -3.24 -3.68
yday_LastHalfHourRet -0.50 -2.2 -0.62 -1.25 -0.32 -0.85
yday_OrdImb_Sh_Total 0.75 5.0 0.93 -0.71 0.70 -0.46
yday_OvernightRet 1.20 4.7 0.77 0.90 0.48 0.63
yday_RestofDayRet -3.13 -9.6 -3.60 -3.98 -3.09 -3.34
yday_Ret 3.28 11.2 4.00 4.07 3.03 3.09
yday_Sec_AbsRet 0.33 1.3 -1.17 -1.05 -0.71 -1.00
yday_Trade_Sh_Total -3.75 -9.8 -3.50 -4.98 -2.69 -3.27
"""
SIGNAL_COLUMNS = ("sort_pct", "sort_t", "raw", "raw_controls", "net", "net_controls")


def signal_values() -> dict[str, dict[str, float]]:
    """``SIGNAL_TABLE`` as a dictionary by signal and column."""
    rows = [line.split() for line in SIGNAL_TABLE.strip().splitlines()]
    return {row[0]: dict(zip(SIGNAL_COLUMNS, map(float, row[1:]), strict=True)) for row in rows}


def verdict(value: float, paper: float) -> str:
    """Agreement of a replicated value with the paper's.

    "reproduced" within 10% with the same sign, "not reproduced" with the opposite sign or a
    difference above 50%, "partially reproduced" in between.
    """
    if not math.isfinite(value):
        return "not reproduced"
    if paper == 0:
        return "reproduced" if abs(value) < 0.005 else "not reproduced"
    gap = abs(value - paper) / abs(paper)
    if value * paper < 0 or gap > 0.5:
        return "not reproduced"
    return "reproduced" if gap <= 0.1 else "partially reproduced"
