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


MODEL_COLUMNS = (
    "AR1", "LS", "RID", "LAS", "EN", "PCR", "RF", "GBT",
    "NN1", "NN2", "NN3", "NN4", "NN5", "LMED", "NLMED", "MED",
)

# Rows: "<target>_<horizon in intervals> <metric> <one value per model>". Targets are the
# transaction return (trade; Tables 4-6), the return entered one second later (latency; Table 13)
# and the midquote return (mid; Table 14). R2, HL (H-L) and LS (L+S) are in percent.
MODEL_TABLE = """
trade_1 R2 0.12 -0.06 -0.06 0.11 0.08 0.09 1.02 1.12 0.67 0.81 0.85 0.86 0.83 0.18 0.91 0.72
trade_2 R2 0.08 -0.13 -0.13 0.01 -0.02 0.05 0.75 0.78 0.46 0.54 -0.95 0.47 0.55 0.12 0.65 0.53
trade_3 R2 0.05 -0.16 -0.14 -0.04 -0.02 0.03 0.59 0.62 0.37 0.40 0.43 -0.72 -75.85 0.10 0.51 0.43
trade_4 R2 0.04 -0.22 -0.19 -0.05 -0.10 0.02 0.51 0.55 0.30 0.31 0.32 -3.09 -2.28 0.08 0.44 0.38
trade_5 R2 0.04 -0.21 -0.18 -0.05 -0.13 0.01 0.47 0.50 0.26 0.26 0.22 -21.77 0.27 0.07 0.40 0.35
trade_6 R2 0.03 -0.25 -0.19 -0.13 -0.10 0.01 0.44 0.45 0.24 0.24 0.23 0.01 -25.79 0.06 0.37 0.34
trade_1 HL 53.6 56.3 57.6 62.0 61.8 43.9 83.3 87.4 81.5 88.1 90.1 90.1 88.8 64.4 92.1 86.5
trade_2 HL 29.5 29.5 29.2 32.3 32.1 23.3 42.5 45.6 42.5 46.5 46.9 46.8 46.2 34.2 48.5 45.8
trade_3 HL 18.9 19.4 19.3 21.3 20.7 14.3 27.2 30.7 28.3 30.8 31.1 30.8 29.8 22.6 32.3 30.7
trade_4 HL 13.8 14.6 14.2 15.9 15.7 10.2 20.2 23.4 21.5 23.1 23.2 22.7 22.4 17.0 24.3 23.3
trade_5 HL 11.4 11.9 11.7 12.8 12.9 8.1 16.3 19.1 17.5 18.9 18.9 18.4 17.7 13.9 19.8 19.0
trade_6 HL 9.2 9.7 9.9 10.4 10.7 6.6 13.4 15.9 14.6 15.6 15.5 15.1 14.6 11.5 16.4 15.8
trade_1 HL_SR 5.41 6.75 6.68 6.96 7.02 6.12 7.75 7.77 8.07 8.37 8.38 8.31 8.39 6.89 8.35 7.99
trade_1 short -1.6 -3.7 -1.3 0.8 1.0 2.4 12.2 10.2 8.5 10.1 10.0 12.2 13.0 2.5 12.9 11.3
trade_1 long 1.2 0.1 -1.1 2.6 1.7 5.4 15.0 14.6 11.7 13.4 14.3 14.0 15.0 4.5 15.7 13.9
trade_1 LS -0.3 -3.6 -2.4 3.4 2.7 7.9 27.3 24.7 20.2 23.5 24.2 26.2 28.0 7.0 28.6 25.2
trade_2 LS 0.1 -3.4 -3.7 0.1 -0.2 3.3 16.1 15.1 10.8 12.6 12.7 14.3 16.6 3.5 17.1 14.7
trade_3 LS -0.1 -3.5 -3.5 -1.0 -1.7 2.0 11.9 11.4 6.5 8.8 9.0 9.6 10.5 2.4 12.0 10.2
trade_4 LS 0.1 -2.8 -3.2 -0.9 -1.7 1.0 9.7 9.1 5.1 6.4 7.2 7.0 9.2 1.7 9.7 8.3
trade_5 LS 0.2 -2.3 -3.3 -1.4 -1.3 0.4 9.5 8.6 3.9 4.7 5.6 6.2 7.9 1.4 8.3 7.2
trade_6 LS 0.1 -2.6 -2.7 -1.2 -1.7 0.1 9.0 8.4 3.3 4.2 4.7 6.1 6.9 0.8 7.6 6.3
trade_1 LS_SR -0.10 -0.84 -0.53 0.88 0.65 3.06 6.72 5.59 5.63 5.86 5.99 6.71 7.14 2.17 7.69 7.85
trade_1 alpha -0.4 -3.2 -2.3 3.6 2.7 7.9 27.3 25.2 20.5 23.8 24.6 26.7 28.3 7.2 29.0 25.4
latency_1 R2 0.09 -0.14 -0.09 0.05 0.04 0.07 0.85 0.95 0.54 0.67 0.71 0.65 0.70 0.14 0.77 0.60
latency_1 HL 47.0 50.2 50.5 54.8 54.4 39.9 75.1 79.3 73.6 79.6 81.5 81.4 80.6 57.5 83.9 78.5
latency_1 HL_SR 5.17 6.68 6.82 7.03 7.12 6.24 7.93 7.99 8.34 8.40 8.53 8.63 8.38 6.98 8.49 8.20
latency_1 LS 0.8 -1.8 -1.2 4.6 3.5 8.2 26.9 25.1 21.0 23.1 24.4 25.4 27.9 8.4 28.5 25.1
latency_1 LS_SR 0.25 -0.36 -0.27 1.17 0.94 3.35 7.24 5.59 4.98 5.87 6.66 6.29 7.10 2.81 7.72 8.08
mid_1 R2 0.00 -0.12 -0.11 -0.02 -0.01 0.05 0.56 0.48 0.28 0.37 0.17 0.08 -0.46 0.07 0.43 0.31
mid_2 R2 0.00 -0.20 -0.21 -0.05 -0.07 0.02 0.48 0.39 0.23 0.28 0.29 0.00 0.02 0.06 0.36 0.28
mid_3 R2 0.00 -0.20 -0.21 -0.05 -0.13 0.01 0.39 0.36 0.19 -0.63 0.13 0.17 -293.67 0.04 0.31 0.25
mid_4 R2 0.00 -0.19 -0.20 -0.12 -0.12 0.01 0.37 0.32 0.16 0.17 0.05 -0.82 -1.09 0.04 0.28 0.24
mid_5 R2 0.00 -0.16 -0.27 -0.14 -0.13 0.00 0.35 0.31 0.14 0.16 0.02 0.14 -1.07 0.03 0.27 0.24
mid_6 R2 0.00 -0.21 -0.25 -0.14 -0.14 0.00 0.33 0.31 0.14 -0.06 0.12 -549.61 -0.08 0.04 0.27 0.24
mid_1 HL 9.9 42.5 43.7 47.7 48.3 37.8 67.7 73.8 68.9 73.7 75.0 75.5 74.5 49.8 78.0 73.9
mid_2 HL 4.7 22.1 22.4 24.4 24.3 18.8 35.4 39.2 36.4 39.2 39.9 39.9 38.9 25.7 41.7 39.4
mid_3 HL 3.2 14.8 14.7 16.8 16.5 11.4 23.3 26.9 24.6 26.4 26.5 26.2 25.6 17.4 28.0 26.6
mid_4 HL 3.0 11.7 11.6 12.6 12.6 8.3 17.3 20.5 18.5 20.3 20.2 19.9 18.9 13.5 21.3 20.2
mid_5 HL 2.3 9.2 9.2 10.1 10.1 6.2 14.1 16.8 14.8 16.2 16.1 15.5 14.8 10.8 17.1 16.2
mid_6 HL 1.5 7.8 7.8 8.7 8.7 5.0 11.6 14.1 12.5 13.7 13.3 12.9 12.4 9.0 14.4 13.6
mid_1 LS 6.3 3.1 3.7 13.0 9.7 12.0 28.2 30.1 26.3 28.5 29.8 31.8 34.1 18.3 34.0 32.4
mid_2 LS 3.6 -1.6 -1.4 2.7 2.8 5.8 15.8 18.1 14.2 15.1 16.1 17.3 19.2 8.4 19.2 18.2
mid_3 LS 1.9 -2.4 -2.1 0.5 0.1 3.1 11.4 13.7 8.8 9.9 10.5 12.0 14.4 5.1 14.1 12.9
mid_4 LS 1.1 -2.1 -2.5 -0.2 -0.3 1.7 10.2 11.4 6.4 8.1 8.5 9.6 11.8 3.6 11.6 10.6
mid_5 LS 1.1 -2.8 -2.4 -0.3 -0.7 1.0 10.0 10.5 5.1 6.5 7.2 7.3 9.8 2.5 9.8 9.0
mid_6 LS 0.8 -2.2 -2.2 -1.0 -0.8 0.6 8.9 9.6 3.8 5.6 5.7 6.6 7.9 2.1 8.7 7.6
mid_1 LS_SR 0.92 0.79 0.84 1.60 2.37 4.32 7.87 6.75 6.90 7.60 6.36 6.92 6.36 3.89 8.19 7.70
"""


def model_values() -> dict[tuple[str, str], dict[str, float]]:
    """``MODEL_TABLE`` as a dictionary by (target_horizon, metric) and model."""
    rows = [line.split() for line in MODEL_TABLE.strip().splitlines()]
    return {
        (row[0], row[1]): dict(zip(MODEL_COLUMNS, map(float, row[2:]), strict=True))
        for row in rows
    }


# Conditional tercile sorts of the GBT sign strategy (Tables 7-11). Rows: "<variable> <metric>
# T1 T2 T3 T3-T1" at five minutes, then T3-T1 at 10, 15, 20, 25 and 30 minutes, in percent.
# For Release and News the groups are none / pre-day / release and none / unidentified / identified.
CONDITIONAL_TABLE = """
PriceImpactLag R2 0.95 1.29 1.18 0.23 0.20 0.16 0.15 0.14 0.14
PriceImpactLag LS 24.07 18.69 30.47 6.41 4.23 2.78 2.56 2.86 2.51
ITI_13D R2 0.73 0.53 0.49 -0.24 -0.19 -0.15 -0.12 -0.09 -0.06
ITI_13D LS 15.82 15.98 17.69 1.87 0.11 0.08 -0.23 0.16 -0.22
ITI_impatient R2 0.79 0.52 0.43 -0.36 -0.28 -0.22 -0.19 -0.17 -0.13
ITI_impatient LS 16.17 15.99 17.58 1.41 0.60 0.61 0.46 0.65 0.15
ITI_short R2 0.79 0.53 0.44 -0.35 -0.25 -0.18 -0.15 -0.11 -0.09
ITI_short LS 15.08 16.64 17.80 2.72 2.19 1.51 0.87 0.85 0.47
QIDRes R2 0.29 0.29 0.32 0.03 0.04 0.03 0.04 0.05 0.07
QIDRes LS 13.57 16.04 17.43 3.86 2.45 1.54 1.06 0.38 1.30
MIA R2 0.27 0.31 0.36 0.09 0.06 0.05 0.04 0.05 0.05
MIA LS 14.65 17.66 19.95 5.30 1.86 1.44 1.56 0.96 1.62
CPIE_PIN R2 0.30 0.19 0.25 -0.05 0.00 0.04 0.07 0.11 0.14
CPIE_PIN LS 15.08 13.60 17.08 2.01 0.64 1.13 0.62 1.05 1.16
CPIE_DY R2 0.27 0.20 0.27 -0.01 0.04 0.05 0.07 0.09 0.11
CPIE_DY LS 15.02 13.88 17.46 2.44 1.45 1.47 1.53 1.37 0.96
RealizedSpreadLag R2 0.88 0.46 1.48 0.60 0.32 0.25 0.23 0.23 0.21
RealizedSpreadLag LS 20.08 12.04 41.85 21.77 10.42 6.29 4.45 3.41 3.78
SD_ShImb R2 1.20 0.76 1.20 0.00 0.31 0.46 0.53 0.60 0.68
SD_ShImb LS 12.73 20.37 41.62 28.89 17.75 14.12 11.40 11.39 11.29
HFOIV R2 0.11 0.26 0.32 0.21 0.18 0.21 0.23 0.26 0.31
HFOIV LS 8.59 15.90 24.91 16.32 9.40 6.23 5.01 4.47 4.45
OrdImb_Sh_Total R2 1.57 0.75 1.02 -0.56 -0.35 -0.20 -0.15 -0.11 -0.11
OrdImb_Sh_Total long 12.92 10.04 21.70 8.78 2.23 1.27 0.16 -0.26 -0.67
OrdImb_Sh_Total short 19.99 7.97 5.61 -14.38 -7.41 -4.87 -4.28 -3.95 -3.87
OrdImb_Sh_Total LS 32.90 18.01 27.31 -5.60 -5.19 -3.60 -4.12 -4.21 -4.54
lagRet1 R2 1.24 0.27 1.29 0.04 0.17 0.25 0.28 0.28 0.28
lagRet1 long 15.99 7.29 22.04 6.05 0.01 -1.13 -1.09 -1.93 -2.22
lagRet1 short 21.13 6.43 9.39 -11.74 -5.03 -4.81 -3.96 -4.06 -3.89
lagRet1 LS 37.12 13.72 31.43 -5.69 -5.02 -5.94 -5.06 -5.99 -6.11
Size R2 1.42 0.35 0.12 -1.30 -1.03 -0.95 -0.92 -0.91 -0.93
Size LS 51.00 17.01 7.12 -43.88 -25.70 -18.70 -14.93 -14.13 -13.18
PriceDelay1 R2 0.51 0.80 1.45 0.93 0.78 0.75 0.73 0.74 0.76
PriceDelay1 LS 15.50 20.54 35.05 19.55 13.44 9.76 8.29 8.29 8.04
Coverage R2 1.21 0.41 0.21 -1.00 -0.78 -0.70 -0.67 -0.65 -0.65
Coverage LS 36.35 17.95 13.42 -22.93 -13.96 -10.71 -8.40 -8.62 -8.57
EffectiveSpread R2 -0.13 0.09 1.50 1.63 1.22 1.09 1.05 1.03 1.05
EffectiveSpread LS 3.82 14.55 62.27 58.45 32.83 23.05 17.98 16.51 15.39
RelSpreadSum_all R2 0.08 0.42 1.48 1.40 1.10 1.01 0.97 0.94 0.95
RelSpreadSum_all LS 10.24 20.95 43.41 33.17 21.00 16.29 13.04 12.54 12.14
SD_EffSpread R2 -0.04 0.14 1.51 1.55 1.17 1.05 1.00 0.98 0.99
SD_EffSpread LS 3.74 12.77 54.59 50.85 29.72 21.18 16.84 15.69 14.63
Illiq_Amihud R2 0.07 0.26 1.52 1.45 1.03 0.88 0.75 0.67 0.67
Illiq_Amihud LS 4.81 14.38 56.63 51.82 27.41 19.18 14.74 13.14 12.54
Price R2 1.39 0.53 0.39 -1.00 -0.88 -0.84 -0.82 -0.83 -0.85
Price LS 54.35 12.41 6.82 -47.53 -26.83 -18.65 -14.27 -12.79 -12.10
Sec_RV R2 -0.14 0.13 1.41 1.55 1.20 1.10 1.06 1.07 1.10
Sec_RV LS 3.85 13.19 59.40 55.55 31.75 22.67 18.01 16.54 15.29
IdioVol R2 -0.06 0.30 1.35 1.41 1.13 1.07 1.06 1.08 1.13
IdioVol LS 6.21 16.70 52.56 46.35 27.51 20.37 16.37 15.28 14.12
Realized_Jump R2 0.66 0.35 1.43 0.77 0.67 0.63 0.62 0.61 0.62
Realized_Jump LS 17.05 12.76 43.96 26.91 16.45 12.41 10.29 9.39 8.61
OrdImb_Sh_RetailSubpenny R2 1.22 1.16 0.96 -0.26 -0.18 -0.12 -0.09 -0.06 -0.06
OrdImb_Sh_RetailSubpenny long 10.27 14.21 17.32 7.05 4.16 3.11 2.74 2.54 2.12
OrdImb_Sh_RetailSubpenny short 13.98 10.41 7.55 -6.42 -4.51 -3.64 -3.60 -3.17 -3.18
OrdImb_Sh_RetailSubpenny LS 24.24 24.62 24.87 0.63 -0.35 -0.54 -0.86 -0.63 -1.06
OrdImb_Num_RetailSubpenny R2 1.25 1.16 0.96 -0.28 -0.12 -0.02 0.02 0.06 0.07
OrdImb_Num_RetailSubpenny long 10.78 12.78 18.61 7.83 4.16 2.99 2.70 2.29 2.00
OrdImb_Num_RetailSubpenny short 14.22 9.59 7.64 -6.58 -4.44 -3.30 -2.65 -2.25 -1.88
OrdImb_Num_RetailSubpenny LS 25.00 22.37 26.25 1.25 -0.28 -0.31 0.05 0.05 0.11
OrdImb_Sh_RetailQMid R2 1.35 1.08 0.95 -0.40 -0.27 -0.18 -0.14 -0.11 -0.10
OrdImb_Sh_RetailQMid long 7.57 14.02 21.02 13.45 6.89 5.75 4.37 3.56 3.00
OrdImb_Sh_RetailQMid short 17.71 10.28 3.97 -13.74 -8.76 -6.19 -5.22 -5.11 -5.16
OrdImb_Sh_RetailQMid LS 25.28 24.30 24.99 -0.29 -1.87 -0.45 -0.85 -1.54 -2.16
OrdImb_Num_RetailQMid R2 1.33 1.14 0.92 -0.41 -0.21 -0.10 -0.05 0.00 0.00
OrdImb_Num_RetailQMid long 7.57 12.30 22.44 14.86 7.02 5.42 4.36 3.48 2.80
OrdImb_Num_RetailQMid short 17.80 9.87 3.84 -13.95 -8.62 -5.61 -4.02 -3.90 -3.91
OrdImb_Num_RetailQMid LS 25.37 22.17 26.28 0.91 -1.60 -0.18 0.34 -0.42 -1.11
Release R2 0.90 0.46 0.40 -0.50 -0.30 -0.22 -0.16 -0.12 -0.09
Release LS 24.00 9.37 6.90 -17.10 -10.56 -7.34 -5.68 -5.88 -5.27
News LS 13.61 9.71 4.46 -9.15 -5.48 -3.73 -2.90 -2.27 -1.85
"""

# T3-T1 differentials on five-minute midquote returns (Table 15), in percent.
MIDQUOTE_CONDITIONAL_TABLE = """
PriceImpactLag R2 0.10 LS 12.99
ITI_13D R2 -0.03 LS 2.81
ITI_impatient R2 -0.11 LS 0.50
ITI_short R2 -0.10 LS 3.87
QIDRes R2 -0.03 LS 5.02
MIA R2 0.08 LS 6.28
CPIE_PIN R2 -0.01 LS 3.66
CPIE_DY R2 0.01 LS 5.70
RealizedSpreadLag R2 0.04 LS 19.65
SD_ShImb R2 0.47 LS 45.66
HFOIV R2 0.10 LS 21.89
Size R2 -0.61 LS -57.73
PriceDelay1 R2 0.41 LS 27.56
Coverage R2 -0.44 LS -32.40
Release R2 -0.19 LS -7.43
News LS -7.18
EffectiveSpread R2 0.72 LS 70.01
RelSpreadSum_all R2 0.49 LS 42.36
SD_EffSpread R2 0.61 LS 60.90
Illiq_Amihud R2 0.55 LS 60.34
Price R2 -0.58 LS -56.65
Sec_RV R2 0.70 LS 64.34
IdioVol R2 0.68 LS 58.53
Realized_Jump R2 0.35 LS 36.00
OrdImb_Sh_Total R2 -0.20 long -5.69 short 0.63 LS -5.07
lagRet1 R2 0.01 long -13.44 short 7.86 LS -5.58
OrdImb_Sh_RetailSubpenny R2 -0.09 long 3.07 short -1.45 LS 1.62
OrdImb_Num_RetailSubpenny R2 -0.04 long 2.78 short 1.02 LS 3.80
OrdImb_Sh_RetailQMid R2 -0.13 long 4.44 short -4.63 LS -0.19
OrdImb_Num_RetailQMid R2 -0.10 long 2.75 short -2.13 LS 0.62
"""

CONDITIONAL_COLUMNS = ("T1", "T2", "T3", "d1", "d2", "d3", "d4", "d5", "d6")


def conditional_values() -> dict[tuple[str, str], dict[str, float]]:
    """``CONDITIONAL_TABLE`` by (variable, metric); ``d<h>`` is T3-T1 at h intervals."""
    rows = [line.split() for line in CONDITIONAL_TABLE.strip().splitlines()]
    return {
        (row[0], row[1]): dict(zip(CONDITIONAL_COLUMNS, map(float, row[2:]), strict=True))
        for row in rows
    }


def midquote_conditional_values() -> dict[tuple[str, str], float]:
    """``MIDQUOTE_CONDITIONAL_TABLE`` by (variable, metric)."""
    values = {}
    for line in MIDQUOTE_CONDITIONAL_TABLE.strip().splitlines():
        variable, *pairs = line.split()
        for metric, value in zip(pairs[::2], pairs[1::2], strict=True):
            values[(variable, metric)] = float(value)
    return values

