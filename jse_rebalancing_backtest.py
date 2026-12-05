import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt


# ==============================================================================
# CONFIGURATION
# ==============================================================================
START_FETCH = "2017-11-01"
BACKTEST_START = "2018-01-01"
END_DATE = "2026-11-22"

INITIAL_CAPITAL = 10_000.0   # R10,000 starting account for both A and B
FIXED_NOTIONAL = 10_000.0    # Version A trades exactly R10,000 per quarter

LOOKBACK_DAYS = 20
TOP_N = 5
ENTRY_OFFSET = -5            # T-5 Close
EXIT_OFFSET = 5              # T+5 Close
SIGNAL_LAG = 0               # Rank strictly using closes up to T-5 Close
COST_PER_SIDE = 0.0025       # 25 bps per side (50 bps round-trip)

EXCLUDE_QUARTERS = {"2020Q1"}

JSE_TOP40_UNIVERSE = [
    "NPN.JO", "PRX.JO", "CFR.JO", "BTI.JO", "BHG.JO", "AGL.JO", "GLN.JO",
    "FSR.JO", "SBK.JO", "CPI.JO", "ABG.JO", "NED.JO", "SLM.JO", "DSY.JO",
    "SHP.JO", "BID.JO", "BVT.JO", "CLS.JO", "WHL.JO", "MRP.JO", "TBS.JO",
    "PPH.JO", "TRU.JO", "VOD.JO", "MTN.JO", "SOL.JO", "S32.JO", "KIO.JO",
    "EXX.JO", "GFI.JO", "ANG.JO", "HAR.JO", "IMP.JO", "SSW.JO", "NPH.JO",
    "MNP.JO", "INL.JO", "INP.JO", "REM.JO", "APN.JO", "NRP.JO", "OUT.JO",
    "RNI.JO", "GRT.JO"
]


# ==============================================================================
# DATA & SCHEDULE
# ==============================================================================
def fetch_jse_closes(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    print(f"[+] Downloading daily Close data for {len(tickers)} JSE tickers...")
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned an empty dataset.")

    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"].copy()
    else:
        closes = raw[["Close"]].copy()
        closes.columns = tickers[:1]

    closes.index = pd.to_datetime(closes.index).tz_localize(None)
    closes = closes.sort_index().dropna(axis=1, how="all")
    print(f"[+] Loaded {closes.shape[1]} valid JSE tickers across {closes.shape[0]} rows.")
    return closes


def rank_bottom_n(closes: pd.DataFrame, trading_dates: pd.DatetimeIndex, signal_idx: int, entry_idx: int) -> list[str]:
    lookback_window = closes.iloc[signal_idx - LOOKBACK_DAYS : signal_idx + 1]
    assert lookback_window.index[-1] <= trading_dates[entry_idx], "Look-ahead bias detected!"

    mom_candidates = {}
    for ticker in closes.columns:
        series = lookback_window[ticker]
        p_now = series.iloc[-1]
        p_then = series.iloc[0]

        if pd.isna(p_now) or pd.isna(p_then) or p_now <= 0 or p_then <= 0:
            continue
        if series.notna().sum() < LOOKBACK_DAYS - 1:
            continue

        day_rets = series.pct_change().dropna()
        if (day_rets > 4.0).any() or (day_rets < -0.90).any():
            continue

        mom_candidates[ticker] = (p_now / p_then) - 1.0

    if len(mom_candidates) < TOP_N:
        return []

    ranked = sorted(mom_candidates.items(), key=lambda x: x[1])
    return [t for t, _ in ranked[:TOP_N]]


def build_schedule(closes: pd.DataFrame) -> tuple[list[dict], pd.DatetimeIndex]:
    valid_counts = closes.notna().sum(axis=1)
    trading_dates = closes.index[valid_counts >= 15].sort_values()
    closes = closes.loc[trading_dates]

    periods = pd.PeriodIndex(trading_dates, freq="Q")
    unique_quarters = periods.unique()
    last_available_date = trading_dates[-1]

    schedule = []
    for q_period in unique_quarters:
        q_str = str(q_period)
        if q_str in EXCLUDE_QUARTERS:
            continue

        q_dates = trading_dates[periods == q_period]
        q_end_date = q_dates[-1]
        cal_q_end = q_period.end_time.normalize()

        if last_available_date < cal_q_end - pd.Timedelta(days=5):
            continue
        if q_end_date < cal_q_end - pd.Timedelta(days=7):
            continue

        q_end_idx = trading_dates.get_loc(q_end_date)
        entry_idx = q_end_idx + ENTRY_OFFSET
        signal_idx = entry_idx - SIGNAL_LAG
        exit_idx = q_end_idx + EXIT_OFFSET

        if signal_idx < LOOKBACK_DAYS or exit_idx >= len(trading_dates):
            continue
        if trading_dates[entry_idx] < pd.Timestamp(BACKTEST_START):
            continue

        bottom5 = rank_bottom_n(closes, trading_dates, signal_idx, entry_idx)
        if not bottom5:
            continue

        schedule.append({
            "Quarter": q_str,
            "Entry_Idx": entry_idx,
            "Exit_Idx": exit_idx,
            "Entry_Date": trading_dates[entry_idx],
            "Exit_Date": trading_dates[exit_idx],
            "Tickers": bottom5,
        })

    return schedule, trading_dates


# ==============================================================================
# POSITION SIZING SIMULATION
# ==============================================================================
def simulate_sizing(
    closes: pd.DataFrame,
    trading_dates: pd.DatetimeIndex,
    schedule: list[dict],
    compounded: bool,
    initial_capital: float = INITIAL_CAPITAL,
    fixed_notional: float = FIXED_NOTIONAL,
    cost_per_side: float = COST_PER_SIDE,
):
    closes = closes.loc[trading_dates]
    daily_equity = pd.Series(initial_capital, index=trading_dates, dtype=float)
    current_eq = initial_capital
    records = []

    for item in schedule:
        entry_idx = item["Entry_Idx"]
        exit_idx = item["Exit_Idx"]
        tickers = item["Tickers"]

        hold_slice = closes.loc[trading_dates[entry_idx : exit_idx + 1], tickers].copy()
        hold_slice = hold_slice.ffill(limit=2)

        # Position size: 100% of current equity (Compounded) vs Fixed R10,000 (Constant Dollar)
        deployed_notional = current_eq if compounded else fixed_notional
        idle_cash = current_eq - deployed_notional
        leg_alloc = deployed_notional / len(tickers)

        valid_p0 = {}
        unallocated_legs = 0.0
        for t in tickers:
            p0 = hold_slice[t].iloc[0]
            if pd.notna(p0) and p0 > 0:
                valid_p0[t] = p0
            else:
                valid_p0[t] = None
                unallocated_legs += leg_alloc

        unallocated_total = idle_cash + unallocated_legs
        traded_notional = deployed_notional - unallocated_legs

        # Entry friction on deployed notional at Close[entry_idx]
        daily_equity.iloc[entry_idx] = max(0.0, unallocated_total + traded_notional * (1.0 - cost_per_side))

        for step in range(1, len(hold_slice)):
            idx_pos = entry_idx + step
            port_val = unallocated_total
            for t in tickers:
                p0 = valid_p0[t]
                if p0 is None:
                    continue
                pt = hold_slice[t].iloc[step]
                ratio = pt / p0
                if step < len(hold_slice) - 1:
                    leg_val = leg_alloc * (1.0 - cost_per_side) * ratio
                else:
                    leg_val = leg_alloc * (1.0 - cost_per_side) * ratio * (1.0 - cost_per_side)
                port_val += leg_val

            daily_equity.iloc[idx_pos] = max(0.0, port_val)

        end_eq = daily_equity.iloc[exit_idx]
        if exit_idx + 1 < len(daily_equity):
            daily_equity.iloc[exit_idx + 1 :] = end_eq

        zar_pnl = end_eq - current_eq
        q_port_ret = (end_eq / current_eq) - 1.0 if current_eq > 0 else 0.0
        current_eq = end_eq

        records.append({
            "Quarter": item["Quarter"],
            "Entry": item["Entry_Date"].strftime("%Y-%m-%d"),
            "Exit": item["Exit_Date"].strftime("%Y-%m-%d"),
            "Size_R": deployed_notional,
            "PnL_R": zar_pnl,
            "Port_Ret_%": q_port_ret * 100.0,
            "Equity_R": current_eq,
        })

    daily_equity = daily_equity.loc[daily_equity.index >= pd.Timestamp(BACKTEST_START)]
    return daily_equity, pd.DataFrame(records)


def compute_metrics(daily_equity: pd.Series, qdf: pd.DataFrame) -> dict:
    daily_rets = daily_equity.pct_change().dropna()
    start_eq = daily_equity.iloc[0]
    end_eq = daily_equity.iloc[-1]

    total_ret = (end_eq / start_eq) - 1.0
    years = (daily_equity.index[-1] - daily_equity.index[0]).days / 365.25
    cagr = ((end_eq / start_eq) ** (1.0 / years) - 1.0) if (years > 0 and end_eq > 0) else 0.0

    d_std = daily_rets.std(ddof=1)
    sharpe_daily = (daily_rets.mean() / d_std) * np.sqrt(252) if d_std > 0 else 0.0

    q_rets = qdf["Port_Ret_%"].values / 100.0
    q_std = float(np.std(q_rets, ddof=1)) if len(q_rets) > 1 else 0.0
    sharpe_q = (float(np.mean(q_rets)) / q_std) * np.sqrt(4) if q_std > 0 else 0.0

    peak_eq = daily_equity.cummax()
    dd_pct = (daily_equity / peak_eq) - 1.0
    dd_zar = daily_equity - peak_eq

    mdd_pct = abs(dd_pct.min()) * 100.0
    mdd_zar = abs(dd_zar.min())

    return {
        "Quarters": len(qdf),
        "Start_R": start_eq,
        "End_R": end_eq,
        "Net_Profit_R": end_eq - start_eq,
        "Total_Ret_%": total_ret * 100.0,
        "CAGR_%": cagr * 100.0,
        "Sharpe_Daily": sharpe_daily,
        "Sharpe_Quarterly": sharpe_q,
        "Max_DD_%": mdd_pct,
        "Max_DD_R": mdd_zar,
        "DD_Series_%": dd_pct * 100.0,
    }


def main():
    closes = fetch_jse_closes(JSE_TOP40_UNIVERSE, START_FETCH, END_DATE)
    schedule, trading_dates = build_schedule(closes)

    # Version A: Constant Dollar (R10,000 every quarter)
    eq_a, qdf_a = simulate_sizing(closes, trading_dates, schedule, compounded=False)
    m_a = compute_metrics(eq_a, qdf_a)

    # Version B: Compounded (100% of current equity every quarter)
    eq_b, qdf_b = simulate_sizing(closes, trading_dates, schedule, compounded=True)
    m_b = compute_metrics(eq_b, qdf_b)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 150)

    comp_df = pd.DataFrame([
        {
            "Version": "A: Constant R10,000",
            "Quarters": m_a["Quarters"],
            "Final_Equity_R": m_a["End_R"],
            "Net_Profit_R": m_a["Net_Profit_R"],
            "Total_Return_%": m_a["Total_Ret_%"],
            "CAGR_%": m_a["CAGR_%"],
            "Sharpe_Daily": m_a["Sharpe_Daily"],
            "Sharpe_Qtr": m_a["Sharpe_Quarterly"],
            "Max_DD_%": -m_a["Max_DD_%"],
            "Max_DD_R": -m_a["Max_DD_R"],
        },
        {
            "Version": "B: 100% Compounded",
            "Quarters": m_b["Quarters"],
            "Final_Equity_R": m_b["End_R"],
            "Net_Profit_R": m_b["Net_Profit_R"],
            "Total_Return_%": m_b["Total_Ret_%"],
            "CAGR_%": m_b["CAGR_%"],
            "Sharpe_Daily": m_b["Sharpe_Daily"],
            "Sharpe_Qtr": m_b["Sharpe_Quarterly"],
            "Max_DD_%": -m_b["Max_DD_%"],
            "Max_DD_R": -m_b["Max_DD_R"],
        },
    ])

    print("\n" + "=" * 116)
    print("POSITION SIZING TEST — LONG BOTTOM 5 | T-5 -> T+5 | EX-2020Q1 (Start: R10,000 | 50 bps RT)")
    print("=" * 116)
    print(comp_df.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    merged_log = qdf_a[["Quarter", "Entry", "Exit"]].copy()
    merged_log["A_PnL_R"] = qdf_a["PnL_R"]
    merged_log["A_Equity_R"] = qdf_a["Equity_R"]
    merged_log["B_Size_R"] = qdf_b["Size_R"]
    merged_log["B_PnL_R"] = qdf_b["PnL_R"]
    merged_log["B_Equity_R"] = qdf_b["Equity_R"]

    print("\n" + "-" * 100)
    print("QUARTERLY EQUITY PROGRESSION: VERSION A (CONSTANT R10k) vs VERSION B (COMPOUNDED)")
    print("-" * 100)
    print(merged_log.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    # Two-panel Chart: Equity (ZAR) + Drawdown (%)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    ax1.plot(eq_a.index, eq_a.values, label="Version A: Constant R10,000", linewidth=2.0, linestyle="--")
    ax1.plot(eq_b.index, eq_b.values, label="Version B: 100% Compounded", linewidth=2.2)
    ax1.axhline(INITIAL_CAPITAL, color="black", linewidth=0.8, alpha=0.4)
    ax1.set_title("JSE Bottom 5 (T-5 -> T+5 | Ex-2020Q1): Constant R10,000 vs. 100% Compounded")
    ax1.set_ylabel("Portfolio Equity (ZAR)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")

    ax2.plot(m_a["DD_Series_%"].index, m_a["DD_Series_%"].values, label="Version A Drawdown (%)", linewidth=1.6, linestyle="--")
    ax2.plot(m_b["DD_Series_%"].index, m_b["DD_Series_%"].values, label="Version B Drawdown (%)", linewidth=1.8)
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower left")

    plt.tight_layout()
    plt.savefig("jse_compounding_test.png", dpi=150)
    print("\n[+] Saved chart to jse_compounding_test.png")
    plt.show()


if __name__ == "__main__":
    main()