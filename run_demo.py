#!/usr/bin/env python3
"""Run the sanitized XAUUSD M1 sample demo and write tables + charts to outputs/."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.forward_sim import (  # noqa: E402
    BrokerSpec,
    StrategySpec,
    result_to_row,
    run_forward,
    trades_to_frame,
)
from src.validation_primitives import enforce_lockbox_boundary  # noqa: E402

DATA = ROOT / "data" / "sample_xauusd_m1.parquet"
OUT = ROOT / "outputs"


def _print_table(df: pd.DataFrame, title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)
    print(df.to_string(index=False))
    print()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA)
    df["time"] = pd.to_datetime(df["time"], utc=True)

    # This sample month is entirely before a conventional lockbox cutoff.
    enforce_lockbox_boundary(df, "2025-12-01")

    first = df["time"].iloc[0]
    last = df["time"].iloc[-1]
    print(f"Sample: {DATA.name}")
    print(f"Bars:   {len(df):,}")
    print(f"UTC:    {first} → {last}")
    print(f"Bytes:  {DATA.stat().st_size:,}")
    print()
    print(
        "Assumptions: BID-only, next-bar open fill, SL-before-TP, "
        "stop-gap at open, discrete 0.01 lots, compound risk on realized balance."
    )
    print(
        "Status: ONE-MONTH SAMPLE — illustrative friction / sizing demo only. "
        "Not a sealed lockbox GO/NO-GO evaluation and not a multi-year claim."
    )

    strategy = StrategySpec(spike_body_mult=2.4, tp_r=3.0, confirm_break=True)
    base_broker = BrokerSpec(spread_price=0.02, slippage_price=0.0, commission_per_lot=0.0)

    # --- Risk comparison ---
    risk_rows = []
    curves = {}
    for risk in (1.0, 1.5, 2.0):
        result = run_forward(
            df,
            start_equity=1000.0,
            risk_pct=risk,
            compound=True,
            broker=base_broker,
            strategy=strategy,
        )
        risk_rows.append(result_to_row(result, label=f"{risk:g}% compound"))
        curves[risk] = result
        if abs(risk - 1.5) < 1e-9:
            trades_to_frame(result.trades).to_csv(OUT / "sample_trades.csv", index=False)

    risk_df = pd.DataFrame(risk_rows)
    risk_df.to_csv(OUT / "risk_comparison.csv", index=False)
    _print_table(risk_df, "Risk comparison — $1,000 start, compound, spread $0.02/oz")

    # --- Cost sensitivity at 1.5% ---
    cost_rows = []
    for spread in (0.02, 0.10, 0.20, 0.30, 0.40):
        broker = BrokerSpec(spread_price=spread, slippage_price=0.0, commission_per_lot=0.0)
        result = run_forward(
            df,
            start_equity=1000.0,
            risk_pct=1.5,
            compound=True,
            broker=broker,
            strategy=strategy,
        )
        cost_rows.append(
            result_to_row(
                result,
                label=f"spread ${spread:.2f}",
                all_in_per_oz=spread,
            )
        )
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(OUT / "cost_sensitivity.csv", index=False)
    _print_table(cost_df, "Cost sensitivity — 1.5% compound, all-in spread per oz")

    # --- Chart ---
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    for risk, result in curves.items():
        axes[0].plot(result.equity_curve, label=f"{risk:g}%", linewidth=1.2)
        peak = np.maximum.accumulate(result.equity_curve)
        dd = np.where(peak > 0, (peak - result.equity_curve) / peak * 100.0, 0.0)
        axes[1].plot(dd, label=f"{risk:g}%", linewidth=1.2)
    axes[0].set_title("Equity (bar-close mark-to-market)")
    axes[0].set_ylabel("USD")
    axes[0].legend(frameon=False)
    axes[0].grid(True, alpha=0.3)
    axes[1].set_title("Drawdown %")
    axes[1].set_ylabel("%")
    axes[1].set_xlabel("Bar index (M1 sample month)")
    axes[1].legend(frameon=False)
    axes[1].grid(True, alpha=0.3)
    fig.suptitle("XAUUSD M1 sample — spike 2.4 / 3R / compound (illustrative month)", fontsize=11)
    fig.savefig(OUT / "equity_and_drawdown.png", dpi=140)
    plt.close(fig)

    print("Wrote:")
    for name in (
        "risk_comparison.csv",
        "cost_sensitivity.csv",
        "sample_trades.csv",
        "equity_and_drawdown.png",
    ):
        path = OUT / name
        print(f"  {path.relative_to(ROOT)}  ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
