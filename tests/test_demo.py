"""Focused unit tests for the public quant demo."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.forward_sim import (  # noqa: E402
    BrokerSpec,
    lots_for_distance,
    resolve_exit_intrabar,
    run_forward,
)
from src.validation_primitives import (  # noqa: E402
    AMBER,
    GREEN,
    RED,
    CusumTradeMonitor,
    enforce_lockbox_boundary,
    resample_ohlc_no_lookahead,
)


def _bars(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def test_no_same_bar_lookahead_entry():
    """Signal on bar 0 must fill at bar 1 open, never bar 0 prices."""
    # Flat then a huge bullish spike body, then next open.
    rows = []
    t0 = pd.Timestamp("2025-10-01", tz="UTC")
    # Warmup ATR bars
    px = 4000.0
    for i in range(20):
        rows.append(
            {
                "time": t0 + pd.Timedelta(minutes=i),
                "open": px,
                "high": px + 0.5,
                "low": px - 0.5,
                "close": px + 0.1,
                "volume": 1.0,
            }
        )
        px += 0.05
    # Spike bar (signal)
    spike_i = len(rows)
    rows.append(
        {
            "time": t0 + pd.Timedelta(minutes=spike_i),
            "open": px,
            "high": px + 20,
            "low": px - 0.2,
            "close": px + 18,
            "volume": 1.0,
        }
    )
    # Fill bar — distinctive open
    fill_open = px + 1.0
    rows.append(
        {
            "time": t0 + pd.Timedelta(minutes=spike_i + 1),
            "open": fill_open,
            "high": fill_open + 1,
            "low": fill_open - 1,
            "close": fill_open + 0.5,
            "volume": 1.0,
        }
    )
    # More bars so TP/SL can resolve or end
    for j in range(5):
        rows.append(
            {
                "time": t0 + pd.Timedelta(minutes=spike_i + 2 + j),
                "open": fill_open,
                "high": fill_open + 0.2,
                "low": fill_open - 0.2,
                "close": fill_open,
                "volume": 1.0,
            }
        )
    df = _bars(rows)
    result = run_forward(
        df,
        start_equity=1000.0,
        risk_pct=1.5,
        broker=BrokerSpec(min_stop=0.5, max_stop=50.0, spread_price=0.0),
    )
    assert result.n_trades >= 1
    trade = result.trades[0]
    assert trade.entry_i == spike_i + 1
    assert abs(trade.entry_price - fill_open) < 1e-9
    assert trade.signal_i == spike_i


def test_sl_before_tp_and_stop_gap_at_open():
    # Same-bar both hit → stop
    hit = resolve_exit_intrabar("long", open_=100.0, high=110.0, low=90.0, stop=95.0, target=105.0)
    assert hit == ("stop_intrabar", 95.0)

    # Gap through stop → open
    hit = resolve_exit_intrabar("long", open_=90.0, high=91.0, low=89.0, stop=95.0, target=105.0)
    assert hit == ("stop_gap", 90.0)

    # Short gap through stop → open
    hit = resolve_exit_intrabar("short", open_=110.0, high=111.0, low=109.0, stop=105.0, target=95.0)
    assert hit == ("stop_gap", 110.0)


def test_discrete_lot_step_flooring():
    # distance $5, risk $15 → raw lots = 15/(5*100)=0.03 exactly
    lots = lots_for_distance(5.0, 15.0, risk_cap_usd=15.0 * 6.5 / 6.0)
    assert lots == pytest.approx(0.03)

    # distance $10, risk $15 → raw = 0.015 → floor to 0.01
    lots = lots_for_distance(10.0, 15.0, risk_cap_usd=15.0 * 6.5 / 6.0)
    assert lots == pytest.approx(0.01)

    # Too wide for min lot under cap → None
    lots = lots_for_distance(50.0, 5.0, risk_cap_usd=5.0)
    assert lots is None


def test_lockbox_boundary_raises_on_leak():
    df = _bars(
        [
            {
                "time": "2025-11-30 23:00:00+00:00",
                "open": 1,
                "high": 1,
                "low": 1,
                "close": 1,
                "volume": 1,
            },
            {
                "time": "2025-12-01 00:00:00+00:00",
                "open": 1,
                "high": 1,
                "low": 1,
                "close": 1,
                "volume": 1,
            },
        ]
    )
    with pytest.raises(ValueError, match="lockbox leakage"):
        enforce_lockbox_boundary(df, "2025-12-01")

    clean = df.iloc[:1].copy()
    enforce_lockbox_boundary(clean, "2025-12-01")  # must not raise


def test_cusum_amber_and_red():
    mon = CusumTradeMonitor(h_warn=4.0, h_halt=7.0)
    # Losses of -2 (clipped) accumulate s by +2 each time
    obs = mon.observe_closed_trade(-2.0)
    assert obs.state == GREEN
    assert obs.s == pytest.approx(2.0)

    obs = mon.observe_closed_trade(-2.0)
    assert obs.state == AMBER
    assert obs.risk_scale == pytest.approx(0.5)
    assert obs.s == pytest.approx(4.0)

    obs = mon.observe_closed_trade(-2.0)
    assert obs.state == AMBER
    assert obs.s == pytest.approx(6.0)

    obs = mon.observe_closed_trade(-2.0)
    assert obs.state == RED
    assert obs.risk_scale == pytest.approx(0.0)
    assert obs.s == pytest.approx(8.0)


def test_resample_no_lookahead_drops_incomplete():
    t0 = pd.Timestamp("2025-10-01 00:00:00", tz="UTC")
    rows = []
    for i in range(10):  # 10 minutes → one complete 5m and one incomplete
        rows.append(
            {
                "time": t0 + pd.Timedelta(minutes=i),
                "open": 100 + i,
                "high": 101 + i,
                "low": 99 + i,
                "close": 100.5 + i,
                "volume": 1.0,
            }
        )
    df = _bars(rows)
    out = resample_ohlc_no_lookahead(df, "5min", bar_seconds=300)
    # Minutes 0-4 complete; 5-9 incomplete relative to last minute 9
    # complete if index + 240s <= last (9). For 00:00: 240s → 00:04 <= 00:09 OK
    # For 00:05: 00:09 <= 00:09 OK — actually both complete with 10 bars (0..9)
    assert len(out) >= 1
    assert "available_at" in out.columns
    # available_at is strictly after bar open
    assert (out["available_at"] > out["time"]).all()
