"""Anti-overfitting and causal data primitives (sanitized public demos).

Patterns adapted from private research work, rewritten as standalone teaching
code with no production paths, secrets, or sealed datasets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

K_DRIFT = 0.0
R_CLIP = 2.0
SHADOW_RECOVERY_R = 2.5

GREEN = "GREEN"
AMBER = "AMBER"
RED = "RED"

TIERS: dict[str, tuple[float, float]] = {
    "L3_Sensitive": (4.0, 7.0),
    "L3_Balanced": (5.0, 9.0),
    "L3_Conservative": (6.0, 12.0),
}


def enforce_lockbox_boundary(df: pd.DataFrame, cutoff_utc: str | pd.Timestamp) -> None:
    """Raise if any bar timestamp is on or after the sealed lockbox cutoff.

    Discovery / in-sample loaders must never ingest lockbox months. Call this
    after concatenating candidate frames and before any parameter search.
    """
    if "time" not in df.columns:
        raise KeyError("dataframe must contain a 'time' column")
    cutoff = pd.Timestamp(cutoff_utc)
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("UTC")
    else:
        cutoff = cutoff.tz_convert("UTC")
    times = pd.to_datetime(df["time"], utc=True)
    if times.isna().any():
        raise ValueError("time column contains NaT")
    leaked = times >= cutoff
    if bool(leaked.any()):
        first = times[leaked].iloc[0]
        n = int(leaked.sum())
        raise ValueError(
            f"lockbox leakage: {n} bar(s) on/after {cutoff.isoformat()}; "
            f"first leak at {first.isoformat()}"
        )


def resample_ohlc_no_lookahead(
    m1_df: pd.DataFrame,
    rule: str,
    *,
    bar_seconds: int | None = None,
) -> pd.DataFrame:
    """Left-labeled, closed-left OHLC resample with incomplete final bin dropped.

    A higher-timeframe bar is usable only after its last minute has closed.
    Availability for joins is therefore ``bar_open_time + bar_duration``.
    """
    work = m1_df.loc[:, ["time", "open", "high", "low", "close"]].copy()
    work["time"] = pd.to_datetime(work["time"], utc=True)
    work = work.sort_values("time").set_index("time")
    bars = (
        work.resample(rule, label="left", closed="left")
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
        )
        .dropna(subset=["open", "high", "low", "close"])
    )
    if bars.empty:
        return bars.reset_index()

    if bar_seconds is None:
        # Infer from pandas offset when possible; fall back to rule heuristics.
        try:
            delta = pd.tseries.frequencies.to_offset(rule)
            bar_seconds = int(pd.Timedelta(delta).total_seconds())
        except Exception:
            mapping = {"5min": 300, "15min": 900, "30min": 1800, "1h": 3600, "4h": 14400}
            bar_seconds = mapping.get(rule)
            if bar_seconds is None:
                raise ValueError(f"cannot infer bar_seconds for rule={rule!r}") from None

    last = work.index[-1]
    # Keep only bins whose last minute timestamp has already appeared.
    complete = bars.index + pd.Timedelta(seconds=bar_seconds - 60) <= last
    out = bars.loc[complete].copy()
    out["available_at"] = out.index + pd.Timedelta(seconds=bar_seconds)
    return out.reset_index().rename(columns={"index": "time"})


@dataclass(frozen=True)
class Observation:
    s: float
    state: str
    risk_scale: float
    shadow_cum_r: float
    shadow_trough: float
    shadow_recovery: float
    previous_state: str


class CusumTradeMonitor:
    """Closed-trade CUSUM degradation monitor (Layer-3 style).

    ``risk_scale`` returned by ``observe_closed_trade`` applies to the *next*
    entry. The trade just closed used the prior scale. RED is sticky until the
    shadow book recovers ``SHADOW_RECOVERY_R`` from its trough; recovery parks
    the statistic at ``h_warn`` so the next live entry is half risk.
    """

    def __init__(self, h_warn: float, h_halt: float):
        if not np.isfinite(h_warn) or not np.isfinite(h_halt) or not (0.0 < h_warn < h_halt):
            raise ValueError("thresholds must satisfy 0 < h_warn < h_halt")
        self.h_warn = float(h_warn)
        self.h_halt = float(h_halt)
        self.s = 0.0
        self.state = GREEN
        self.risk_scale = 1.0
        self.in_shadow = False
        self.shadow_cum_r = 0.0
        self.shadow_trough = 0.0
        self.shadow_recovery = 0.0

    @classmethod
    def from_tier(cls, name: str) -> "CusumTradeMonitor":
        warn, halt = TIERS[name]
        return cls(warn, halt)

    def observe_closed_trade(self, r: float) -> Observation:
        if not np.isfinite(r):
            raise ValueError("closed-trade R must be finite")
        previous = self.state
        r_eff = float(np.clip(r, -R_CLIP, R_CLIP))
        if self.state == RED:
            self.shadow_cum_r += r_eff
            self.shadow_trough = min(self.shadow_trough, self.shadow_cum_r)
            self.shadow_recovery = self.shadow_cum_r - self.shadow_trough
            self.s = max(0.0, self.s + (K_DRIFT - r_eff))
            if self.shadow_recovery >= SHADOW_RECOVERY_R:
                self.s = self.h_warn
                self.state = AMBER
                self.risk_scale = 0.5
                self.in_shadow = False
            return self._observation(previous)

        self.s = max(0.0, self.s + (K_DRIFT - r_eff))
        if self.s >= self.h_halt:
            self.state = RED
            self.risk_scale = 0.0
            self._begin_shadow()
        elif self.s >= self.h_warn:
            self.state = AMBER
            self.risk_scale = 0.5
        else:
            self.state = GREEN
            self.risk_scale = 1.0
        return self._observation(previous)

    def _begin_shadow(self) -> None:
        self.in_shadow = True
        self.shadow_cum_r = 0.0
        self.shadow_trough = 0.0
        self.shadow_recovery = 0.0

    def _observation(self, previous: str) -> Observation:
        return Observation(
            s=float(self.s),
            state=self.state,
            risk_scale=float(self.risk_scale),
            shadow_cum_r=float(self.shadow_cum_r),
            shadow_trough=float(self.shadow_trough),
            shadow_recovery=float(self.shadow_recovery),
            previous_state=previous,
        )
