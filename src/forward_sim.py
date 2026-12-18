"""Next-bar forward simulation with discrete lot sizing and all-in friction.

Design notes (honest, explicit):
- Signals are decided on a *closed* bar. Fills occur at the *next* bar open.
- Same-bar SL and TP: stop wins (conservative tie-break).
- Gap through stop: fill at the gap bar's *open* (realistic stop-gap).
- Friction is all-in cash: spread once + optional commission per lot +
  slippage once per side (no double-count of the same slip term).
- Lots are floored to ``lot_step`` (default 0.01); realized stop risk can
  undershoot the named percent because of that discrete step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

Side = Literal["long", "short"]


@dataclass(frozen=True)
class BrokerSpec:
    contract_size: float = 100.0
    min_lot: float = 0.01
    lot_step: float = 0.01
    max_lot: float = 5.0
    # All-in friction in price units (USD per oz for XAU).
    spread_price: float = 0.02
    slippage_price: float = 0.0
    commission_per_lot: float = 0.0  # round-trip cash per 1.0 lot
    # Stop distance band used for sizing rejection (price units).
    min_stop: float = 2.0
    max_stop: float = 10.0


@dataclass(frozen=True)
class StrategySpec:
    name: str = "spike_breakout"
    spike_body_mult: float = 2.4
    atr_lookback: int = 14
    tp_r: float = 3.0
    confirm_break: bool = True


@dataclass
class Trade:
    side: Side
    signal_i: int
    entry_i: int
    exit_i: int
    entry_price: float
    exit_price: float
    sl: float
    tp: float
    lots: float
    risk_usd: float
    gross_pnl: float
    cost_usd: float
    net_pnl: float
    r_multiple: float
    reason: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp


@dataclass
class SimResult:
    trades: list[Trade]
    equity_curve: np.ndarray  # bar-close mark-to-market, length = n bars
    balance_curve: np.ndarray  # realized balance only
    start_equity: float
    end_equity: float
    net_pnl: float
    period_pct: float
    max_dd_pct: float
    win_rate: float
    profit_factor: float
    n_trades: int
    n_wins: int
    risk_pct: float
    broker: BrokerSpec
    strategy: StrategySpec
    meta: dict = field(default_factory=dict)


def lots_for_distance(
    distance: float,
    risk_usd: float,
    *,
    risk_cap_usd: float | None = None,
    broker: BrokerSpec = BrokerSpec(),
) -> float | None:
    """Floor lots to lot_step; step down while actual stop cash exceeds cap."""
    if distance <= 0 or broker.contract_size <= 0 or broker.lot_step <= 0:
        return None
    if risk_usd <= 0:
        return None
    cap = float(risk_cap_usd if risk_cap_usd is not None else risk_usd * (6.5 / 6.0))
    raw = risk_usd / (distance * broker.contract_size)
    lots = np.floor(raw / broker.lot_step + 1e-12) * broker.lot_step
    lots = round(float(lots), 8)
    actual = lots * broker.contract_size * distance
    while lots + 1e-12 >= broker.min_lot and actual > cap + 1e-6:
        lots = np.floor((lots - broker.lot_step) / broker.lot_step + 1e-12) * broker.lot_step
        lots = round(float(lots), 8)
        actual = lots * broker.contract_size * distance
    if lots + 1e-12 < broker.min_lot:
        return None
    return float(min(lots, broker.max_lot))


def round_trip_cost_usd(lots: float, broker: BrokerSpec) -> float:
    """All-in cash cost for one round trip.

    - spread_price × contract × lots  (once)
    - slippage_price × contract × lots × 2  (entry + exit; each side once)
    - commission_per_lot × lots  (configured as round-trip)
    """
    notional_unit = broker.contract_size * lots
    spread = broker.spread_price * notional_unit
    slip = broker.slippage_price * notional_unit * 2.0
    commission = broker.commission_per_lot * lots
    return float(spread + slip + commission)


def _atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int) -> np.ndarray:
    prev = np.roll(close, 1)
    prev[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev), np.abs(low - prev)))
    out = np.full_like(tr, np.nan, dtype=float)
    if len(tr) < n:
        return out
    csum = np.cumsum(tr)
    out[n - 1] = csum[n - 1] / n
    for i in range(n, len(tr)):
        out[i] = out[i - 1] + (tr[i] - tr[i - n]) / n
    return out


def detect_spike_signals(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    strategy: StrategySpec,
) -> list[tuple[int, Side, float, float]]:
    """Return (signal_bar_index, side, stop, target) decided at bar close.

    Spike: absolute body ≥ spike_body_mult × ATR. Stop at the prior bar's
    extreme (before_spike). Target = entry_proxy ± tp_r × R, where R uses the
    next-bar open as the intended fill proxy only for target geometry; the
    actual fill is still deferred to the next open in the engine.
    """
    atr = _atr(h, l, c, strategy.atr_lookback)
    signals: list[tuple[int, Side, float, float]] = []
    n = len(c)
    for i in range(strategy.atr_lookback + 1, n - 1):
        if not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        body = abs(c[i] - o[i])
        if body < strategy.spike_body_mult * atr[i]:
            continue
        bullish = c[i] > o[i]
        if bullish:
            side: Side = "long"
            sl = float(l[i - 1])
            if strategy.confirm_break and c[i] <= h[i - 1]:
                continue
        else:
            side = "short"
            sl = float(h[i - 1])
            if strategy.confirm_break and c[i] >= l[i - 1]:
                continue
        # Geometry uses this bar's close as a provisional entry; the engine
        # re-anchors R at the actual next-open fill.
        provisional = float(c[i])
        risk = (provisional - sl) if side == "long" else (sl - provisional)
        if risk <= 0:
            continue
        tp = provisional + strategy.tp_r * risk if side == "long" else provisional - strategy.tp_r * risk
        signals.append((i, side, sl, float(tp)))
    return signals


def resolve_exit_intrabar(
    side: Side,
    open_: float,
    high: float,
    low: float,
    stop: float,
    target: float,
) -> tuple[str, float] | None:
    """Realistic gap + conservative SL-before-TP.

    1. Open already through stop → exit at open (stop_gap).
    2. Open already through target → exit at open (target_gap).
    3. Both stop and target inside the bar → stop at stop price.
    4. Else stop, else target.
    """
    if side == "long":
        through_stop = open_ <= stop
        through_target = open_ >= target
        hit_stop = low <= stop
        hit_target = high >= target
    else:
        through_stop = open_ >= stop
        through_target = open_ <= target
        hit_stop = high >= stop
        hit_target = low <= target

    if through_stop:
        return "stop_gap", float(open_)
    if through_target:
        return "target_gap", float(open_)
    if hit_stop and hit_target:
        return "stop_intrabar", float(stop)
    if hit_stop:
        return "stop", float(stop)
    if hit_target:
        return "target", float(target)
    return None


def run_forward(
    df: pd.DataFrame,
    *,
    start_equity: float = 1000.0,
    risk_pct: float = 1.5,
    compound: bool = True,
    broker: BrokerSpec | None = None,
    strategy: StrategySpec | None = None,
) -> SimResult:
    """Replay M1 BID bars with next-open fills and compounded risk."""
    broker = broker or BrokerSpec()
    strategy = strategy or StrategySpec()
    work = df.copy()
    work["time"] = pd.to_datetime(work["time"], utc=True)
    work = work.sort_values("time").reset_index(drop=True)
    o = work["open"].to_numpy(dtype=float)
    h = work["high"].to_numpy(dtype=float)
    l = work["low"].to_numpy(dtype=float)
    c = work["close"].to_numpy(dtype=float)
    times = work["time"]
    n = len(work)

    signals = detect_spike_signals(o, h, l, c, strategy)
    # Map signal_i -> first pending signal (one position at a time).
    by_signal = {sig_i: (side, sl, tp) for sig_i, side, sl, tp in signals}

    balance = float(start_equity)
    equity_curve = np.zeros(n, dtype=float)
    balance_curve = np.zeros(n, dtype=float)
    trades: list[Trade] = []

    pos_side: Side | None = None
    pos_entry = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_lots = 0.0
    pos_risk = 0.0
    pos_entry_i = -1
    pos_signal_i = -1
    pending: tuple[int, Side, float, float] | None = None  # signal_i, side, sl, tp
    peak = balance
    max_dd = 0.0

    def _close_position(i: int, reason: str, exit_px: float) -> None:
        nonlocal balance, pos_side
        assert pos_side is not None
        gross = _gross_pnl(pos_side, pos_entry, exit_px, pos_lots, broker)
        cost = round_trip_cost_usd(pos_lots, broker)
        net = gross - cost
        r_mult = net / pos_risk if pos_risk > 0 else 0.0
        trades.append(
            Trade(
                side=pos_side,
                signal_i=pos_signal_i,
                entry_i=pos_entry_i,
                exit_i=i,
                entry_price=pos_entry,
                exit_price=float(exit_px),
                sl=pos_sl,
                tp=pos_tp,
                lots=pos_lots,
                risk_usd=pos_risk,
                gross_pnl=gross,
                cost_usd=cost,
                net_pnl=net,
                r_multiple=r_mult,
                reason=reason,
                entry_time=times.iloc[pos_entry_i],
                exit_time=times.iloc[i],
            )
        )
        balance += net
        pos_side = None

    for i in range(n):
        # 1) Arm pending from a signal that closed on the previous bar.
        if pending is None and pos_side is None and (i - 1) in by_signal:
            side, sl, tp = by_signal[i - 1]
            pending = (i - 1, side, sl, tp)

        # 2) Fill pending at this bar's open (next bar after signal).
        filled_this_bar = False
        if pending is not None and pos_side is None:
            sig_i, side, sl, tp = pending
            if i == sig_i + 1:
                fill = float(o[i])
                invalid = (side == "long" and fill <= sl) or (side == "short" and fill >= sl)
                if invalid:
                    pending = None
                else:
                    risk_dist = (fill - sl) if side == "long" else (sl - fill)
                    if risk_dist < broker.min_stop - 1e-12 or risk_dist > broker.max_stop + 1e-12:
                        pending = None
                    else:
                        budget = balance if compound else start_equity
                        risk_usd = max(0.0, budget) * (risk_pct / 100.0)
                        cap = risk_usd * (6.5 / 6.0)
                        lots = lots_for_distance(risk_dist, risk_usd, risk_cap_usd=cap, broker=broker)
                        if lots is None:
                            pending = None
                        else:
                            tp = (
                                fill + strategy.tp_r * risk_dist
                                if side == "long"
                                else fill - strategy.tp_r * risk_dist
                            )
                            pos_side = side
                            pos_entry = fill
                            pos_sl = float(sl)
                            pos_tp = float(tp)
                            pos_lots = lots
                            pos_risk = risk_usd
                            pos_entry_i = i
                            pos_signal_i = sig_i
                            pending = None
                            filled_this_bar = True
            elif i > sig_i + 1:
                pending = None

        # 3) Manage open position on this bar.
        if pos_side is not None:
            if filled_this_bar:
                # After an open fill, ignore gap-at-open (already rejected) and
                # only use high/low for same-bar SL/TP with stop-first tie-break.
                if pos_side == "long":
                    hit_stop = float(l[i]) <= pos_sl
                    hit_target = float(h[i]) >= pos_tp
                else:
                    hit_stop = float(h[i]) >= pos_sl
                    hit_target = float(l[i]) <= pos_tp
                hit: tuple[str, float] | None = None
                if hit_stop and hit_target:
                    hit = ("stop_intrabar", pos_sl)
                elif hit_stop:
                    hit = ("stop", pos_sl)
                elif hit_target:
                    hit = ("target", pos_tp)
            else:
                hit = resolve_exit_intrabar(
                    pos_side, float(o[i]), float(h[i]), float(l[i]), pos_sl, pos_tp
                )
            if hit is not None:
                _close_position(i, hit[0], hit[1])

        # 4) Mark equity at bar close.
        mark = balance
        if pos_side is not None:
            mark += _gross_pnl(pos_side, pos_entry, float(c[i]), pos_lots, broker)
        equity_curve[i] = mark
        balance_curve[i] = balance
        peak = max(peak, mark)
        if peak > 0:
            max_dd = max(max_dd, (peak - mark) / peak)

    # Flatten any open position at last close.
    if pos_side is not None:
        _close_position(n - 1, "end", float(c[n - 1]))
        equity_curve[n - 1] = balance
        balance_curve[n - 1] = balance

    wins = [t for t in trades if t.net_pnl > 0]
    losses = [t for t in trades if t.net_pnl <= 0]
    win_sum = sum(t.net_pnl for t in wins)
    loss_sum = abs(sum(t.net_pnl for t in losses))
    pf = (win_sum / loss_sum) if loss_sum > 1e-12 else (float("inf") if win_sum > 0 else 0.0)

    return SimResult(
        trades=trades,
        equity_curve=equity_curve,
        balance_curve=balance_curve,
        start_equity=float(start_equity),
        end_equity=float(balance),
        net_pnl=float(balance - start_equity),
        period_pct=float((balance / start_equity - 1.0) * 100.0) if start_equity else 0.0,
        max_dd_pct=float(max_dd * 100.0),
        win_rate=float(len(wins) / len(trades) * 100.0) if trades else 0.0,
        profit_factor=float(pf) if np.isfinite(pf) else 999.0,
        n_trades=len(trades),
        n_wins=len(wins),
        risk_pct=float(risk_pct),
        broker=broker,
        strategy=strategy,
        meta={
            "first_bar": str(times.iloc[0]),
            "last_bar": str(times.iloc[-1]),
            "bars": n,
            "compound": compound,
        },
    )


def _gross_pnl(side: Side, entry: float, exit_px: float, lots: float, broker: BrokerSpec) -> float:
    move = (exit_px - entry) if side == "long" else (entry - exit_px)
    return float(move * broker.contract_size * lots)


def result_to_row(result: SimResult, **extra) -> dict:
    row = {
        "risk_pct": result.risk_pct,
        "trades": result.n_trades,
        "wins": result.n_wins,
        "win_rate_pct": round(result.win_rate, 2),
        "net_pnl": round(result.net_pnl, 2),
        "end_equity": round(result.end_equity, 2),
        "period_pct": round(result.period_pct, 2),
        "max_dd_pct": round(result.max_dd_pct, 2),
        "profit_factor": round(result.profit_factor, 3),
        "spread_price": result.broker.spread_price,
    }
    row.update(extra)
    return row


def trades_to_frame(trades: list[Trade]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(
            columns=[
                "side",
                "entry_time",
                "exit_time",
                "entry_price",
                "exit_price",
                "sl",
                "tp",
                "lots",
                "net_pnl",
                "r_multiple",
                "reason",
            ]
        )
    return pd.DataFrame(
        [
            {
                "side": t.side,
                "entry_time": t.entry_time,
                "exit_time": t.exit_time,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "sl": t.sl,
                "tp": t.tp,
                "lots": t.lots,
                "risk_usd": t.risk_usd,
                "gross_pnl": t.gross_pnl,
                "cost_usd": t.cost_usd,
                "net_pnl": t.net_pnl,
                "r_multiple": t.r_multiple,
                "reason": t.reason,
            }
            for t in trades
        ]
    )
