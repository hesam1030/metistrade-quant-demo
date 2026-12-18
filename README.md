# MetisTrade Quant Demo

Standalone, sanitized public demonstration of quantitative research primitives used in private MetisTrade work. This repository is **not** the production website, live trading bots, or sealed multi-year research archive. It contains only a one-month XAUUSD M1 BID sample, a transparent forward simulator, and a few validation utilities.

## Architecture (demo scope)

```
data/sample_xauusd_m1.parquet   Real Dukascopy-style M1 BID slice (one month)
src/forward_sim.py              Spike-breakout signals + next-bar forward engine
src/validation_primitives.py    Lockbox date guard, causal resample, CUSUM monitor
run_demo.py                     Risk & cost tables + equity/drawdown figure
tests/test_demo.py              Unit checks for fill rules, sizing, lockbox, CUSUM
```

Private production systems (React/PHP site, `pump_dump/` gold scanner, full Parquet warehouse) are deliberately absent.

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
python run_demo.py
```

Outputs land in `outputs/`: `risk_comparison.csv`, `cost_sensitivity.csv`, `sample_trades.csv`, `equity_and_drawdown.png`.

## What this demo reproduces

| Topic | Behaviour in code |
|---|---|
| Entry timing | Signal on a **closed** bar; fill at the **next** bar open |
| Pre-fill invalidation | Order rejected if next open has already traded through the stop |
| Same-bar SL vs TP | **Stop wins** (`stop_intrabar`) |
| Stop gap | Fill at the gap bar **open** (realistic stop-gap) |
| Friction | All-in: `spread_price` once + `slippage_price` once per side + `commission_per_lot` (no double-counted slip bug) |
| Sizing | Discrete `0.01` lot floor, contract 100, compound risk on realized balance |
| Data | BID-only sample; no ASK tape |

## Honest limitations

- **Sample month only.** Tables and charts are computed live from `data/sample_xauusd_m1.parquet`. They are an **illustrative in-sample month**, not a multi-year track record and not a performance guarantee.
- **Not a sealed lockbox result.** A programmatic lockbox date-guard is included (`enforce_lockbox_boundary`). Formal **GO / NO-GO** lockbox studies require a pre-registered candidate, a sealed post-cutoff window, and pass rules written *before* reading that window. This demo does not claim a GO or NO-GO verdict on live products.
- **Strategy is a teaching spike rule** (body ≥ 2.4×ATR, stop before spike, 3R target). Parameter choice for this month is for methodology demonstration, not an optimized edge claim.
- **Costs are configurable.** Default spread `$0.02`/oz matches a simplified forward-study assumption; the cost-sensitivity table shows how fragile M1 edges are as all-in friction rises.

### Lockbox methodology (reference wording)

- **Discovery / in-sample:** bars strictly before a cutoff (e.g. `2025-12-01`). Loaders must raise if a lockbox timestamp leaks in.
- **Sealed lockbox:** months on/after the cutoff, opened only for a frozen candidate under a pre-written decision rule.
- **GO:** candidate meets the pre-registered pass criteria on the lockbox window (example pattern: positive period return, drawdown under a stated cap, kill-switch not fired — exact thresholds belong to the study that registered them).
- **NO-GO:** baseline (or required cells) fail those criteria. Negative results are first-class outcomes.

## AI-assisted workflow

Research design and review were discussed with Gemini Pro. Implementation and repository assembly used Cursor Pro. Judgment, assumptions, and sign-off remain human.

## License / use

Intended for portfolio and interview discussion. Do not treat sample-month PnL as live brokerage performance.
