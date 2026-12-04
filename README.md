# Undervisited Radar — Breakout Forecaster

Submission for the make.fun competition **"Undervisited Radar: Rank the Next Roblox Breakout"** ($500 prize pool; deadline: 2026-12-07 04:00 Beijing time / 2026-12-06 20:00 UTC).

Given a single JSON snapshot of Roblox titles and their recent daily traffic, this forecaster identifies and ranks up to 10 eligible games (`< 25,000` cumulative visits) projected to cross 100,000 visits within the following 30 days.

## Runtime Contract & Constraints

- **Entrypoint**: `main.py` at the repository root, invoked by the competition grader via `python3 -P -s main.py` with no command-line arguments.
- **Environment**: Python 3.13 standard library only, offline (no network access), and strictly deterministic across repeated executions (score ties break lexicographically by ascending game ID).
- **File I/O**: Reads the snapshot from `/input/<id>.in` and writes compact UTF-8 JSON (`{"ranked":[...]}`) containing at most 10 unique eligible game IDs (`visits < 25,000`) to `/output/<id>.out`.
- **Path overrides**: Setting `MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR` redirects snapshot input and output locations for standalone runs.

## Forecasting Methodology

Each eligible title is evaluated by its **breakout ratio**—projected 30-day visit gain divided by the visits remaining to reach 100,000:

```text
breakout_score = (baseline_daily * horizon_multiplier) / (100,000 - visits)
```

### Growth Estimation & Smoothness Gating

For titles with at least 5 active post-release days (`min(days_since_release, len(daily_visits))`):

1. **Log-linear trend fit**: Ordinary least squares (OLS) regression is fitted to `log1p(daily_visits)` over the active day window, with the daily log-slope clamped to `[0.0, 0.30]`.
2. **R-squared smoothness gate (`q`)**: Transient one-day spikes yield steep but noisy fits, so the clamped slope is attenuated by a piecewise-linear quality factor `q`:
   - `q = 0` when `R² <= 0.60`
   - linear ramp from `0` to `1` over `0.60 < R² < 0.85`
   - `q = 1` when `R² >= 0.85`
   Multiplying yields `effective_growth = clamped_slope * q`, pulling erratic spikes back toward flat continuation while preserving sustained climbs.
3. **Lag-adjusted baseline level**: A 5-day trailing median dampens isolated outliers and is shifted forward by `exp(2 * effective_growth)` to compensate for median lag on an expanding trajectory.
4. **30-day projection multiplier**: Starts from `30 * exp(8.5 * effective_growth)`—flat 30-day continuation times an exponential compounding factor—and is capped at `600x` after adjustments.

### Retention Signals & Post-Peak Fade

- **Favorites & session retention**: The favorites-to-visits ratio (capped at `0.09` in scoring) and average session duration (clamped to `[0, 25]` minutes) form `(0.6 + 14 * fav_capped) * (0.85 + 0.015 * session_capped)`. Its departure from `1.0` scales with `q`, reinforcing smooth growers without inflating stagnant titles.
- **Post-peak fade**: When the trailing 3-day median drops below 60% of the peak daily visits preceding those last three days, the multiplier is halved (`0.5x`).

### Edge Cohorts

- **Mature titles (`days_since_release >= 60`)**: Scored as `0.0`.
- **Fresh launches (`< 5` active days)**: Scored from their trailing 3-day median multiplied by a favorites-tilted flat 30-day multiplier (`30 * (0.5 + 8 * min(fav_rate, 0.09))`), divided by `100,000 - visits`.

## Market Regime Classification

Shortlist depth adapts to snapshot-wide traffic dynamics computed exclusively from daily visit counts—never calendar dates, names, or creators:

- **Eligible cohort momentum (`cohort_momentum`)**: Median across eligible titles with at least 10 active days of `(median of last 7 active days) / (median of first 7 active days)`.
- **Established-catalog trend (`established_trend`)**: Ratio of the last-3-day mean to the first-3-day mean of aggregate daily visits across titles with `visits >= 25,000`.

| `MarketState` | Regime | Activity Condition | Output Shortlist |
| :--- | :--- | :--- | :--- |
| `DORMANT` | No-breakout week | `cohort_momentum < 0.92` and `established_trend < 0.92` | Empty list `[]` |
| `SURGE` | Viral week | `cohort_momentum >= 1.12` | Top 10 ranked eligible titles |
| `STANDARD` | Normal / quiet week | All other snapshots | Up to 10 titles with `breakout_score >= 0.8` |

## Implementation Overview

`main.py` separates configuration, trend estimation, regime detection, ranking, and CLI file I/O into small pure functions and immutable types:

- **Configuration & types**: `ForecastConfig` (`DEFAULT_CONFIG`) holds every model constant; `MarketState` (`DORMANT`, `STANDARD`, `SURGE`), `TrendEstimate`, and `MarketRegime` represent structured intermediate outputs.
- **Scoring pipeline**: `fit_log_linear_trend` returns a `TrendEstimate` (`slope`, `r_squared`), which `score_title` combines with baseline level, retention adjustments, and fade checks.
- **Regime & ranking**: `assess_market_regime` computes a `MarketRegime` from snapshot activity; `rank_snapshot` short-circuits `MarketState.DORMANT` to `[]` and otherwise sorts eligible candidates deterministically by descending score and ascending game ID.
- **CLI & I/O**: `run_cli` resolves path overrides, locates the snapshot via `discover_snapshot_file`, falls back to `[]` on read/parse errors, and writes compact JSON via `write_ranking_output`.

## Local Validation & Usage

### Verified Public Kit Results

Evaluated via `grade-local --driver process` on all 13 public kit examples: **100/100 points (13/13 cases passed)** with verified byte-identical L1 determinism across repeated runs.

| Cohort | Cases | Per-Case NDCG | Points |
| :--- | :--- | :--- | :--- |
| Brief example | `ex1` | `1.00` | 4 / 4 |
| Quiet weeks | `p01`–`p03` | `0.61`, `0.61`, `0.77` | 24 / 24 (8 each) |
| Normal weeks | `p04`–`p06` | `0.62`, `0.64`, `0.51` | 24 / 24 (8 each) |
| Surge / viral weeks | `p07`–`p09` | `0.79`, `0.87`, `0.82` | 24 / 24 (8 each) |
| Dormant weeks | `p10`–`p12` | `1.00`, `1.00`, `1.00` (`[]`) | 24 / 24 (8 each) |

### Running Local Grading

From the competition kit directory (with Python 3.13 on `PATH`), grade a committed repository with:

```bash
node cli/makefun.mjs grade-local --kit . --bot /path/to/repo --driver process
```

Add `--worktree` to evaluate uncommitted edits in the working tree, or pass `--driver docker` for full sandboxed parity with the remote grader.

### Manual Single-Snapshot Run

```bash
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out python3 -P -s main.py
```

## Repository Layout

- `main.py` — Standalone forecasting engine, market-regime classifier, and CLI entrypoint.
- `README.md` — Technical documentation, validation summary, and usage guide.
- `LICENSE` — MIT License.
