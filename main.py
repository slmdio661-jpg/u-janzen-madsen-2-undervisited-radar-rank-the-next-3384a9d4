#!/usr/bin/env python3
"""Breakout forecasting and ranking engine for Undervisited Radar snapshots.

Reads one JSON catalog snapshot from ``$MAKEFUN_INPUT_DIR`` (default ``/input``),
ranks eligible Roblox titles (< 25,000 visits) most likely to pass 100,000 visits
within 30 days, and writes ``$MAKEFUN_OUTPUT_DIR/<case_id>.out`` (default
``/output``).

Each eligible title under 60 days old is scored by projected 30-day visit gain
divided by remaining visits to 100,000:
- Short histories (< 5 active days) use the trailing 3-day median scaled by a
  favorites-tilted flat 30-day multiplier.
- Longer histories (>= 5 active days) fit an OLS slope and ``R^2`` to
  ``log1p(daily_visits)`` across active post-release days. Positive slopes
  (capped at 0.30/day) are gated by ``R^2`` over ``[0.60, 0.85]``, lag-adjusting
  a 5-day trailing median and driving a 30-day exponential multiplier modulated
  by engagement signals (favorites rate, session length) and a post-peak fade
  penalty, capped at 600x.

Selection breadth adapts strictly to snapshot activity metrics (eligible cohort
7-day momentum and established-catalog 3-day trend), never calendar dates.
Execution is deterministic (ties broken lexicographically by title ID) using
only the Python 3.13 standard library.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import json
import math
import os
from pathlib import Path
import statistics
from typing import Any

ENV_INPUT_DIR = "MAKEFUN_INPUT_DIR"
ENV_OUTPUT_DIR = "MAKEFUN_OUTPUT_DIR"
DEFAULT_INPUT_DIR = "/input"
DEFAULT_OUTPUT_DIR = "/output"
INPUT_SUFFIX = ".in"
OUTPUT_SUFFIX = ".out"


class MarketState(Enum):
    """Macro activity regime inferred from a catalog snapshot."""

    DORMANT = "dormant"
    STANDARD = "standard"
    SURGE = "surge"


@dataclass(frozen=True, slots=True)
class ForecastConfig:
    """Calibrated parameters governing breakout scoring and regime selection."""

    eligibility_visit_limit: int = 25_000
    breakout_visit_goal: int = 100_000
    horizon_days: float = 30.0
    max_release_age_days: int = 60
    max_ranked_titles: int = 10

    min_trend_days: int = 5
    recent_window_days: int = 3
    baseline_window_days: int = 5
    max_daily_log_slope: float = 0.30
    r2_floor: float = 0.60
    r2_ceiling: float = 0.85
    median_lag_days: float = 2.0
    growth_exponent: float = 8.5
    max_multiplier: float = 600.0

    max_favorite_rate: float = 0.30
    favorite_rate_cap: float = 0.09
    short_history_fav_base: float = 0.5
    short_history_fav_weight: float = 8.0
    trend_fav_base: float = 0.6
    trend_fav_weight: float = 14.0
    session_minutes_cap: float = 25.0
    session_base: float = 0.85
    session_slope: float = 0.015
    fade_ratio_threshold: float = 0.6
    fade_multiplier_penalty: float = 0.5

    cohort_min_active_days: int = 10
    cohort_window_days: int = 7
    cohort_zero_start_ratio: float = 8.0
    established_window_days: int = 3
    established_zero_start_ratio: float = 2.0
    dormant_cohort_cutoff: float = 0.92
    dormant_established_cutoff: float = 0.92
    surge_cohort_cutoff: float = 1.12
    standard_score_threshold: float = 0.8


@dataclass(frozen=True, slots=True)
class TrendEstimate:
    """OLS slope and goodness-of-fit ``R^2`` over log-transformed daily visits."""

    slope: float
    r_squared: float


@dataclass(frozen=True, slots=True)
class MarketRegime:
    """Snapshot-wide momentum indicators and derived selection state."""

    cohort_momentum: float
    established_trend: float
    state: MarketState


DEFAULT_CONFIG = ForecastConfig()


def _clamp(value: float, lower: float, upper: float) -> float:
    """Constrain ``value`` to the closed interval ``[lower, upper]``."""
    return min(max(value, lower), upper)


def _safe_median(values: Sequence[int | float]) -> float:
    """Return the median as a float, or ``0.0`` when ``values`` is empty."""
    return float(statistics.median(values)) if values else 0.0


def _is_eligible(record: Mapping[str, Any], config: ForecastConfig) -> bool:
    """Return whether a title falls below the cumulative-visit eligibility cap."""
    return (record.get("visits") or 0) < config.eligibility_visit_limit


def _active_visits_slice(
    daily_visits: Sequence[int | float],
    release_age: int,
) -> Sequence[int | float]:
    """Return the trailing daily-visit observations covering active post-release life."""
    history_length = len(daily_visits)
    active_days = (
        min(release_age, history_length) if release_age > 0 else history_length
    )
    return daily_visits[history_length - active_days :]


def fit_log_linear_trend(daily_counts: Sequence[int | float]) -> TrendEstimate:
    """Estimate daily log-growth slope and ``R^2`` for ``log1p(daily_counts)``."""
    sample_count = len(daily_counts)
    if sample_count < 2:
        return TrendEstimate(slope=0.0, r_squared=0.0)

    log_values = [math.log1p(count) for count in daily_counts]
    mean_day = (sample_count - 1) / 2.0
    mean_log = sum(log_values) / sample_count

    x_variance = sum((day - mean_day) ** 2 for day in range(sample_count))
    if x_variance == 0.0:
        return TrendEstimate(slope=0.0, r_squared=0.0)

    covariance = sum(
        (day - mean_day) * (log_val - mean_log)
        for day, log_val in enumerate(log_values)
    )
    slope = covariance / x_variance

    total_ss = sum((log_val - mean_log) ** 2 for log_val in log_values)
    if total_ss <= 0.0:
        return TrendEstimate(slope=slope, r_squared=0.0)

    residual_ss = sum(
        (log_val - (mean_log + slope * (day - mean_day))) ** 2
        for day, log_val in enumerate(log_values)
    )
    return TrendEstimate(slope=slope, r_squared=1.0 - residual_ss / total_ss)


def _compute_retention_factor(
    favorite_rate: float,
    avg_session_min: float,
    smoothness: float,
    config: ForecastConfig,
) -> float:
    """Modulate the 30-day multiplier by engagement signals scaled by smoothness."""
    favorite_term = config.trend_fav_base + config.trend_fav_weight * min(
        favorite_rate, config.favorite_rate_cap
    )
    bounded_session = _clamp(avg_session_min, 0.0, config.session_minutes_cap)
    session_term = config.session_base + config.session_slope * bounded_session
    return 1.0 + smoothness * (favorite_term * session_term - 1.0)


def score_title(
    record: Mapping[str, Any],
    config: ForecastConfig = DEFAULT_CONFIG,
) -> float:
    """Compute projected 30-day visit gain relative to the remaining gap to 100k."""
    if not _is_eligible(record, config):
        return 0.0

    visits = record.get("visits") or 0
    remaining_visits = config.breakout_visit_goal - visits
    if remaining_visits <= 0:
        return 0.0

    release_age = record.get("days_since_release") or 0
    if release_age >= config.max_release_age_days:
        return 0.0

    daily_visits = list(record.get("daily_visits") or [])
    if not daily_visits:
        return 0.0

    active_series = _active_visits_slice(daily_visits, release_age)
    recent_w = config.recent_window_days
    recent_median = _safe_median(daily_visits[-recent_w:])

    raw_favorites = record.get("favorites") or 0
    raw_favorite_rate = raw_favorites / visits if visits > 0 else 0.0
    favorite_rate = _clamp(raw_favorite_rate, 0.0, config.max_favorite_rate)

    if len(active_series) < config.min_trend_days:
        if recent_median <= 0.0:
            return 0.0
        flat_multiplier = config.horizon_days * (
            config.short_history_fav_base
            + config.short_history_fav_weight
            * min(favorite_rate, config.favorite_rate_cap)
        )
        return recent_median * flat_multiplier / remaining_visits

    trend = fit_log_linear_trend(active_series)
    bounded_slope = _clamp(trend.slope, 0.0, config.max_daily_log_slope)
    smoothness = _clamp(
        (trend.r_squared - config.r2_floor) / (config.r2_ceiling - config.r2_floor),
        0.0,
        1.0,
    )
    effective_slope = bounded_slope * smoothness

    baseline_level = _safe_median(
        daily_visits[-config.baseline_window_days :]
    ) * math.exp(config.median_lag_days * effective_slope)
    if baseline_level <= 0.0:
        return 0.0

    multiplier = config.horizon_days * math.exp(
        config.growth_exponent * effective_slope
    )
    multiplier *= _compute_retention_factor(
        favorite_rate=favorite_rate,
        avg_session_min=record.get("avg_session_min") or 0.0,
        smoothness=smoothness,
        config=config,
    )

    prior_peak = (
        max(daily_visits[:-recent_w])
        if len(daily_visits) > recent_w
        else max(daily_visits)
    )
    if prior_peak > 0 and recent_median < config.fade_ratio_threshold * prior_peak:
        multiplier *= config.fade_multiplier_penalty

    return baseline_level * min(multiplier, config.max_multiplier) / remaining_visits


def _measure_established_trend(
    records: Sequence[Mapping[str, Any]],
    config: ForecastConfig,
) -> float:
    """Measure aggregate late-vs-early 3-day visit ratio across established titles."""
    established = [record for record in records if not _is_eligible(record, config)]
    if not established:
        return 1.0

    common_days = min(
        (len(record.get("daily_visits") or []) for record in established),
        default=0,
    )
    window = config.established_window_days
    if common_days < window:
        return 1.0

    series_by_title = [
        record.get("daily_visits") or [0] * common_days for record in established
    ]
    aggregate_daily = [
        sum(series[day_idx] for series in series_by_title)
        for day_idx in range(common_days)
    ]
    early_mean = sum(aggregate_daily[:window]) / float(window)
    late_mean = sum(aggregate_daily[-window:]) / float(window)
    if early_mean > 0:
        return late_mean / early_mean
    if late_mean > 0:
        return config.established_zero_start_ratio
    return 1.0


def _measure_cohort_momentum(
    records: Sequence[Mapping[str, Any]],
    config: ForecastConfig,
) -> float:
    """Compute median trailing-vs-leading 7-day visit ratio for eligible titles."""
    ratios: list[float] = []
    window = config.cohort_window_days

    for record in records:
        if not _is_eligible(record, config):
            continue
        daily_visits = list(record.get("daily_visits") or [])
        active_series = _active_visits_slice(
            daily_visits, record.get("days_since_release") or 0
        )
        if len(active_series) < config.cohort_min_active_days:
            continue

        trailing_median = _safe_median(active_series[-window:])
        leading_median = _safe_median(active_series[:window])
        if leading_median > 0:
            ratio = trailing_median / leading_median
        elif trailing_median > 0:
            ratio = config.cohort_zero_start_ratio
        else:
            ratio = 1.0
        ratios.append(ratio)

    return _safe_median(ratios) if ratios else 1.0


def assess_market_regime(
    records: Sequence[Mapping[str, Any]],
    config: ForecastConfig = DEFAULT_CONFIG,
) -> MarketRegime:
    """Infer snapshot activity regime from eligible and established cohorts."""
    cohort_momentum = _measure_cohort_momentum(records, config)
    established_trend = _measure_established_trend(records, config)

    if (
        cohort_momentum < config.dormant_cohort_cutoff
        and established_trend < config.dormant_established_cutoff
    ):
        state = MarketState.DORMANT
    elif cohort_momentum >= config.surge_cohort_cutoff:
        state = MarketState.SURGE
    else:
        state = MarketState.STANDARD

    return MarketRegime(
        cohort_momentum=cohort_momentum,
        established_trend=established_trend,
        state=state,
    )


def rank_snapshot(
    snapshot: Mapping[str, Any],
    config: ForecastConfig = DEFAULT_CONFIG,
) -> list[str]:
    """Score, sort, and select eligible breakout title IDs for one snapshot."""
    records = snapshot.get("games") or []
    regime = assess_market_regime(records, config)
    if regime.state is MarketState.DORMANT:
        return []

    scored: list[tuple[float, str]] = [
        (score_title(record, config), title_id)
        for record in records
        if _is_eligible(record, config)
        and isinstance((title_id := record.get("id")), str)
    ]
    scored.sort(key=lambda item: (-item[0], item[1]))

    if regime.state is MarketState.SURGE:
        return [title_id for _, title_id in scored[: config.max_ranked_titles]]
    return [
        title_id
        for score, title_id in scored
        if score >= config.standard_score_threshold
    ][: config.max_ranked_titles]


def discover_snapshot_file(input_dir: Path) -> Path | None:
    """Return the first lexicographically sorted ``*.in`` path in ``input_dir``."""
    try:
        matches = sorted(
            (e for e in input_dir.iterdir() if e.name.endswith(INPUT_SUFFIX)),
            key=lambda path: path.name,
        )
    except OSError:
        return None
    return matches[0] if matches else None


def write_ranking_output(
    output_dir: Path,
    case_id: str,
    ranked_ids: Sequence[str],
) -> None:
    """Serialize ``{"ranked": [...]}`` as compact UTF-8 JSON with trailing newline."""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = (
            json.dumps({"ranked": list(ranked_ids)}, separators=(",", ":")) + "\n"
        )
        (output_dir / f"{case_id}{OUTPUT_SUFFIX}").write_text(
            payload, encoding="utf-8"
        )
    except OSError:
        return


def run_cli(config: ForecastConfig = DEFAULT_CONFIG) -> None:
    """Locate one input snapshot, produce ranked IDs, and emit the output file."""
    raw_input_dir = os.environ.get(ENV_INPUT_DIR, DEFAULT_INPUT_DIR)
    raw_output_dir = os.environ.get(ENV_OUTPUT_DIR, DEFAULT_OUTPUT_DIR)
    if not raw_input_dir:
        return

    snapshot_path = discover_snapshot_file(Path(raw_input_dir))
    if snapshot_path is None:
        return

    case_id = snapshot_path.name.removesuffix(INPUT_SUFFIX)
    try:
        snapshot_data = json.loads(snapshot_path.read_text(encoding="utf-8"))
        ranked_ids = rank_snapshot(snapshot_data, config)
    except Exception:
        ranked_ids = []

    if not raw_output_dir:
        return
    write_ranking_output(Path(raw_output_dir), case_id, ranked_ids)


if __name__ == "__main__":
    run_cli()
