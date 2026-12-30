"""Causal weekly source-deletion signals and fractional BTC execution.

No training, model selection, requests or file I/O. Each position corresponds to
the week ENDING on the row date. The last eligible news day is eight days earlier.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from .transfer import TUNED

EPS = 1e-12
RULES = ("original", "band", "gradual", "consensus", "guarded", "adaptive", "equal_sources", "bounded")
FEES = (0, 5, 10, 25)
SOURCE_LIMIT = .20


@dataclass(frozen=True)
class Panel:
    days: pd.DatetimeIndex
    ends: pd.DatetimeIndex
    sources: tuple[str, ...]
    totals: np.ndarray
    counts: np.ndarray


def daily_panel(frame, window, scope="all"):
    """Aggregate one UTC day per column, one source ID per row. Keep calendar gaps."""
    if scope not in ("all", "btc") or frame.empty:
        raise ValueError("Invalid scope or empty input")
    if (not frame.id.is_unique or frame.id.isna().any() or frame.timestamp.isna().any()
            or frame.source.isna().any() or frame.source.str.strip().eq("").any()
            or frame.timestamp.dt.tz is None or frame[TUNED].isna().any()
            or not frame[TUNED].between(-1, 1).all()
            or not pd.api.types.is_bool_dtype(frame.btc_title) or frame.btc_title.isna().any()):
        raise ValueError("Expect unique dated news with valid sources and bounded scores")
    days = window.days
    day = frame.timestamp.dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    valid = day.between(days[0], days[-1])
    if scope == "btc":
        valid &= frame.btc_title
    sample = frame.loc[valid, ["source", TUNED]].assign(day=day[valid])
    sample[TUNED] = sample[TUNED].astype(float)
    table = sample.groupby(["source", "day"])[TUNED].agg(["sum", "size"])
    if sample.source.nunique() < 2:
        raise ValueError("Need at least two sources for a sensitivity study")
    counts = table["size"].unstack(fill_value=0).reindex(columns=days, fill_value=0)
    totals = table["sum"].unstack(fill_value=0.).reindex(columns=days, fill_value=0.)
    return Panel(days, window.closes[1:], tuple(counts.index),
                 totals.to_numpy(dtype=float), counts.to_numpy(dtype=np.int64))


def exclusions(panel, kind, *, draws=512, seed=20261229):
    """True columns are unavailable for the entire run. Use the same masks for each rule."""
    n = len(panel.sources)
    if kind == "full":
        return np.zeros((1, n), dtype=bool)
    if kind == "one":
        return np.eye(n, dtype=bool)
    if kind == "pair":
        ids = np.array(list(combinations(range(n), 2)))
        result = np.zeros((len(ids), n), dtype=bool)
        result[np.arange(len(ids))[:, None], ids] = True
        return result
    if kind not in {"10pct", "25pct"} or draws < 1:
        raise ValueError("Invalid outage")
    k = max(1, int(np.ceil(n * (.10 if kind == "10pct" else .25))))
    rng = np.random.default_rng(seed)
    order = rng.random((draws, n)).argsort(axis=1)
    result = np.zeros((draws, n), dtype=bool)
    result[np.arange(draws)[:, None], order[:, :k]] = True
    return result


def _changes(total, count, n):
    """Convert daily raw sums into index-point differences for consecutive weeks."""
    avg = np.divide(total, count, out=np.full_like(total, np.nan, dtype=float), where=count > 0)
    means = avg.reshape(*avg.shape[:-1], -1, 7).mean(axis=-1)
    changes = 50 * np.diff(means, axis=-1)
    if changes.shape[-1] == n - 1:
        changes = np.concatenate([np.full_like(means[..., :1], np.nan), changes], axis=-1)
    if changes.shape[-1] != n:
        raise ValueError("Calendar and return lengths disagree")
    return np.where(abs(changes) < EPS, 0., changes)


def source_votes(panel):
    """Fixed per-publisher contribution. No rescaling when another source is removed."""
    n = len(panel.sources)
    counts = panel.counts.reshape(n, -1, 7).sum(axis=-1)
    totals = panel.totals.reshape(n, -1, 7).sum(axis=-1)
    change = np.diff(totals / np.maximum(counts, 1), axis=1)
    paired = np.minimum(counts[:, 1:], counts[:, :-1])
    direction = np.where(abs(change) < EPS, 0., -np.sign(change))
    return SOURCE_LIMIT * direction * paired / (paired + 5.)


def _bound(raw, daily_sources, length):
    """A deletion moves both endpoints and the raw signal by at most SOURCE_LIMIT."""
    weekly = daily_sources.reshape(len(raw), -1, 7).min(axis=-1)
    cap = np.minimum(1., SOURCE_LIMIT * np.minimum(weekly[:, 1:], weekly[:, :-1]))
    held = np.clip(raw, -cap, cap)
    held[abs(held) < EPS] = 0.
    if held.shape[1] == length - 1:
        held = np.pad(held, ((0, 0), (1, 0)))
    if held.shape[1] != length:
        raise ValueError("Invalid source vote calendar")
    return held


def signals(panel, removed=None, *, batch=24):
    """For every outer outage re-evaluate all inner single-source deletions.

    Include the unperturbed signal in the bounds. Any missing day or any sign
    disagreement blocks both consensus variants. No prices enter this function.
    """
    if removed is None:
        removed = exclusions(panel, "full")
    if (removed.ndim != 2 or removed.shape[1] != len(panel.sources)
            or removed.dtype != bool or not len(removed) or batch <= 0):
        raise ValueError("Expect at least one Boolean source mask and positive batch size")
    n = len(panel.ends)
    result = {k: np.empty((len(removed), n)) for k in (*RULES, "delta", "low", "high", "dispersion")}
    votes = source_votes(panel)
    source_means = panel.totals / np.maximum(panel.counts, 1)
    present = (panel.counts > 0).astype(np.int64)
    for start in range(0, len(removed), batch):
        idx = slice(start, start + batch)
        keep = ~removed[idx]
        total = keep @ panel.totals
        count = keep @ panel.counts
        delta = _changes(total, count, n)
        # Excluding an already absent source is a no-op, which cannot widen the range.
        include = keep[:, :, None]
        inner = _changes(total[:, None, :] - include * panel.totals,
                         count[:, None, :] - include * panel.counts, n)
        daily_sources = keep @ present
        equal = _changes(keep @ source_means, daily_sources, n)
        result["bounded"][idx] = _bound(keep @ votes, daily_sources, n)
        for key, values in _targets(delta, inner, equal).items():
            result[key][idx] = values
    return result


def _targets(delta, inner, equal):
    result = {}
    lower = np.minimum(delta, inner.min(axis=1))
    upper = np.maximum(delta, inner.max(axis=1))
    original = -np.sign(np.nan_to_num(delta, nan=0.))
    safe = np.where(lower > 0, -lower, np.where(upper < 0, -upper, 0.))
    result["delta"] = delta
    result["low"] = lower
    result["high"] = upper
    result["original"] = original
    result["band"] = original * (abs(delta) > 1 + EPS)
    result["gradual"] = np.clip(-np.nan_to_num(delta, nan=0.), -1., 1.)
    result["consensus"] = np.sign(safe)
    result["guarded"] = np.clip(safe, -1., 1.)
    # Sensitivity of this week's signal, measured without price information.
    dispersion = np.sqrt(np.sum((inner - delta[:, None, :]) ** 2, axis=1))
    result["dispersion"] = dispersion
    size = np.clip(-delta / np.maximum(.75 * dispersion, 1e-10), -1., 1.)
    result["adaptive"] = np.where(abs(size) >= .10, size, 0.)
    result["equal_sources"] = -np.sign(np.nan_to_num(equal, nan=0.))
    return result


def temporary_outages(panel, full):
    """Remove exactly one source for one news week. Only two decisions can change.

    Simulate every source × week, including weeks where the source was silent.
    Use a local strip of two or three news weeks to keep the inner recomputation
    bounded. The first replay decision can be a cash-only warm-up.
    """
    n, weeks = len(panel.sources), len(panel.days) // 7
    offset = len(panel.ends) - (weeks - 1)
    result = {k: np.tile(full[k], (n * weeks, 1)) for k in RULES}
    ids = np.arange(n)
    votes = source_votes(panel)
    for week in range(weeks):
        left, right = max(0, week - 1), min(weeks, week + 2)
        affected = slice(left + offset, right - 1 + offset)
        strip = slice(left * 7, right * 7)
        outage = slice((week - left) * 7, (week - left + 1) * 7)
        rows = slice(n * week, n * (week + 1))
        # Each row deletes one source for the week and leaves its other days intact.
        # Dropping a source changes the baseline and every surviving inner deletion.
        totals, counts = panel.totals[:, strip], panel.counts[:, strip]
        total = np.broadcast_to(totals.sum(axis=0), (n, totals.shape[1])).copy()
        count = np.broadcast_to(counts.sum(axis=0), (n, counts.shape[1])).copy()
        total[:, outage] -= totals[:, outage]
        count[:, outage] -= counts[:, outage]
        inner_total = total[:, None, :] - totals[None, :, :]
        inner_count = count[:, None, :] - counts[None, :, :]
        inner_total[ids, ids, outage] = total[:, outage]
        inner_count[ids, ids, outage] = count[:, outage]
        length = right - left - 1
        delta = _changes(total, count, length)
        inner = _changes(inner_total, inner_count, length)
        mean = totals / np.maximum(counts, 1)
        present = (counts > 0).astype(np.int64)
        eq_sum = np.tile(mean.sum(axis=0), (n, 1))
        eq_count = np.tile(present.sum(axis=0), (n, 1))
        eq_sum[:, outage] -= mean[:, outage]
        eq_count[:, outage] -= present[:, outage]
        positions = _targets(delta, inner, _changes(eq_sum, eq_count, length))
        # In every affected pair this week's source loses its entire vote.
        paired = votes[:, left:right-1]
        positions["bounded"] = _bound(paired.sum(axis=0) - paired, eq_count, length)
        for key in result:
            result[key][rows, affected] = positions[key]
    return result


def _inputs(btc, position, bps):
    ret = np.asarray(btc, dtype=float)
    held = np.asarray(position, dtype=float)
    if (ret.ndim != 1 or not ret.size or held.ndim not in {1, 2} or held.shape[-1] != len(ret)
            or not np.isfinite(ret).all() or not np.isfinite(held).all() or (abs(held) > 1).any()
            or not np.isfinite(bps) or bps < 0):
        raise ValueError("Invalid weekly return, position or fee")
    return ret, held


def account(btc, position, bps=10):
    """Original target-change fee convention. Keep it for the matched comparison."""
    ret, held = _inputs(btc, position, bps)
    turnover = abs(np.diff(held, axis=-1, prepend=0.))
    turnover[..., -1] += abs(held[..., -1])
    net = held * ret - turnover * (bps / 10_000)
    if (net <= -1).any():
        raise ValueError("Capital exhausted")
    return net, turnover


def self_financing(btc, position, bps=10):
    """Alternative cost check. Rebalance drifted notional to post-fee target weights.

    If x is the risky fraction before trading, p the target and c unit cost,
    the fraction left after rebalancing solves y = 1 - c * abs(p*y - x).
    No borrowing rate, cash yield, funding, stop or margin call is modeled.
    """
    ret, held = _inputs(btc, position, bps)
    c = bps / 10_000
    gross = 1 + held * ret
    if c >= 1 or (gross <= 0).any() or (ret <= -1).any():
        raise ValueError("Invalid capital or fee")
    drift = held * (1 + ret) / gross
    prior = np.zeros_like(held)
    prior[..., 1:] = drift[..., :-1]
    sign = np.where(held >= prior, 1., -1.)
    after_cost = (1 + sign * c * prior) / (1 + sign * c * held)
    change = abs(held * after_cost - prior)
    growth = after_cost * gross
    # Final sale/purchase is charged on the drifted amount at the ending price.
    exit_size = growth[..., -1] * abs(drift[..., -1])
    growth[..., -1] -= c * exit_size
    change[..., -1] += exit_size
    if (growth <= 0).any():
        raise ValueError("Capital exhausted after trading")
    return growth - 1, change


def path_metrics(btc, held, bps=10):
    held = np.asarray(held, dtype=float)
    if held.ndim != 1 or len(held) < 2:
        raise ValueError("At least two positions are required for path metrics")
    net, traded = account(btc, held, bps)
    nav = np.r_[1., (1 + net).cumprod()]
    return dict(exposure=np.mean(abs(held)), active=int((abs(held) > EPS).sum()),
                turnover=traded.sum(), net_return=nav[-1] - 1,
                volatility=net.std(ddof=1) * np.sqrt(52),
                drawdown=(nav / np.maximum.accumulate(nav)).min() - 1)


def stress_metrics(btc, full, variants, bps=10):
    """Keep small size changes separate from sign reversals. Include flat transitions."""
    full = np.asarray(full, dtype=float)
    variants = np.asarray(variants, dtype=float)
    if full.ndim != 1 or variants.ndim != 2 or not len(variants):
        raise ValueError("Need one base path and at least one comparison")
    full_net, _ = account(btc, full, bps)
    other_net, _ = account(btc, variants, bps)
    wealth = (1 + other_net).prod(axis=1)
    gap = abs(wealth / (1 + full_net).prod() - 1)
    shift = abs(variants - full)
    opposite = (np.sign(full) * np.sign(variants)) < 0
    # Average over source scenarios, sum over time, normalize by original gross exposure.
    exposure = abs(full).sum()
    rms = np.sqrt(np.mean(full**2))
    return dict(scenarios=len(variants), max_move=shift.max(),
                any_change_weeks=int((shift > EPS).any(axis=0).sum()),
                reversal_weeks=int(opposite.any(axis=0).sum()), reversals=int(opposite.sum()),
                large_changes=int((shift >= .5 - EPS).sum()),
                movement=shift.sum(axis=1).mean() / exposure if exposure > EPS else np.nan,
                rms_movement=np.sqrt(np.mean(shift**2)) / rms if rms > EPS else np.nan,
                worst_gap=gap.max(), p95_gap=np.quantile(gap, .95),
                min_net=wealth.min() - 1, max_net=wealth.max() - 1)
