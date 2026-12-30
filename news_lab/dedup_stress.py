"""Replay raw publisher loss before global or within-publisher deduplication."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import BTC, first_occurrences, ordered_news
from .inference import atomic_parquet
from .robust_feeds import KEEP, WINDOWS, read_feed, read_scores, window_rows
from .robust_prices import read_prices
from .source_study import MAIN, matched, overlay
from .stability import SOURCE_LIMIT, daily_panel, exclusions, path_metrics, signals, stress_metrics
from .transfer import score_later


def restored_by_source(table, sources):
    """Only rows with a repeated key can be restored. Keep all earlier key owners."""
    repeats = (table.title_key.duplicated(keep=False) | table.id.duplicated(keep=False)
               | (table.article_key.ne("") & table.article_key.duplicated(keep=False)))
    possible = table[repeats]
    base = first_occurrences(possible)
    restored = {}
    for source in sources:
        remaining = possible[possible.source != source]
        kept = first_occurrences(remaining)
        restored[source] = remaining.loc[kept & ~base.loc[remaining.index], "id"].tolist()
    return restored


def expand(cache, output, key, device="auto", batch_size=64):
    """Keep each original score and evaluate only the newly eligible headlines."""
    period = WINDOWS[key]
    raw = read_feed(cache, period.feed, True, period, deduplicate=False)
    base = read_scores(output, key)
    table = ordered_news(raw)
    if table.source.isna().any() or (table.groupby("id").source.nunique() > 1).any():
        raise ValueError("Need stable archive IDs belonging to one source each")
    full = window_rows(table.loc[first_occurrences(table)], period)
    if (not full[["id", "source"]].equals(base[["id", "source"]])
            or not (full.timestamp == base.timestamp).all()
            or not full.title.str.contains(BTC).equals(base.btc_title)):
        raise ValueError("Unperturbed inputs do not match the existing replay")
    late = None
    if "last_update" in full:
        updated = pd.to_datetime(full.last_update, utc=True)
        late = int(((updated - full.timestamp) > pd.Timedelta(days=1)).sum())
    within = window_rows(table.loc[first_occurrences(table, within=True)], period)
    extra = within[~within.id.isin(base.id)].copy()
    restored = restored_by_source(table, table.source.unique())
    restored_ids = {item for ids in restored.values() for item in ids}
    if not (restored_ids & set(window_rows(table, period).id)).issubset(set(extra.id)):
        raise AssertionError("Restored row missing from the local deduplication sample")
    print(f"{key}: {len(extra)} extra records, {late} late update timestamps", flush=True)
    extra["btc_title"] = extra.title.str.contains(BTC)
    if len(extra):
        selection = output / "trained/cryptolin/title/selection.json"
        extra = score_later(extra, cache, selection, device, batch_size)[KEEP]
        expanded = pd.concat([base, extra], ignore_index=True)
        expanded = expanded.sort_values(["timestamp", "id"], kind="stable").reset_index(drop=True)
    else:
        expanded = base
    if not expanded.id.is_unique or expanded.id.tolist() != within.id.tolist():
        raise ValueError("Ambiguous IDs after local deduplication")
    atomic_parquet(expanded, output / "stability" / "within" / (key + ".parquet"))
    return base, expanded, restored, late


def scenarios(base, expanded, restored, period, scope):
    """Compare on identical source sets, including sources hidden by deduplication."""
    if scope == "btc":
        base, expanded = base[base.btc_title], expanded[expanded.btc_title]
    extra = expanded[~expanded.id.isin(base.id)]
    lookup = set(extra.id)
    recovered = {s: hits for s, ids in restored.items() if (hits := lookup.intersection(ids))}
    sources = sorted(set(expanded.source) | set(recovered))
    for scheme, frame in (("global", base), ("within", expanded)):
        panel = daily_panel(frame, period, scope)
        standard = signals(panel)
        # When no record is restored, an ordinary deletion on the corresponding
        # panel is exact. Recompute all inner guards for every outer omission.
        removed = signals(panel, exclusions(panel, "one"))
        positions = {k: np.repeat(standard[k], len(sources), axis=0) for k in MAIN}
        restored_rows = affected = 0
        for i, src in enumerate(sources):
            if scheme == "global" and src in recovered:
                rows = extra[extra.id.isin(recovered[src])]
                deleted = pd.concat([frame[frame.source != src], rows], ignore_index=True)
                restored_rows += len(rows)
                affected += 1
                new = signals(daily_panel(deleted, period, scope))
                for k in MAIN:
                    positions[k][i] = new[k][0]
            elif src in panel.sources:
                j = panel.sources.index(src)
                for k in MAIN:
                    positions[k][i] = removed[k][j]
        yield (dict(scheme=scheme, articles=len(frame), active_sources=len(panel.sources),
                    restored=restored_rows, affected_sources=affected),
               sources, standard, positions)


def evaluate(key, btc, base, expanded, restored):
    period = WINDOWS[key]
    for scope in ("all", "btc"):
        for info, sources, full, variants in scenarios(base, expanded, restored, period, scope):
            scales = matched(full)
            for mode in ("signal", "overlay"):
                transform = overlay if mode == "overlay" else np.asarray
                for rule in MAIN:
                    held, other = transform(full[rule][0]), transform(variants[rule])
                    scale = scales.get("matched_" + rule, 1.)
                    control = transform(full["original"][0] * scale)
                    control_stress = stress_metrics(btc, control, transform(variants["original"] * scale))
                    move = abs(held - other)
                    limit = SOURCE_LIMIT * (.25 if mode == "overlay" else 1.)
                    over = int((move > limit + 1e-10).sum())
                    if info["scheme"] == "within" and rule == "bounded" and over:
                        raise AssertionError("Source-local bound failed")
                    i, j = np.unravel_index(move.argmax(), move.shape)
                    yield dict(window=key, scope=scope, mode=mode, rule=rule, **info,
                               moves_above_limit=over, news_scale=scale,
                               scaled_original_gap=control_stress["worst_gap"],
                               source=sources[i], week_ending=str(period.closes[j+1].date()),
                               before=held[j], after=other[i, j],
                               **path_metrics(btc, held), **stress_metrics(btc, held, other))


def run(cache, output, target, device="auto", batch_size=64):
    rows, updates = [], []
    for key in WINDOWS:
        data = expand(cache, output, key, device, batch_size)
        btc = read_prices(cache, key)[0].pct_change(fill_method=None).iloc[1:].to_numpy()
        rows.extend(evaluate(key, btc, *data[:3]))
        if data[-1] is not None:
            updates.append(dict(window=key, articles=len(data[0]), updated_over_24h=data[-1]))
    target.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(updates).to_csv(target / "updates.csv", index=False)
    pd.DataFrame(rows).to_csv(target / "dedup.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--output", type=Path, default=Path("news_output"))
    parser.add_argument("--target", type=Path, default=Path("news_output/stability/report"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    run(**vars(parser.parse_args()))
