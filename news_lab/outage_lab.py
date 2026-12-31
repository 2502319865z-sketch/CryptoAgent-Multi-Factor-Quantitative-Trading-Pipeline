"""Reprice simultaneous publisher outages from weekly aggregates, using only Python."""
from __future__ import annotations

import argparse
import csv
from datetime import date, timedelta
import json
from pathlib import Path

from .stability_report import ROOT, check, replay, rows, value


def decode(tokens, length):
    """Week 1 is the first input week. Day bit 0 denotes Wednesday."""
    entries, prev, previous = [], -1, 0
    for token in tokens.split():
        a, b, c, d = token.split(":")
        i, n, days, direction = int(a)-1, int(b), int(c, 16), int(d)
        if (not prev < i < length or not 1 <= days < 128 or n < days.bit_count()
                or abs(direction) > 1 or (direction and (prev < 0 or prev != i-1))):
            raise ValueError("Invalid weekly publisher token")
        paired = min(n, previous) if prev == i-1 else 0
        vote = .2 * direction * paired / (paired + 5)
        entries.append((i, n, days, vote))
        prev, previous = i, n
    if not entries:
        raise ValueError("Empty publisher history")
    return entries


def components(book):
    length = len(book["market"]) + book["offset"]
    votes = [0.] * length
    counts = [[0]*7 for _ in range(length)]
    parts = {}
    for source, tokens in book["sources"]:
        if not source or source in parts:
            raise ValueError("Empty or repeated publisher")
        records = decode(tokens, length)
        for i, _, bits, vote in records:
            votes[i] += vote
            for day in range(7):
                counts[i][day] += (bits >> day) & 1
        parts[source] = records
    return votes, counts, parts


def weights(totals, offset, missing=()):
    """Subtract missing contributions before applying the 14-day coverage ceiling."""
    raw, daily, parts = totals
    if len(missing) != len(set(missing)) or set(missing) - set(parts):
        raise ValueError("Expected distinct, known sources")
    votes, counts = raw[:], [row[:] for row in daily]
    for source in missing:
        for i, _, days, vote in parts[source]:
            votes[i] -= vote
            for day in range(7):
                counts[i][day] -= (days >> day) & 1
    low = [min(r) for r in counts]
    out = []
    for i in range(offset, len(votes)):
        limit = min(1., .2*min(low[i-1], low[i])) if i else 0.
        signal = min(limit, max(-limit, votes[i])) if abs(votes[i]) >= 1e-12 else 0.
        out.append(.5 + .25 * signal)
    return out


def summarize(book, missing, bps=10):
    if not 0 <= bps <= 10000:
        raise ValueError("Expected a cost between 0 and 10,000 bps")
    totals = components(book)
    market, offset = book["market"], book["offset"]
    full, changed = [weights(totals, offset, names) for names in ([], missing)]
    base = value(replay(market, full, bps)[0])
    path, turnover = replay(market, changed, bps)
    nav, peak, dd = 1., 1., 0.
    for step in path:
        nav *= 1 + step
        peak = max(peak, nav)
        dd = min(dd, nav/peak - 1)
    return dict(period=book["window"], feed=book["feed"], scope=book["scope"], removed=list(missing),
                weeks=len(market), cost_bps=bps, full_net=base-1, net_return=nav-1, gap=nav/base-1,
                turnover=turnover, drawdown=dd, max_move=max(abs(x-y) for x, y in zip(full, changed)),
                changed_weeks=sum(abs(x-y) > 1e-10 for x, y in zip(full, changed)))


def verify(book, result):
    totals = components(book)
    _, _, parts = totals
    check(len(parts), result["sources"], "vote sources")
    check(sum(n for records in parts.values() for _, n, _, _ in records), result["articles"], "votes")
    market, offset = book["market"], book["offset"]
    dates = [date.fromisoformat(d) for d in book["dates"]]
    if (len(dates) != len(market) or len(dates) != result["weeks"] or not dates
            or dates[0].weekday() != 2 or any(b-a != timedelta(weeks=1) for a, b in zip(dates, dates[1:]))):
        raise ValueError("Invalid weekly publisher calendar")
    pos = weights(totals, offset)
    path, traded = replay(market, pos)
    full = value(path)
    check(traded, result["turnover"], "publisher-local turnover")
    check(sum(pos)/len(pos), result["exposure"], "publisher-local exposure")
    for fee in (0, 5, 25):
        check(value(replay(market, pos, fee)[0])-1, result[f"net_{fee}bps"], "publisher-local fees")
    check(full-1, result["net_return"], "publisher-local net")
    check(sum(abs(w-.5)*4 for w in pos)/len(pos), result["avg_signal"], "publisher news size")
    worst = shift = 0.
    impact = {}
    for key in parts:
        alt = weights(totals, offset, (key,))
        gap = value(replay(market, alt)[0])/full-1
        impact[key] = gap
        worst = max(worst, abs(gap))
        shift = max(shift, max(abs(x-y) for x, y in zip(alt, pos)))
    check(worst, result["worst_gap"], "publisher-local worst gap")
    check(shift, result["max_move"], "publisher-local maximum move")
    if shift > .05 + 1e-10:
        raise ValueError("Source bound exceeded")
    book["impact"] = [impact[key] for key in parts]


def books(folder=ROOT):
    """Each scope uses the matching price clock. Never include underlying text or scores."""
    sparse, observed = folder.parent / "sparse", folder.parent / "observed"
    records = {}
    for file in sorted(sparse.glob("votes_*.csv")):
        with file.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                key = (row["window"], row["feed"], row["scope"])
                records.setdefault(key, []).append((row["source"], row["weeks"]))
    if not records:
        return []
    series = {}
    for directory, name in ((folder, "weekly_reference"), (folder, "weekly_checks"), (observed, "weekly")):
        if not (directory / (name + ".csv")).exists():
            continue
        for w in rows(directory, name):
            series.setdefault((w["window"], w.get("feed"), w["scope"]), []).append(w)
    results = []
    for entry in rows(sparse, "smoothing"):
        if entry["rule"] != "bounded":
            continue
        window, feed, scope = key = entry["window"], entry["feed"], entry["scope"]
        clock = series.get(key) or series.get((window, None, scope))
        if not clock or key not in records:
            raise ValueError(f"Missing clock or votes for {key}")
        book = dict(window=window, feed=feed, scope=scope, offset=int(window != "reference"),
                    dates=[w["week_ending"] for w in clock], market=[w["btc_return"] for w in clock],
                    sources=records.pop(key), worst=entry["worst_gap"])
        verify(book, entry)
        if window in ("long", "short"):
            indices = {s["source"]: s["bounded_gap"] for s in rows(observed, f"sources_{window}_{scope}")
                       if s["feed"] == feed}
            for (source, _), gap in zip(book["sources"], book["impact"], strict=True):
                check(gap, indices[source], "observed publisher gap")
        results.append(book)
    if records:
        raise ValueError("Unmatched weekly votes")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--window", default="reference")
    parser.add_argument("--feed", help="Required for short, e.g. doyle, gdelt, tigzig")
    parser.add_argument("--scope", choices=["all", "theme", "btc"], default="all")
    parser.add_argument("--remove", nargs="*", default=[])
    parser.add_argument("--list", action="store_true", help="Show publisher IDs for this window")
    parser.add_argument("--bps", type=float, choices=(0, 5, 10, 25), default=10)
    args = parser.parse_args()
    options = [b for b in books(args.folder) if b["scope"] == args.scope and b["window"] == args.window
               and (not args.feed or args.feed == b["feed"])]
    if len(options) != 1:
        parser.error("Choose one available window, headline scope and archive")
    selected = options[0]
    if args.list:
        print("\n".join(s for s, _ in selected["sources"]))
    else:
        try:
            print(json.dumps(summarize(selected, args.remove, args.bps), allow_nan=False, indent=2))
        except ValueError as exc:
            parser.error(str(exc))
