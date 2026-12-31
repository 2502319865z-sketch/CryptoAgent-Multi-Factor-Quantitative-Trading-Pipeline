"""Build an offline bilingual source stress report from aggregate CSVs only.

The independent pure-Python replay also checks every published single-source
path. No price fetch, class labels, article text, credentials or model imports.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date, timedelta
import json
from math import isclose, isfinite, prod, sqrt
from pathlib import Path
from statistics import stdev

RULES = ("original", "guarded", "adaptive", "bounded")
MODES = ("signal", "overlay")
ROOT = Path(__file__).resolve().parents[1] / "docs/stability"
STRINGS = {"window", "scope", "source", "rule", "start", "end", "kind", "archive_feed",
           "first_news", "last_news", "week_ending", "substitute", "calendar", "mode", "seed", "policy",
           "worst_ending", "model", "scheme", "first", "second", "feed", "max_gap_source", "group", "vendors",
           "shift_source", "shift_tuesday", "gap_source", "gap_tuesday"}


def rows(folder, name, *, sparse=False):
    with (folder / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            result = {}
            for key, v in row.items():
                if key.endswith("_sha256"):
                    continue
                if key in STRINGS or sparse or (key == "removed" and "policy" in row):
                    result[key] = v
                elif v:
                    val = float(v)
                    if not isfinite(val):
                        raise ValueError(f"Non-finite value in {name} / {key}")
                    result[key] = int(val) if val.is_integer() else val
            yield result


def check(value, expected, field):
    if not isclose(value, expected, abs_tol=2e-8, rel_tol=1e-8):
        raise ValueError(f"Inconsistent {field}: {value} vs {expected}")


def replay(market, weights, cost=10):
    """Independently reproduce the target-turnover convention and final liquidation."""
    previous, total = 0., 0.
    path = []
    for i, (change, w) in enumerate(zip(market, weights, strict=True)):
        if not -1 <= w <= 1:
            raise ValueError("Unbounded position")
        traded = abs(w - previous) + (abs(w) if i == len(weights) - 1 else 0.)
        previous = w
        total += traded
        path.append(change * w - (traded * cost / 10000))
    return path, total


def value(path):
    return prod(1 + item for item in path)


def positions(changes, original):
    held, seen = original.copy(), set()
    for pair in changes.split():
        week, position = pair.split("=")
        index = int(week) - 1
        if not 0 <= index < len(original) or index in seen:
            raise ValueError("Invalid or repeated week index")
        seen.add(index)
        held[index] = float(position)
    return held


def validate(info, weeks, paths, summary, mode, rule):
    """Reconcile full results, every removal, worst wealth gap, range and number of flips."""
    prices = [r["btc_return"] for r in weeks]
    plain = [r[rule] for r in weeks]

    def convert(sig):
        return [.5 + .25 * w for w in sig] if mode == "overlay" else sig

    held = convert(plain)
    path, turnover = replay(prices, held)
    if mode == "signal":
        for ret, row in zip(path, weeks):
            check(ret, row[rule + "_net"], "weekly return")
    else:
        half = value(replay(prices, [.5] * len(prices))[0])
        check(half - 1, summary["half_net"], "constant base")
        check(value(path) - half, summary["contribution"], "overlay contribution")
        original = [w["original"] for w in weeks]
        scale = summary["news_scale"]
        check(sum(map(abs, plain)), sum(map(abs, original))*scale, "matched news scale")
        def benchmark(target):
            return value(replay(prices, [.5 + .25*scale*z for z in target])[0])
        control = benchmark(original)
        check(control - 1, summary["scaled_original_net"], "scaled original")
        check(max(abs(benchmark(positions(src["original"], original))/control - 1)
                  for src in paths), summary["scaled_original_gap"], "matched worst gap")
    peak = nav = 1.
    dd = 0.
    for r in path:
        nav *= 1 + r
        peak = max(peak, nav)
        dd = min(dd, nav / peak - 1)
    for bps in (0, 5, 25):
        check(value(replay(prices, held, bps)[0]) - 1, summary[f"net_{bps}bps"], "cost sensitivity")
    nets, changes, flips = [], [], 0
    for src in paths:
        alt = convert(positions(src[rule], plain))
        alt_nav = value(replay(prices, alt)[0])
        gap = alt_nav / nav - 1
        check(gap, src[rule + ("_gap" if mode == "signal" else "_overlay_gap")], "source impact")
        move = max(abs(x-y) for x, y in zip(alt, held))
        reverse = sum(x*y < 0 for x, y in zip(alt, held))
        if mode == "signal":
            check(reverse, src[rule + "_reversals"], "reversals")
            check(move, src[rule + "_max_move"], "position change")
        if rule == "bounded" and move > (.2 if mode == "signal" else .05) + 1e-9:
            raise ValueError("Exceeded source limit")
        flips += reverse
        nets.append(alt_nav - 1)
        changes.append(move)
    results = dict(net_return=nav-1, turnover=turnover, drawdown=dd, volatility=stdev(path)*sqrt(52),
                   exposure=sum(map(abs, held))/len(held), active=sum(bool(w) for w in held),
                   min_net=min(nets), max_net=max(nets), scenarios=len(paths), max_move=max(changes),
                   worst_gap=max(abs((1+n)/nav-1) for n in nets), reversals=flips)
    for key, actual in results.items():
        check(actual, summary[key], f"{info['window']}/{info['scope']}/{mode}/{rule}/{key}")


def check_dedup(rows_, tables, meta, weeks):
    """Verify global comparability and the conditions of the within-source cap."""
    expected = {(mode, rule, scheme) for mode in MODES for rule in RULES
                for scheme in ("global", "within")}
    if (len(rows_) != len(expected)
            or {(r["mode"], r["rule"], r["scheme"]) for r in rows_} != expected):
        raise ValueError("Incomplete raw deletion comparison")
    dates = {w["week_ending"] for w in weeks}
    for r in rows_:
        mode, rule = r["mode"], r["rule"]
        limit = .05 if mode == "overlay" else .20
        observed = r["moves_above_limit"]
        if (r["week_ending"] not in dates or r["articles"] < meta["articles"]
                or r["active_sources"] > r["scenarios"]
                or not 0 <= observed <= meta["returns"] * r["scenarios"]
                or (observed > 0) != (r["max_move"] > limit + 1e-9)):
            raise ValueError("Invalid raw deletion comparison")
        check(abs(r["before"] - r["after"]), r["max_move"], "raw source shift")
        lo, hi = r["min_net"], r["max_net"]
        check(max(abs((1+n)/(1+r["net_return"])-1) for n in (lo, hi)),
              r["worst_gap"], "raw source gap")
        if r["scheme"] == "global":
            check(r["articles"], meta["articles"], "raw global count")
            check(r["active_sources"], meta["sources"], "raw global sources")
            for field in ("exposure", "turnover", "net_return", "volatility", "drawdown"):
                check(r[field], tables[mode][rule][field], "raw global " + field)
        elif r["restored"] or (rule == "bounded" and observed):
            raise ValueError("Within-source limit or independence failed")


def packet(folder):
    """Validate the full public study or a local subset built by source_study."""
    info = list(rows(folder, "inputs"))
    studies = {}
    for meta in info:
        window, scope = meta["window"], meta["scope"]
        if (scope not in {"all", "btc"} or not window.isascii() or not window.isalnum()
                or scope in studies.get(window, {})):
            raise ValueError("Unexpected period or scope")

        def select(name, sparse=False):
            return [r for r in rows(folder, name, sparse=sparse)
                    if r.get("window", window) == window and r["scope"] == scope]

        series = "reference" if window == "reference" else "checks"
        weeks = select("weekly_" + series)
        start = date.fromisoformat(meta["start"])
        if (not weeks or len(weeks) != meta["returns"] or start.weekday() != 2
                or weeks[-1]["week_ending"] != meta["end"]
                or any((start + timedelta(weeks=j+1)).isoformat() != row["week_ending"]
                       for j, row in enumerate(weeks))):
            raise ValueError("Inconsistent weekly calendar")
        source_rows = select("sources_" + window)
        sources = {r["source"]: r for r in source_rows}
        paths = select(f"paths_{series}_{scope}", sparse=True)
        if (len(source_rows) != len(sources) or len(sources) != meta["sources"] or len(paths) != len(sources)
                or {r["source"] for r in paths} != set(sources)
                or sum(r["articles"] for r in sources.values()) != meta["articles"]):
            raise ValueError("Missing or duplicated source")
        for path in paths:
            path.update(sources[path["source"]])
        tables = {}
        for mode, name in zip(MODES, ("summary", "overlay")):
            table = {r["rule"]: r for r in select(name)}
            for rule in RULES:
                validate(meta, weeks, paths, table[rule], mode, rule)
            if mode == "signal":
                for rule in RULES[1:]:
                    check(table[rule]["exposure"], table["matched_" + rule]["exposure"], "matched exposure")
                check(table["buy_hold"]["net_return"],
                      value(replay([r["btc_return"] for r in weeks], [1.] * len(weeks))[0])-1, "buy/hold")
            tables[mode] = table
        outage = {}
        for mode, names in (("signal", ["outages", "group_outages"]), ("overlay", ["overlay_outages"])):
            outage[mode] = [row for name in names for row in select(name) if row["rule"] in RULES]
            if len(outage[mode]) != 4 * len(RULES):
                raise ValueError("Missing outage check")
        swaps = select("feed_swap") if (folder / "feed_swap.csv").exists() else []
        vendor_name = "vendor_outages_" + window
        vendor = select(vendor_name) if (folder / (vendor_name + ".csv")).exists() else []
        rolling = select("rolling") if (folder / "rolling.csv").exists() else []
        dedup = select("dedup") if (folder / "dedup.csv").exists() else []
        if dedup:
            check_dedup(dedup, tables, meta, weeks)
        studies.setdefault(window, {})[scope] = dict(
            info=meta, weeks=weeks, sources=paths, tables=tables, outage=outage, swaps=swaps,
            drift=select("drift"), vendor=vendor, rolling=rolling, dedup=dedup)
    if not studies or any(set(p) != {"all", "btc"} for p in studies.values()):
        raise ValueError("Both headline scopes required")
    return studies


def delays(folder, sizes):
    """Reconcile 24-hour delay scenarios with the clean publisher-local run."""
    table = list(rows(folder, "delays"))
    key = lambda r: (r["window"], r["feed"], r["scope"], r["rule"])
    ref = {key(r): r for r in sizes if r["rule"] in ("original", "bounded")}
    expected = {(k, p) for k in ref for p in ("arrival", "dated", "quarantine")}
    if len(table) != len(expected) or {(key(r), r["policy"]) for r in table} != expected:
        raise ValueError("Incomplete delay table")
    counts = {}
    for r in table:
        k, policy = key(r), r["policy"]
        control = ref[k]
        check(r["weeks"], control["weeks"], "delay horizon")
        check(r["net_return"], control["net_return"], "delay reference net")
        latest = 3 if policy == "arrival" else 1
        if (not 0 <= r["above_five"] <= r["changed"] <= r["incidents"] <= r["articles"]
                or not r["changed"] <= r["changed_targets"] <= latest*r["changed"]
                or r["max_affected"] > latest or r["mean_abs_gap"] > r["worst_gap"] + 1e-9
                or r["articles"] > control["articles"]):
            raise ValueError("Invalid delay counts or gap")
        check(r["incidents"], counts.setdefault(k[:3], r["incidents"]), "delay incidents")
        extreme = max(abs((1+r[name])/(1+r["net_return"]) - 1) for name in ("min_net", "max_net"))
        check(r["worst_gap"], extreme, "delay extreme")
        check(r["worst_gap"], abs(r["signed_gap"]), "signed delay gap")
        if r["max_move"] > 1e-10:
            check(abs(r["after"] - r["before"]), r["max_move"], "delay target move")
            tuesday = date.fromisoformat(r["shift_tuesday"])
            end = date.fromisoformat(r["week_ending"])
            if tuesday.weekday() != 1 or (end-tuesday).days not in [8, 15, 22][:latest]:
                raise ValueError("Invalid delay decision date")
        if k[-1] == "bounded" and r["max_move"] > (.05 if policy == "quarantine" else .10) + 1e-9:
            raise ValueError("Invalid delay shift")
    return table


def followup(folder, studies):
    """Check late replays and reconcile the separate activity and shared-ID diagnostics."""
    observed, sparse = folder.parent / "observed", folder.parent / "sparse"
    if not (observed / "replay.csv").exists():
        return {}
    late = list(rows(observed, "replay"))
    history = list(rows(observed, "weekly"))
    swaps = list(rows(observed, "swaps"))
    index = {(a["window"], a["feed"], a["scope"], a["rule"]): a for a in late}
    expected = {(w, f, sc, rule) for w, feeds in (("long", ("gdelt",)),
                ("short", ("gdelt", "doyle", "tigzig"))) for f in feeds
                for sc in ("theme", "btc") for rule in ("original", "bounded")}
    if set(index) != expected or len(late) != len(index):
        raise ValueError("Incomplete later archive comparison")
    for (window, feed, scope, rule), row in index.items():
        weeks = [w for w in history if (w["window"], w["feed"], w["scope"]) == (window, feed, scope)]
        n = 22 if window == "long" else 4
        if (len(weeks) != n or row["weeks"] != n or any(
                date.fromisoformat(w["week_ending"]) != date(2026, 12, 23) - timedelta(weeks=n-j-1)
                for j, w in enumerate(weeks))):
            raise ValueError("Unexpected late check calendar")
        market = [w["btc_return"] for w in weeks]
        held = [w[rule] for w in weeks]
        net, traded = replay(market, held)
        for week, item in zip(weeks, net):
            check(item, week[rule + "_net"], "late weekly net")
        check(traded, row["turnover"], "late turnover")
        check(value(net) - 1, row["net_return"], "late net")
        check(value(replay(market, [.5] * n)[0]) - 1, row["half_net"], "late base")
        check(sum(abs(h-.5) * 4 for h in held)/n, row["avg_signal"], "late news size")
        sources = [r for r in rows(observed, f"sources_{window}_{scope}") if r["feed"] == feed]
        if (len(sources) != row["sources"] or sum(r["articles"] for r in sources) != row["articles"]
                or len({r["source"] for r in sources}) != len(sources)):
            raise ValueError("Invalid late source counts")
        check(max(abs(r[rule + "_gap"]) for r in sources), row["worst_gap"], "late max gap")
        check(max(r[rule + "_move"] for r in sources), row["max_move"], "late max shift")
        if rule == "bounded" and row["max_move"] > .05 + 1e-9:
            raise ValueError("Late deletion exceeded 5 pp")
    for row in swaps:
        first, second = [index["short", row[k], row["scope"], row["rule"]]["net_return"]
                         for k in ("first", "second")]
        check(abs((1+second)/(1+first)-1), row["gap"], "late archive gap")
    result = {"late": late, "swaps": swaps}
    if (sparse / "smoothing.csv").exists():
        sizes = list(rows(sparse, "smoothing"))
        shared = list(rows(sparse, "shared"))
        outages = list(rows(sparse, "outages"))
        if len(sizes) != 66 or len(shared) != 238 or len(outages) != 48 or len(swaps) != 12:
            raise ValueError("Missing activity or overlap comparison")
        for row in sizes:
            if row["rule"] != "original" and (row["avg_signal"] > row["mean_ceiling"] + 1e-9
                                             or row["max_move"] > .05 + 1e-9):
                raise ValueError("Activity comparison exceeds target limits")
            if row["rule"] == "unsmoothed":
                continue
            name, feed, scope, rule = [row[k] for k in ("window", "feed", "scope", "rule")]
            if name in ("short", "long"):
                base = index[name, feed, scope, rule]
            else:
                matches = [r for r in studies.get(name, {}).get(scope, {}).get("dedup", [])
                           if r["scheme"] == "within" and r["mode"] == "overlay" and r["rule"] == rule]
                if not matches:
                    continue
                base = matches[0]
            for field in ("articles", "worst_gap", "max_move", "net_return", "drawdown"):
                check(row[field], base[field], "activity " + field)
        for row in shared + outages:
            check((1+row["net_return"])/(1+row["base_net"]) - 1, row["gap"], "joint loss")
        result.update(sizes=sizes, shared=shared, outages=outages)
        if (folder.parent / "delays.csv").exists():
            result["delays"] = delays(folder.parent, sizes)
        if any(sparse.glob('votes_*.csv')):
            from .outage_lab import books
            result['books'] = books(folder)
    return result


def render(folder, output):
    data = packet(folder)
    def encode(obj):
        payload = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        return payload.replace("<", r"\u003c")
    extra = followup(folder, data)
    template = Path(__file__).with_name("stability.html").read_text(encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    page = template.replace("{{FOLLOWUP}}", encode(extra)).replace("{{STUDIES}}", encode(data))
    output.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=Path("news_output/stability.html"))
    args = parser.parse_args()
    render(args.folder, args.output)
    print(f"Validated single-source paths and wrote {args.output}")
