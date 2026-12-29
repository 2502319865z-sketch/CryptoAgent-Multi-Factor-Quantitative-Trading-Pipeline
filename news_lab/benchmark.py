"""Matched VADER and FinBERT benchmarks, with optional validation-based tuning."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import audit
from .classical import candidates
from .data import texts_for
from .experiment import SPLITS, TASKS, development, read_json, save_json, validate_task
from .inference import common_options, load_and_score
from .resources import ASSETS, CORPORA, MODEL_REV, digest
from .scoring import P_COLS, standard_predictions
from .selection import check_selection, select, tuned_probabilities


def predict_selected(cache, train, inputs, decision, device="auto", batch_size=64):
    """No test labels allowed. Refit only the exact controls selected on validation."""
    if "target" in inputs or "market_direction" in inputs:
        raise ValueError("Remove reference labels before prediction")
    view = decision["view"]
    specs = decision["entries"]
    names = {v["name"]: k for k, v in specs.items() if k != "finbert_tuned"}
    hard, probabilities = {}, {}
    for name, prediction, prob, params in candidates(train, inputs, view, names=names):
        family = names[name]
        if specs[family]["params"] != params:
            raise ValueError(f"Training parameters changed for {family}")
        hard[family] = prediction
        if prob is not None:
            probabilities[family] = prob
    if set(hard) != set(names.values()):
        raise ValueError("Selected supervised candidate missing")
    if "finbert_tuned" in specs:
        params = specs["finbert_tuned"]["params"]
        if params["recipe"]["source"] != decision["source"] or params["recipe"]["view"] != view:
            raise ValueError("Fine-tuned checkpoint belongs to another task")
        p = tuned_probabilities(cache, texts_for(inputs, view), params, device, batch_size)
        hard["finbert_tuned"] = p.argmax(axis=1)
        probabilities["finbert_tuned"] = p
    return hard, probabilities


def held_out(frame, source):
    train, val = development(frame, source)
    test = frame.loc[frame.split.eq("test")].reset_index(drop=True)
    if (test.empty or not test.timestamp.ge(SPLITS[source][1]).all()
            or len(train) + len(val) + len(test) != len(frame)):
        raise ValueError("Inconsistent held-out window")
    return train, val, test


def evaluate_test(cache, frame, source, view, out, *, selected=False, device="auto", batch_size=64):
    train, val, test = held_out(frame, source)
    previous = pd.concat([train, val], ignore_index=True)
    inputs = test.drop(columns=["target", "market_direction", "direction_votes", "vote_margin",
                               "unanimous"], errors="ignore")
    preds = standard_predictions(inputs)
    probabilities = {"finbert": inputs[P_COLS].to_numpy()}
    info = dict(
        source=source, view=view, revision=MODEL_REV, dataset=ASSETS[CORPORA[source]].sha256,
        classes=list(TASKS[source]), train_n=len(train), validation_n=len(val), test_n=len(test),
        first=str(test.timestamp.min()), last=str(test.timestamp.max()),
        truncations=int(inputs.truncated.sum()), phrase_hits=int(inputs.phrase_hit.sum()),
        changed_scores=int(inputs.custom_vader.ne(inputs.phrase_vader).sum()),
        selection=None,
    )
    if selected:
        path = out / "selection.json"
        decision = read_json(path)
        check_selection(train, val, source, view, decision)
        info.update(selection=digest(path), selected=decision["selected"])
        hard, probs = predict_selected(cache, train, inputs, decision, device, batch_size)
        preds.update(hard)
        probabilities.update(probs)
    else:
        majority = int(np.argmax(np.bincount(train.target)))
        preds["majority"] = np.full(len(test), majority)
    scores = audit(test, previous, preds, probabilities, source, out)
    save_json(out / "manifest.json", info)
    print(f"Test: {source}/{view} → {out}")
    print(scores[["model", "n", "accuracy", "macro_f1", "f1_low", "f1_high"]].round(4).to_string(index=False))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_options(parser)
    parser.add_argument("--output", type=Path, default=Path("news_output"))
    parser.add_argument("--source", choices=[*TASKS, "both"], default="cryptolin")
    parser.add_argument("--view", choices=["title", "summary"], default="title")
    parser.add_argument("--stage", choices=["baseline", "select", "test"], default="baseline")
    parser.add_argument("--with-training", action="store_true",
                        help="Use checkpoints from news_lab.sweep for selection and evaluation")
    args = parser.parse_args()
    if args.stage == "baseline" and args.with_training:
        parser.error("Use --stage select or --stage test to evaluate training runs")
    sources = list(TASKS) if args.source == "both" else [args.source]
    if args.view == "summary" and sources != ["dlt"]:
        parser.error("Only --source dlt has a summary")
    mode = "trained" if args.with_training else "controls"
    if args.stage == "baseline":
        mode = "baseline"
    for source in sources:
        validate_task(source, args.view)
        out = args.output / mode / source / args.view
        if args.stage == "test" and not (out / "selection.json").is_file():
            parser.error(f"Run --stage select with matching options first. Missing {out}/selection.json")
        frame = load_and_score(args.cache, source, args.view, args.offline, device=args.device,
                               batch_size=args.batch_size, refresh=args.refresh)
        if args.stage == "select":
            select(args.cache, frame, source, args.view, out, neural=args.with_training)
        else:
            evaluate_test(args.cache, frame, source, args.view, out, selected=args.stage == "test",
                          device=args.device, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
