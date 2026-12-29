"""Reproduce the development sweep. Only training and validation windows are used."""
import argparse
from pathlib import Path

from .train import Recipe, train_recipe

SEEDS = (17, 42, 97)


def pilot(source):
    common = [Recipe(source, blocks=0, lr=5e-5), Recipe(source)]
    if source == "cryptolin":
        return common + [
            Recipe(source, weighting="uniform"),
            Recipe(source, blocks=4, lr=1e-5),
            Recipe(source, blocks=4, weighting="balanced"),
            Recipe(source, blocks=8, lr=1e-5),
        ]
    if source == "dlt":
        return common + [Recipe(source, blocks=4, lr=1e-5, weighting="balanced")]
    raise ValueError(f"Unknown task: {source}")


def shortlist(source):
    """Two promising pilot settings per target, plus a deeper or lighter comparator."""
    if source == "cryptolin":
        return [Recipe(source, blocks=8, lr=1e-5),
                Recipe(source, blocks=4, weighting="balanced"), Recipe(source)]
    if source == "dlt":
        return [Recipe(source, blocks=4, lr=1e-5, weighting="balanced"),
                Recipe(source), Recipe(source, blocks=8, lr=1e-5)]
    raise ValueError(f"Unknown task: {source}")


def jobs(source, phase):
    if phase in {"pilot", "all"}:
        for recipe in pilot(source):
            yield recipe, [17]
    if phase in {"replicate", "all"}:
        for recipe in shortlist(source):
            yield recipe, list(SEEDS)
    if phase in {"summary", "all"} and source == "dlt":
        yield Recipe(source, view="summary", blocks=4, lr=1e-5, weighting="balanced"), list(SEEDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    parser.add_argument("--source", choices=["cryptolin", "dlt", "both"], default="both")
    parser.add_argument("--phase", choices=["pilot", "replicate", "summary", "all"], default="all")
    args = parser.parse_args()
    if args.source == "cryptolin" and args.phase == "summary":
        parser.error("Only DLT provides article descriptions")
    sources = ["cryptolin", "dlt"] if args.source == "both" else [args.source]
    for source in sources:
        for recipe, seeds in jobs(source, args.phase):
            train_recipe(args.cache, recipe, seeds, device=args.device, offline=args.offline)


if __name__ == "__main__":
    main()
