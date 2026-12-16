"""Estimate paired confidence intervals by resampling whole source functions."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import quantiles

from behavior import DATA, RESULTS, outcome_value, write_json
from run_model import STRATEGIES, decision, predicted_outcome, score, select_examples

METRICS = ("balanced_accuracy", "f1")
COMPARISONS = (("marked", "direct"), ("predict_outputs", "direct"), ("predict_outputs", "marked"))


def interval(samples):
    cutoffs = quantiles(samples, n=40, method="inclusive")
    return [cutoffs[0], cutoffs[-1]]


def validate(ground_truth, report):
    if sha256(ground_truth).hexdigest() != report["config"]["dataset_sha256"]:
        raise ValueError("Prediction report was generated from a different dataset")
    expected = select_examples(ground_truth, report["config"].get("variant"))
    rows = report["cases"]
    if len(expected) != len(rows) or "overall" not in report:
        raise ValueError("The prediction run is incomplete")
    if len({case["case_id"] for case in expected}) != len(expected):
        raise ValueError("Ground truth has duplicate case IDs")

    groups = defaultdict(list)
    for case, row in zip(expected, rows):
        affected = outcome_value(case["original_outcome"]) != outcome_value(case["modified_outcome"])
        if (case["case_id"], case["task_id"], case["edit_type"], affected) != (
            row["case_id"], row["task_id"], row["edit_type"], row["affected"]
        ) or affected != case["affected"]:
            raise ValueError(f"The prediction row disagrees with ground truth for {case['case_id']}")
        for strategy in STRATEGIES:
            entry = row["predictions"][strategy]
            responses = entry["calls"]
            if len(responses) != (2 if strategy == "predict_outputs" else 1):
                raise ValueError(f"Incorrect call count for {case['case_id']} in {strategy}")
            try:
                if strategy == "predict_outputs":
                    guess = predicted_outcome(responses[0]) != predicted_outcome(responses[1])
                else:
                    guess = decision(responses[0])
            except (ValueError, SyntaxError, TypeError, RecursionError):
                guess = None
            if guess is not entry["affected"]:
                raise ValueError(f"Saved decision disagrees with model response for {case['case_id']}")
        groups[case["task_id"]].append(row)
    variants = defaultdict(Counter)
    for row in rows:
        variant = row["case_id"].rsplit(".", 1)[0]
        variants[row["task_id"], variant][row["affected"]] += 1
    case_counts = {len(group) for group in groups.values()}
    if len(groups) < 2:
        raise ValueError("At least two source functions are needed for confidence intervals")
    if case_counts not in ({4}, {8}) or any(
        counts != {True: 2, False: 2} for counts in variants.values()
    ):
        raise ValueError("Expected one or two balanced four-case variants per function across the dataset")
    return rows, list(groups.values())


def analyze(ground_truth, report, repetitions, seed):
    rows, groups = validate(ground_truth, report)
    observed = {strategy: score(rows, strategy) for strategy in STRATEGIES}
    if observed != report["overall"]:
        raise ValueError("Overall metrics disagree with the saved model responses")
    by_edit_type = {}
    for kind in sorted({row["edit_type"] for row in rows}):
        matching = [row for row in rows if row["edit_type"] == kind]
        by_edit_type[kind] = {strategy: score(matching, strategy) for strategy in STRATEGIES}
    if by_edit_type != report["by_edit_type"]:
        raise ValueError("Edit-type metrics disagree with the saved model responses")
    samples = defaultdict(list)
    differences = defaultdict(list)
    rng = random.Random(seed)
    for _ in range(repetitions):
        # All methods see the same bootstrap draw, including repeated functions.
        draw = [row for group in rng.choices(groups, k=len(groups)) for row in group]
        scores = {strategy: score(draw, strategy) for strategy in STRATEGIES}
        for metric in METRICS:
            for strategy in STRATEGIES:
                samples[strategy, metric].append(scores[strategy][metric])
            for left, right in COMPARISONS:
                differences[left, right, metric].append(scores[left][metric] - scores[right][metric])

    return {
        "config": report["config"],
        "source_functions": len(groups),
        "edits": len(rows) // 4,
        "cases": len(rows),
        "affected": sum(row["affected"] for row in rows),
        "bootstrap": {"cluster": "source function", "paired": True, "repetitions": repetitions,
                      "seed": seed, "confidence_level": 0.95, "interval": "percentile"},
        "overall": {
            strategy: {**observed[strategy], "confidence_intervals": {
                metric: interval(samples[strategy, metric]) for metric in METRICS
            }}
            for strategy in STRATEGIES
        },
        "comparisons": [
            {"method": left, "reference": right, "metrics": {
                metric: {"difference": observed[left][metric] - observed[right][metric],
                         "confidence_interval": interval(differences[left, right, metric])}
                for metric in METRICS
            }}
            for left, right in COMPARISONS
        ],
        "by_edit_type": by_edit_type,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA / "single_edit" / "ground_truth.json")
    parser.add_argument("--predictions", type=Path, default=RESULTS / "single_edit" / "predictions.json")
    parser.add_argument("--output", type=Path, default=RESULTS / "single_edit" / "analysis.json")
    parser.add_argument("--repetitions", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.repetitions < 2:
        parser.error("--repetitions must be at least 2")
    try:
        result = analyze(args.dataset.read_bytes(), json.loads(args.predictions.read_bytes()),
                         args.repetitions, args.seed)
        write_json(args.output, result)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Saved paired confidence intervals for {result['cases']} cases to {args.output}")


if __name__ == "__main__":
    main()
