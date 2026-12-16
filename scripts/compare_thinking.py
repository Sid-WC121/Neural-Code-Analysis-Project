"""Compare thinking modes on identical cases with paired function resampling."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

from analyze_study import METRICS, interval, validate
from behavior import write_json
from run_model import STRATEGIES, score


def summarize(rows):
    methods = {}
    calls = []
    for method in STRATEGIES:
        predictions = [row["predictions"][method] for row in rows]
        pairs = Counter((row["affected"], pred["affected"]) for row, pred in zip(rows, predictions))
        metrics = score(rows, method)
        methods[method] = {
            **{key: metrics[key] for key in METRICS},
            "missed_changes": pairs[True, False] + pairs[True, None],
            "false_alarms": pairs[False, True],
            "unanswered": metrics["invalid_responses"],
            "unanswered_changed": pairs[True, None],
        }
        calls.extend(call for pred in predictions for call in pred["calls"])
    return {
        "methods": methods,
        "calls": len(calls),
        "calls_at_token_limit": sum(call["stop_reason"] == "length" for call in calls),
        "calls_without_final_content": sum(not call["response"].strip() for call in calls),
        "generated_tokens": sum(call["output_tokens"] for call in calls),
        "duration_seconds": sum(call["duration_seconds"] for call in calls),
    }


def compare(dataset, thinking_off, thinking_on, repetitions, seed):
    off_config = thinking_off["config"]
    on_config = thinking_on["config"]
    if off_config["think"] is not False or on_config["think"] is not True:
        raise ValueError("Expected one thinking-off run and one thinking-on run")
    # The archived runner has a different file hash because its paths were reorganized.
    off_settings, on_settings = (
        {key: value for key, value in config.items() if key not in ("think", "runner_sha256")}
        for config in (off_config, on_config)
    )
    if off_settings != on_settings:
        raise ValueError("The runs must use the same dataset, model, runtime, and generation settings")

    off_rows, off_groups = validate(dataset, thinking_off)
    on_rows, on_groups = validate(dataset, thinking_on)
    modes = {"thinking_off": summarize(off_rows), "thinking_on": summarize(on_rows)}
    groups = list(zip(off_groups, on_groups))
    rng = random.Random(seed)
    samples = {method: {metric: [] for metric in METRICS} for method in STRATEGIES}
    for _ in range(repetitions):
        draw = rng.choices(groups, k=len(groups))
        off_sample = [row for off, _ in draw for row in off]
        on_sample = [row for _, on in draw for row in on]
        for method in STRATEGIES:
            off_score, on_score = score(off_sample, method), score(on_sample, method)
            for metric in METRICS:
                samples[method][metric].append(on_score[metric] - off_score[metric])

    return {
        "cases": len(off_rows),
        "changed_cases": sum(row["affected"] for row in off_rows),
        "source_functions": len(groups),
        "bootstrap": {"cluster": "source function", "repetitions": repetitions, "seed": seed},
        **modes,
        "thinking_on_minus_off": {
            method: {
                metric: {
                    "difference": modes["thinking_on"]["methods"][method][metric]
                    - modes["thinking_off"]["methods"][method][metric],
                    "confidence_interval": interval(samples[method][metric]),
                }
                for metric in METRICS
            }
            for method in STRATEGIES
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--thinking-off", type=Path, required=True)
    parser.add_argument("--thinking-on", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.repetitions < 2:
        parser.error("--repetitions must be at least 2")
    try:
        result = compare(args.dataset.read_bytes(), json.loads(args.thinking_off.read_bytes()),
                         json.loads(args.thinking_on.read_bytes()), args.repetitions, args.seed)
        write_json(args.output, result)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Compared thinking modes on {result['cases']} matched cases")


if __name__ == "__main__":
    main()
