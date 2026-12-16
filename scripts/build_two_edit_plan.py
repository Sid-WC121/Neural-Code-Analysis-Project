"""Select balanced cases with both planned single edits applied together."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess

from behavior import DATA, read_jsonl, write_json
from build_single_edit_plan import screen_variants
from prepare_ground_truth import IMAGE, apply_variant, image_digest


def select(selection, benchmark, image, seed):
    task_id = selection["id"]
    entry_point = selection["function"]
    changes = [{key: edit[key] for key in ("type", "before", "after")} for edit in selection["edits"]]
    if len(changes) != 2:
        raise ValueError(f"Expected two single edits for task {task_id}")
    log = {"id": task_id, "function": entry_point, "edit_types": [change["type"] for change in changes]}
    if changes[0]["before"] == changes[1]["before"]:
        return None, {**log, "excluded": "Both edits target the same source line"}

    task = benchmark[task_id]
    source = task["prompt"].rstrip("\n") + "\n" + task["canonical_solution"]
    variant = {"type": "compound", "changes": changes}
    combined = apply_variant(source, variant)
    screened = screen_variants(source, task["tests"], entry_point, [combined], image)
    log["test_inputs"] = screened["input_count"]
    if not screened["viable"]:
        return None, {**log, "excluded": "Fewer than two changed or two unchanged returning inputs"}

    _, changed, unchanged = screened["viable"][0]
    rng = random.Random(f"{seed}:{task_id}")
    inputs = rng.sample(changed, 2) + rng.sample(unchanged, 2)
    rng.shuffle(inputs)
    variant["inputs"] = inputs
    return {"id": task_id, "function": entry_point, "edits": [variant]}, {
        **log, "eligible_changed_inputs": len(changed), "eligible_unchanged_inputs": len(unchanged),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DATA / "single_edit" / "cases.json")
    parser.add_argument("--benchmark", type=Path, default=DATA / "mceval_hard.jsonl")
    parser.add_argument("--output", type=Path, default=DATA / "two_edits" / "cases.json")
    parser.add_argument("--selection", type=Path, default=DATA / "two_edits" / "selection.json")
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        image = image_digest(args.image)
        plan_bytes = args.plan.read_bytes()
        rows = json.loads(plan_bytes)
        benchmark = {task["id"]: task for task in read_jsonl(args.benchmark)}
        select_task = partial(select, benchmark=benchmark, image=image, seed=args.seed)
        with ThreadPoolExecutor(max_workers=4) as workers:
            selected, log = zip(*workers.map(select_task, rows))
        plan = [row for row in selected if row is not None]
        if len(plan) < 2:
            raise ValueError("Fewer than two functions had a balanced combined variant")
        write_json(args.selection, {
            "seed": args.seed,
            "single_edit_plan_sha256": sha256(plan_bytes).hexdigest(),
            "benchmark_sha256": sha256(args.benchmark.read_bytes()).hexdigest(),
            "python_image": image,
            "tasks": list(log),
        })
        write_json(args.output, plan)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Saved {len(plan)} two-edit variants from {len(rows)} functions")


if __name__ == "__main__":
    main()
