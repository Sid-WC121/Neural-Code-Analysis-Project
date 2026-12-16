"""Build the ground-truth examples from McEval-Hard Python tasks."""

import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from uuid import uuid4

from behavior import DATA, outcome_value, read_jsonl, write_json

# Docker Hub official Python 3.11.18 slim-trixie image used in both experiments.
IMAGE = "python@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535"
PROBE = """
import ast
from contextlib import redirect_stdout
from io import StringIO
import json

def call(args):
    with redirect_stdout(StringIO()):
        scope = {"__name__": "__main__"}
        exec(program, scope)
        try:
            value = scope[entry_point](*ast.literal_eval(args))
        except Exception as exc:
            return {"kind": "exception", "value": type(exc).__name__}
        return {"kind": "return", "value": repr(value)}

print(json.dumps([[call(args), call(args)] for args in inputs]))
"""


def run_python(script, image):
    """Execute benchmark code in a constrained Python container."""
    name = f"neural-pilot-{uuid4().hex}"
    cmd = [
        "docker", "run", "--rm", "--name", name, "--pull", "never",
        "--network", "none", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--user", "65534:65534",
        "--memory", "256m", "--pids-limit", "64", "--cpus", "1",
        "-e", "PYTHONHASHSEED=0", "-i", image, "python", "-B", "-",
    ]
    try:
        result = subprocess.run(cmd, input=script, capture_output=True, text=True, timeout=30)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10)
        raise
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"Docker exited with status {result.returncode}")
    return result.stdout


def image_digest(image):
    return subprocess.check_output(
        ["docker", "image", "inspect", image, "--format", "{{if .RepoDigests}}{{index .RepoDigests 0}}{{else}}{{.Id}}{{end}}"],
        text=True,
    ).strip()


def model_source(source, entry_point):
    """Keep the code and omit benchmark docstrings, examples and comments."""
    tree = ast.parse(source)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == entry_point)
    if ast.get_docstring(function) is not None:
        del function.body[0]
    return ast.unparse(tree)


def apply_edit(source, edit):
    before, after = edit["before"], edit["after"]
    if not before or before == after or source.count(before) != 1:
        raise ValueError(f"Edit must replace one unique fragment: {before!r}")
    return source.replace(before, after, 1)


def apply_variant(source, variant):
    for change in variant.get("changes", (variant,)):
        source = apply_edit(source, change)
    return source


def observe(source, entry_point, inputs, image):
    script = f"program = compile({source!r}, '<candidate>', 'exec')\n"
    script += f"entry_point = {entry_point!r}\ninputs = {list(inputs)!r}\n" + PROBE
    outcomes = json.loads(run_python(script, image))
    if len(outcomes) != len(inputs):
        raise ValueError(f"Incomplete observations for {entry_point}")
    observed = {}
    for args, (first, second) in zip(inputs, outcomes):
        if outcome_value(first) != outcome_value(second):
            raise ValueError(f"Non-deterministic outcome for {entry_point}{args}")
        observed[args] = first
    return observed


def prepare(benchmark_path, plan_path, image):
    benchmark = {row["id"]: row for row in read_jsonl(benchmark_path)}
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    examples, validated = [], []
    for selection in plan:
        task = benchmark[selection["id"]]
        entry_point = selection["function"]
        original = task["prompt"].rstrip("\n") + "\n" + task["canonical_solution"]
        try:
            run_python(original + "\n\n" + task["tests"], image)
            original_for_model = model_source(original, entry_point)
            all_inputs = dict.fromkeys(args for edit in selection["edits"] for args in edit["inputs"])
            original_outcomes = observe(original_for_model, entry_point, all_inputs, image)
            if observe(original, entry_point, all_inputs, image) != original_outcomes:
                raise ValueError("Removing docstrings and comments changed the original outcomes")
            for edit_number, edit in enumerate(selection["edits"], 1):
                modified = model_source(apply_variant(original, edit), entry_point)
                inputs = edit["inputs"]
                if len(inputs) != 4 or len(set(inputs)) != len(inputs):
                    raise ValueError("Each edit needs four distinct inputs")
                modified_outcomes = observe(modified, entry_point, inputs, image)
                counts = Counter()
                for input_number, args in enumerate(inputs, 1):
                    before, after = original_outcomes[args], modified_outcomes[args]
                    affected = outcome_value(before) != outcome_value(after)
                    counts[affected] += 1
                    examples.append({
                        "case_id": f"{task['id']}.{edit_number}.{input_number}",
                        "task_id": task["task_id"], "edit_type": edit["type"],
                        "function": entry_point, "args": args, "affected": affected,
                        "original": original_for_model, "modified": modified,
                        "original_outcome": before, "modified_outcome": after,
                    })
                if counts != {True: 2, False: 2}:
                    raise ValueError(f"Edit {edit_number} needs two affected and two unaffected inputs, got {dict(counts)}")
        except (RuntimeError, ValueError, SyntaxError, KeyError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Task {task['task_id']} ({entry_point}): {exc}") from exc
        validated.append(task["task_id"])
        print(f"{task['task_id']} {entry_point}: canonical tests passed and edits verified", flush=True)

    return {
        "benchmark_sha256": sha256(benchmark_path.read_bytes()).hexdigest(),
        "python_image": image,
        "validated_tasks": validated,
        "examples": examples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DATA / "mceval_hard.jsonl")
    parser.add_argument("--plan", type=Path, default=DATA / "pilot" / "cases.json")
    parser.add_argument("--output", type=Path, default=DATA / "pilot" / "ground_truth.json")
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--print-image", action="version", version=IMAGE,
                        help="print the pinned Docker image and exit")
    args = parser.parse_args()
    try:
        dataset = prepare(args.benchmark, args.plan, image_digest(args.image))
        write_json(args.output, dataset)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    affected = sum(case["affected"] for case in dataset["examples"])
    print(f"Saved {len(dataset['examples'])} cases ({affected} affected) to {args.output}")


if __name__ == "__main__":
    main()
