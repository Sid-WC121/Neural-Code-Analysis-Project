"""Select 30 McEval-Hard functions and balanced code-edit cases without model input."""

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess

from behavior import DATA, read_jsonl, write_json
from prepare_ground_truth import IMAGE, image_digest, run_python

# Tasks with self-contained, deterministic Python functions and short reference
# solutions. The list spans numeric, string, sequence, and matrix problems.
SHORTLIST = (
    2, 4, 6, 8, 9, 11, 12, 13, 14, 17, 19, 20, 21, 22, 24, 25, 26, 27, 28,
    29, 31, 32, 33, 34, 35, 36, 40, 41, 42, 43, 45, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 60, 61, 62, 63, 64, 65, 66, 69, 70, 71, 72, 73, 74, 76, 78,
    81, 83, 85, 87, 88, 92, 93, 97, 99, 103, 104, 105, 106, 108, 109, 110,
    111, 114, 115, 116, 119, 120, 121, 122, 123, 124, 126, 130, 131, 135, 136,
    137, 138, 139, 141, 142, 143, 146, 147, 148, 151, 157, 165, 166, 168, 172,
    174, 178, 183, 184, 185, 186, 193, 194, 198, 200, 202, 203, 204, 205, 208,
    209, 211, 213, 214, 215, 216, 217, 221, 223, 224, 225, 226,
    0, 15, 30, 37, 38, 39, 44, 46, 47, 48, 59, 68, 75, 77, 79, 80, 82,
    86, 89, 90, 91, 94, 95, 96, 98, 100, 101, 102, 107, 112, 113, 117,
    118, 125, 127, 128, 129, 132, 134, 140, 145, 149, 152, 153, 154, 155,
    159, 160, 161, 163, 164, 167, 170, 171, 179, 180, 181, 182, 188, 189,
    190, 191, 196, 197, 199, 201, 206, 207, 210, 218, 219, 220, 222,
)
COMPARISONS = {"<": "<=", "<=": "<", ">": ">=", ">=": ">", "==": "!=", "!=": "=="}
ARITHMETIC = {"+": "-", "-": "+", "*": "+", "//": "*", "/": "//", "%": "//", "**": "*"}
EDIT_TYPES = ("comparison", "arithmetic", "sequence handling")

# This program runs inside the same Docker image as the independent verifier.
SCREEN = """
import ast
from contextlib import redirect_stdout
from io import StringIO
import json
import signal

class SlowInput(BaseException):
    pass

def alarm(signum, frame):
    raise SlowInput

signal.signal(signal.SIGALRM, alarm)
arguments = {}

def record(function):
    depth = 0

    def logged(*args, **kwargs):
        nonlocal depth
        if depth == 0 and not kwargs:
            text = repr(args)
            try:
                if len(text) <= 500 and isinstance(ast.literal_eval(text), tuple):
                    arguments[text] = None
            except (SyntaxError, ValueError):
                pass
        depth += 1
        try:
            return function(*args, **kwargs)
        finally:
            depth -= 1
    return logged

def observe(code, args):
    scope = {"__name__": "__main__"}
    signal.setitimer(signal.ITIMER_REAL, 0.15)
    try:
        exec(code, scope)
        try:
            text = repr(scope[entry_point](*ast.literal_eval(args)))
            if len(text) <= 4000:
                return ("return", ast.literal_eval(text))
        except Exception:
            return None
    except (SlowInput, Exception):
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

original = compile(source, "<original>", "exec")
with redirect_stdout(StringIO()):
    namespace = {"__name__": "__main__"}
    exec(original, namespace)
    namespace[entry_point] = record(namespace[entry_point])
    exec(compile(tests, "<benchmark tests>", "exec"), namespace)
    inputs = list(arguments)
    originals = {args: observe(original, args) for args in inputs}
    viable = []
    for i, mutant in enumerate(mutants):
        try:
            program = compile(mutant, "<edited>", "exec")
        except SyntaxError:
            continue
        changed, unchanged = [], []
        for args in inputs:
            before, after = originals[args], observe(program, args)
            if before is None or after is None:
                continue
            if before == after:
                unchanged.append(args)
            else:
                changed.append(args)
        if len(changed) >= 2 and len(unchanged) >= 2:
            viable.append((i, changed, unchanged))
print(json.dumps({"input_count": len(inputs), "viable": viable}))
"""


def mutations(source, function):
    lines = source.splitlines()
    candidates = {}

    def add(edit_type, line_number, start, end, replacement):
        # Python's AST uses byte offsets. Skip non-ASCII source lines.
        before = lines[line_number - 1]
        if not before.isascii() or source.count(before) != 1:
            return
        after = before[:start] + replacement + before[end:]
        if before != after:
            candidates[after] = {"type": edit_type, "before": before, "after": after}

    def replace_operator(edit_type, left, right, replacements):
        if left.end_lineno != right.lineno:
            return
        line = lines[right.lineno - 1]
        section = line[left.end_col_offset:right.col_offset]
        operator = section.strip()
        if operator in replacements:
            start = left.end_col_offset + len(section) - len(section.lstrip())
            add(edit_type, right.lineno, start, start + len(operator), replacements[operator])

    def shift_index(index):
        if index.lineno == index.end_lineno:
            fragment = ast.get_source_segment(source, index)
            add("sequence handling", index.lineno, index.col_offset, index.end_col_offset,
                f"({fragment}) - 1")

    for node in ast.walk(function):
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            for left, right in zip(operands, operands[1:]):
                replace_operator("comparison", left, right, COMPARISONS)
        elif isinstance(node, ast.BinOp):
            replace_operator("arithmetic", node.left, node.right, ARITHMETIC)
        elif isinstance(node, ast.Subscript):
            index = node.slice
            if isinstance(index, (ast.Name, ast.BinOp)):
                shift_index(index)
            elif isinstance(index, ast.Constant) and type(index.value) is int:
                shift_index(index)
            elif isinstance(index, ast.Slice):
                bound = index.upper or index.lower
                if bound is not None:
                    shift_index(bound)
                elif index.step is None and index.lineno == index.end_lineno:
                    add("sequence handling", index.lineno, index.col_offset, index.col_offset, "1")
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id == "range" and len(node.args) in (1, 2)):
            shift_index(node.args[-1])
    return list(candidates.values())


def screen_variants(source, tests, entry_point, mutants, image):
    script = (f"source = {source!r}\ntests = {tests!r}\n"
              f"entry_point = {entry_point!r}\nmutants = {mutants!r}\n" + SCREEN)
    return json.loads(run_python(script, image))


def screen(task, image, seed):
    source = task["prompt"].rstrip("\n") + "\n" + task["canonical_solution"]
    tree = ast.parse(source)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
    candidates = mutations(source, function)
    rng = random.Random(f"{seed}:{task['id']}")
    rng.shuffle(candidates)
    # Cap each category so disproportionately large functions stay cheap to screen.
    candidates = [
        candidate
        for edit_type in EDIT_TYPES
        for candidate in [item for item in candidates if item["type"] == edit_type][:10]
    ]
    mutants = [source.replace(item["before"], item["after"], 1) for item in candidates]
    try:
        result = screen_variants(source, task["tests"], function.name, mutants, image)
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        reason = str(exc).splitlines()[-1] if isinstance(exc, RuntimeError) else "Docker timeout"
        return {"id": task["id"], "function": function.name, "excluded": reason}
    options = []
    for index, changed, unchanged in result["viable"]:
        inputs = rng.sample(changed, 2) + rng.sample(unchanged, 2)
        rng.shuffle(inputs)
        options.append({**candidates[index], "inputs": inputs})
    return {
        "id": task["id"], "function": function.name,
        "test_inputs": result["input_count"], "options": options,
    }


def select_plan(rows, count):
    # Use two distinct categories per function, then balance category counts
    # across the selected functions. The seeded screening order breaks ties.
    plan = []
    totals = Counter()
    for row in rows:
        options = row.get("options", [])
        types = sorted({edit["type"] for edit in options}, key=lambda kind: (totals[kind], kind))
        if len(types) < 2:
            continue
        chosen = [next(edit for edit in options if edit["type"] == kind) for kind in types[:2]]
        plan.append({"id": row["id"], "function": row["function"], "edits": chosen})
        totals.update(edit["type"] for edit in chosen)
        if len(plan) == count:
            break
    return plan, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--output", type=Path, default=DATA / "single_edit" / "cases.json")
    parser.add_argument("--selection", type=Path, default=DATA / "single_edit" / "selection.json")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    image = image_digest(args.image)
    benchmark = DATA / "mceval_hard.jsonl"
    pilot = {row["id"] for row in json.loads((DATA / "pilot" / "cases.json").read_text())}
    pool = sorted(set(SHORTLIST) - pilot)
    random.Random(args.seed).shuffle(pool)
    rows = {row["id"]: row for row in read_jsonl(benchmark)}
    screened = []
    with ThreadPoolExecutor(max_workers=4) as workers:
        # Screen in small batches and stop as soon as the plan has enough tasks.
        for start in range(0, len(pool), 12):
            batch = pool[start:start + 12]
            screened.extend(workers.map(lambda task_id: screen(rows[task_id], image, args.seed), batch))
            plan, totals = select_plan(screened, args.count)
            print(f"{len(screened)} screened, {len(plan)}/{args.count} selected", flush=True)
            if len(plan) == args.count:
                break

    selected = {row["id"] for row in plan}
    write_json(args.selection, {
        "seed": args.seed,
        "benchmark_sha256": sha256(benchmark.read_bytes()).hexdigest(),
        "python_image": image,
        "pilot_ids_excluded": sorted(pilot),
        "edit_counts": dict(totals),
        "tasks": [
            {**{key: value for key, value in row.items() if key != "options"},
             "viable_edits": dict(Counter(edit["type"] for edit in row.get("options", []))),
             "selected": row["id"] in selected}
            for row in screened
        ],
    })
    if len(plan) != args.count:
        parser.exit(1, f"Only {len(plan)} functions had balanced cases in two edit categories\n")
    write_json(args.output, plan)
    print(f"Saved {len(plan)} functions with edits {dict(totals)} to {args.output}")


if __name__ == "__main__":
    main()
