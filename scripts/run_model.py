"""Compare three ways of asking Ollama whether a Python edit changes behavior."""

import argparse
from collections import Counter
from difflib import unified_diff
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from behavior import DATA, RESULTS, outcome_value, write_json

STRATEGIES = ("direct", "marked", "predict_outputs")
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 128}
DECISION_SCHEMA = {
    "type": "object",
    "properties": {"affected": {"type": "boolean"}},
    "required": ["affected"],
    "additionalProperties": False,
}
OUTCOME_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["return", "literal", "exception"]},
        "value": {"type": ["string", "number", "boolean", "null"]},
    },
    "required": ["kind", "value"],
    "additionalProperties": False,
}


def request(base_url, path, payload=None):
    message = Request(
        base_url + path,
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(message, timeout=120) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Ollama {path} returned HTTP {exc.code}: {exc.read().decode()}") from exc


def ask(base_url, model, prompt, schema, *, think=False, options=OPTIONS):
    response = request(base_url, "/api/chat", {
        "model": model,
        "messages": [
            {"role": "system", "content": "Reason about Python code by inspection. Answer with the requested JSON object."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "think": think,
        "format": schema,
        "options": options,
    })
    message = response["message"]
    return {
        "response": message["content"],
        "thinking_present": bool(message.get("thinking")),
        "stop_reason": response.get("done_reason"),
        "prompt_tokens": response.get("prompt_eval_count", 0),
        "output_tokens": response.get("eval_count", 0),
        "duration_seconds": response.get("total_duration", 0) / 1e9,
    }


def decision(call):
    parsed = json.loads(call["response"])
    if isinstance(parsed, dict) and set(parsed) == {"affected"} and type(parsed["affected"]) is bool:
        return parsed["affected"]
    raise ValueError("Expected a JSON object with a boolean affected field")


def predicted_outcome(call):
    parsed = json.loads(call["response"])
    if not isinstance(parsed, dict) or set(parsed) != {"kind", "value"}:
        raise ValueError("Expected an object with kind and value")
    kind, value = parsed["kind"], parsed["value"]
    if kind == "return" and type(value) in (str, int, float, bool, type(None)):
        return kind, value
    if kind == "literal":
        return outcome_value({"kind": "return", "value": value})
    if kind == "exception":
        return outcome_value(parsed)
    raise ValueError("Expected a return value, Python literal, or exception class name")


def evaluate_case(case, base_url, model, *, think=False, options=OPTIONS):
    original, modified = case["original"], case["modified"]
    call = f"{case['function']}(*{case['args']})"
    pair_prompt = (
        f"Original code:\n```python\n{original}\n```\n"
        f"Modified code:\n```python\n{modified}\n```\n"
        f"Call: {call}\n"
        "Is the call affected? Affected means the return values differ, one version raises and "
        "the other returns, or both raise different exception types. Ignore exception messages. "
        'Respond with {"affected": true} or {"affected": false}.'
    )
    edits = "\n".join(unified_diff(
        original.splitlines(), modified.splitlines(), fromfile="original", tofile="modified",
        n=0, lineterm="",
    ))
    marked_prompt = f"{pair_prompt}\nChanged lines:\n```diff\n{edits}\n```"
    ask_model = partial(ask, base_url, model, think=think, options=options)
    calls = {
        "direct": [ask_model(pair_prompt, DECISION_SCHEMA)],
        "marked": [ask_model(marked_prompt, DECISION_SCHEMA)],
        "predict_outputs": [],
    }
    for code in (original, modified):
        prompt = (
            f"Code:\n```python\n{code}\n```\nCall: {call}\n"
            'Return a JSON object with kind and value. For a string, number, boolean, or None, '
            'use kind "return" and give the actual JSON value. Examples: '
            '{"kind": "return", "value": "draw"} and {"kind": "return", "value": 42}. '
            'For a tuple, list, or dictionary, use kind "literal" and a string containing a Python '
            'literal, for example {"kind": "literal", "value": "(1, 2)"}. If the call raises, use '
            '{"kind": "exception", "value": "ValueError"} with the actual exception class name. '
            'Give only the JSON object.'
        )
        calls["predict_outputs"].append(ask_model(prompt, OUTCOME_SCHEMA))

    predictions = {}
    for strategy, responses in calls.items():
        try:
            if strategy == "predict_outputs":
                before, after = [predicted_outcome(response) for response in responses]
                predicted = before != after
            else:
                predicted = decision(responses[0])
        except (ValueError, SyntaxError, TypeError, RecursionError):
            predicted = None
        predictions[strategy] = {"affected": predicted, "calls": responses}
    return {
        "case_id": case["case_id"], "task_id": case["task_id"], "edit_type": case["edit_type"],
        "affected": case["affected"], "predictions": predictions,
    }


def score(rows, strategy):
    pairs = Counter((row["affected"], row["predictions"][strategy]["affected"]) for row in rows)
    tp, tn = pairs[True, True], pairs[False, False]
    fp, fn = pairs[False, True], pairs[True, False]
    invalid_positive, invalid_negative = pairs[True, None], pairs[False, None]
    positive, negative = tp + fn + invalid_positive, tn + fp + invalid_negative
    calls = [call for row in rows for call in row["predictions"][strategy]["calls"]]
    return {
        "cases": len(rows), "correct": tp + tn,
        "balanced_accuracy": (tp / positive + tn / negative) / 2,
        "f1": 2 * tp / (2 * tp + fp + fn + invalid_positive),
        "missed_change_rate": fn / positive, "false_alarm_rate": fp / negative,
        "invalid_responses": invalid_positive + invalid_negative,
        "model_calls": len(calls),
        "prompt_tokens": sum(call["prompt_tokens"] for call in calls),
        "output_tokens": sum(call["output_tokens"] for call in calls),
    }


def select_examples(dataset_bytes, variant=None):
    examples = json.loads(dataset_bytes)["examples"]
    if variant is None:
        return examples
    selected = [case for case in examples if case["case_id"].rsplit(".", 1)[0] == variant]
    if not selected:
        raise ValueError(f"No saved cases for variant {variant}")
    return selected


def evaluate(dataset_path, output, base_url, model, *, think=False,
             num_predict=OPTIONS["num_predict"], variant=None):
    dataset_bytes = dataset_path.read_bytes()
    examples = select_examples(dataset_bytes, variant)
    options = {**OPTIONS, "num_predict": num_predict}
    models = request(base_url, "/api/tags")["models"]
    installed = next((item for item in models if item["name"] == model), None)
    if installed is None:
        raise ValueError(f"Model {model} is unavailable. Run: ollama pull {model}")
    config = {
        "dataset_sha256": sha256(dataset_bytes).hexdigest(),
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "model": model, "model_digest": installed["digest"],
        "ollama_version": request(base_url, "/api/version")["version"],
        "options": options, "think": think,
    }
    if variant is not None:
        config["variant"] = variant
    report = {"config": config, "cases": []}
    if output.exists():
        report = json.loads(output.read_text(encoding="utf-8"))
        if report["config"] != config:
            raise ValueError("Existing run uses another configuration. Choose a new --output path.")
    rows = report["cases"]
    if [row["case_id"] for row in rows] != [case["case_id"] for case in examples[:len(rows)]]:
        raise ValueError("Existing run case IDs do not match the dataset")
    for case in examples[len(rows):]:
        rows.append(evaluate_case(case, base_url, model, think=think, options=options))
        write_json(output, report)
        print(f"{len(rows)}/{len(examples)} cases completed", flush=True)

    report["overall"] = {strategy: score(rows, strategy) for strategy in STRATEGIES}
    report["by_edit_type"] = {}
    for edit_type in sorted({row["edit_type"] for row in rows}):
        group = [row for row in rows if row["edit_type"] == edit_type]
        report["by_edit_type"][edit_type] = {strategy: score(group, strategy) for strategy in STRATEGIES}
    write_json(output, report)
    for strategy, metrics in report["overall"].items():
        print(f"{strategy}: balanced accuracy {metrics['balanced_accuracy']:.1%}, F1 {metrics['f1']:.3f}, "
              f"{metrics['invalid_responses']} invalid, {metrics['model_calls']} calls")
    print(f"Saved results to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA / "pilot" / "ground_truth.json")
    parser.add_argument("--output", type=Path, default=RESULTS / "pilot" / "predictions.json")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--think", action="store_true", help="enable Ollama thinking mode")
    parser.add_argument("--num-predict", type=int, default=OPTIONS["num_predict"],
                        help="maximum generated tokens per call")
    parser.add_argument("--variant", help="run one saved variant, such as 92.1")
    args = parser.parse_args()
    if args.num_predict < 1:
        parser.error("--num-predict must be at least 1")
    try:
        evaluate(args.dataset, args.output, args.ollama_url.rstrip("/"), args.model,
                 think=args.think, num_predict=args.num_predict, variant=args.variant)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
