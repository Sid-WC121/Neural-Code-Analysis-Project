import ast
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def outcome_value(outcome):
    """Read a return value as a Python literal, or an exception as a class name."""
    if not isinstance(outcome, dict) or set(outcome) != {"kind", "value"}:
        raise ValueError("Expected an object with kind and value")
    kind, value = outcome["kind"], outcome["value"]
    if not isinstance(value, str) or len(value) > 4000:
        raise ValueError("Outcome value must be a short string")
    if kind == "return":
        return kind, ast.literal_eval(value)
    if kind == "exception" and value.isidentifier():
        return kind, value
    raise ValueError("Expected a Python literal or an exception class name")


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(data, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
