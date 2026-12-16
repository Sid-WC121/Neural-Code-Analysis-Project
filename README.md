# Neural Code Analysis

Can Qwen3.5 9B tell if a Python edit changes the return value for a specific input? The study compares three prompts on 240 single-edit cases and 52 two-edit cases. [Read the final report (PDF)](report/Neural Code Analysis - Final Project Report_SidharthPadmanabhan.docx)

## Repository layout

| Location | Contents |
| --- | --- |
| `data/` | McEval-Hard Python tasks, case plans, and return values verified in Docker |
| `results/single_edit/` and `results/two_edits/` | Raw predictions and scores used in the report |
| `results/pilot/` and `results/archive/` | Pilot and earlier exploratory runs |
| `scripts/` | Case selection, Docker execution, Ollama inference, and analysis |
| `report/` | Final report and course materials, including the [revised midway report](report/archive/Neural Code Analysis - Midway Reporting - Sidharth_Padmanabhan.pdf) |

## Recompute the reported scores

Use Bash in the repository root with Python 3.9 or newer. These commands use the saved responses and make no model calls.

~~~bash
NEURAL_OUTPUT=$(mktemp -d)
for experiment in single_edit two_edits; do
  python3 -B scripts/analyze_study.py \
    --dataset "data/$experiment/ground_truth.json" \
    --predictions "results/$experiment/predictions.json" \
    --output "$NEURAL_OUTPUT/$experiment/analysis.json"
  cmp "results/$experiment/analysis.json" "$NEURAL_OUTPUT/$experiment/analysis.json"
done
~~~

Each `cmp` command exits silently when the recomputed scores match the saved analysis.

## Rerun the experiments

The reference setup used Qwen3.5 9B on Apple silicon with thinking disabled and [Ollama 0.40.16](https://github.com/ollama/ollama/releases/tag/v0.40.16). Start the Ollama app or run `ollama serve` in a separate terminal. The prediction files record the exact model digest and generation settings. The commands below make 1,168 model calls across both case sets.

~~~bash
ollama show qwen3.5:9b >/dev/null || ollama pull qwen3.5:9b
NEURAL_OUTPUT=$(mktemp -d)
for experiment in single_edit two_edits; do
  python3 -B scripts/run_model.py \
    --dataset "data/$experiment/ground_truth.json" --num-predict 128 \
    --output "$NEURAL_OUTPUT/$experiment/predictions.json"
  python3 -B scripts/analyze_study.py \
    --dataset "data/$experiment/ground_truth.json" \
    --predictions "$NEURAL_OUTPUT/$experiment/predictions.json" \
    --output "$NEURAL_OUTPUT/$experiment/analysis.json"
done
printf 'Rerun files are in %s\n' "$NEURAL_OUTPUT"
~~~

The runner saves each finished case. To resume, use the same dataset, model, settings, and output path.

## Rebuild plans and verify the return values in Docker

The Docker runner uses the official Python `3.11.18-slim-trixie` image pinned by digest. Ollama runs separately. [Docker Official Image for Python](https://hub.docker.com/_/python)

~~~bash
docker pull "$(python3 -B scripts/prepare_ground_truth.py --print-image)"
NEURAL_OUTPUT=$(mktemp -d)
python3 -B scripts/build_single_edit_plan.py \
  --output "$NEURAL_OUTPUT/single_edit/cases.json" \
  --selection "$NEURAL_OUTPUT/single_edit/selection.json"
python3 -B scripts/build_two_edit_plan.py \
  --plan "$NEURAL_OUTPUT/single_edit/cases.json" \
  --output "$NEURAL_OUTPUT/two_edits/cases.json" \
  --selection "$NEURAL_OUTPUT/two_edits/selection.json"
for experiment in single_edit two_edits; do
  cmp "data/$experiment/cases.json" "$NEURAL_OUTPUT/$experiment/cases.json"
  cmp "data/$experiment/selection.json" "$NEURAL_OUTPUT/$experiment/selection.json"
  python3 -B scripts/prepare_ground_truth.py \
    --plan "$NEURAL_OUTPUT/$experiment/cases.json" \
    --output "$NEURAL_OUTPUT/$experiment/ground_truth.json"
  cmp "data/$experiment/ground_truth.json" "$NEURAL_OUTPUT/$experiment/ground_truth.json"
done
~~~

## Data and attribution

The bundled dataset uses the Python tasks and translated prompts from McEval-Hard. One test line differs for `PHP/39`, which is outside the pilot and both evaluation sets. The upstream data are listed under CC BY 4.0. [Upstream Python tasks](https://github.com/Devy99/no-resource-pl-study/blob/main/evaluation/mceval_hard/benchmarks/mceval_hard_python.jsonl) · [Dataset](https://zenodo.org/records/19366888)

