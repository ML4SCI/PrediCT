# Exploration Notebooks

This directory is for **scrappy exploration before you've defined a clear experimental question**.

It is NOT for experiments. Experiments live in `experiments/exp-NNN-name/` and have different standards (one notebook per experiment, must run end-to-end, mentor-facing).

## When to use `notebooks/` vs `experiments/`

| | `notebooks/` (exploration) | `experiments/` (experiments) |
|---|---|---|
| Purpose | Before the question is defined | Answering a defined question |
| Standard | Scrappy, ad-hoc | Reproducible, must run end-to-end |
| Naming | `YYYY-MM-DD-topic.ipynb` | `exp-NNN-name/experiment.ipynb` |
| Reviewed by mentor? | No | Yes |
| Jupytext paired? | Optional | Always |
| Outputs preserved? | Don't care | Yes |

## Promotion path

When exploration crystallizes into a real experiment:

1. Create `experiments/exp-NNN-name/` from the template
2. Copy the relevant cleaned-up code into `experiment.py`
3. Move any reusable functions into `src/`
4. Write the README
5. Leave the exploration notebook in `notebooks/` for history

## Naming

`YYYY-MM-DD-short-topic.ipynb`

Examples:
- `2026-05-15-visual-lab-annotation-explore.ipynb`
- `2026-05-22-sam2-pericardium-prompting.ipynb`
- `2026-06-10-failure-analysis-week6.ipynb`

## Rules (light)

- Don't commit large outputs unnecessarily (clear before commit if huge)
- Don't reference notebooks here from production code — they're meant to be transient
- If a function in here is useful, move it to `src/` immediately rather than leaving it in the notebook

## What about jupytext pairing here?

Optional. If you want clean diffs on exploration notebooks, you can pair them too. But it's not required because exploration notebooks are expected to evolve quickly and may not survive long.
