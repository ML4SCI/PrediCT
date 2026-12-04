"""Validation Dice must threshold probabilities, not logits."""
import ast
import sys
import types
from pathlib import Path

import pytest
import torch

from conftest import SRC


class _ConstModel(torch.nn.Module):
    """Outputs a fixed logit everywhere."""
    def __init__(self, logit):
        super().__init__()
        self.logit = logit

    def forward(self, x):
        return torch.full_like(x, self.logit)


def _load_run_validation(filename):
    """Pull run_validation out of a training script without running the script
    (its module body loads parquet files / starts training)."""
    tree = ast.parse((SRC / filename).read_text())
    keep = [n for n in tree.body
            if isinstance(n, (ast.Import, ast.ImportFrom))
            and not (isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("data"))]
    keep += [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_validation"]
    mod = types.ModuleType(filename)
    exec(compile(ast.Module(body=keep, type_ignores=[]), filename, "exec"), mod.__dict__)
    mod.tqdm = lambda it, **k: it
    return mod.run_validation


@pytest.mark.parametrize("filename", ["train.py", "training_lite.py"])
@pytest.mark.parametrize("logit,expected", [(0.3, 1.0), (-0.3, 0.0), (2.0, 1.0)])
def test_dice_uses_probability_cutoff(filename, logit, expected):
    # sigmoid(0.3) = 0.57 -> calcium; sigmoid(-0.3) = 0.43 -> background.
    run_validation = _load_run_validation(filename)
    img = torch.zeros(1, 1, 16, 16, 8)
    lbl = torch.ones(1, 1, 16, 16, 8)
    loader = [{"image": img, "label": lbl}]
    dice = run_validation(_ConstModel(logit), loader, "cpu", (16, 16, 8))
    assert dice == pytest.approx(expected)


def test_training_lite_best_metric_not_reset_each_epoch():
    tree = ast.parse((SRC / "training_lite.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            for inner in ast.walk(node):
                if isinstance(inner, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == "best_metric" for t in inner.targets):
                    if isinstance(inner.value, ast.Constant):
                        pytest.fail("best_metric is reset to a constant inside a loop")
