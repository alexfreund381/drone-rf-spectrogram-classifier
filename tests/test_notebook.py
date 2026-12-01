"""Static checks of the Colab notebook. It cannot run here (no Colab, no GPU, no dataset), so we check
that it is valid, that its outputs are cleared, and that every CLI command and option it calls exists."""

import ast
import json
from pathlib import Path

import pytest

from drone_rf.cli import build_parser

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "train_on_colab.ipynb"


@pytest.fixture(scope="module")
def notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))  # fails here if the JSON is invalid


def _code_cells(nb):
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _cli_calls(nb):
    """Every ``cli("<command>", "--option", ...)`` call in the code cells: (command, [options])."""
    calls = []
    for src in _code_cells(nb):
        for node in ast.walk(ast.parse(src)):  # also proves each cell is valid Python
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "cli":
                args = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                calls.append((args[0], [a for a in args[1:] if a.startswith("--")]))
    return calls


def _subcommands():
    parser = build_parser()
    action = next(a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction")
    return action.choices


def test_notebook_is_valid_and_outputs_are_cleared(notebook):
    assert notebook["nbformat"] == 4
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None


def test_every_cli_command_and_option_exists(notebook):
    calls = _cli_calls(notebook)
    commands = {c for c, _ in calls}
    assert {"index-labels", "split", "fetch-regions", "baselines", "tune", "compare", "error-gallery"} <= commands
    subcommands = _subcommands()
    for command, options in calls:
        assert command in subcommands, command
        known = set(subcommands[command]._option_string_actions)
        assert set(options) <= known, (command, set(options) - known)


def test_notebook_follows_the_project_rules(notebook):
    code = "\n".join(_code_cells(notebook))
    assert '"ddfcbce03785a3af"' in code and "raise RuntimeError" in code  # stops on a wrong split
    assert '"--seed", "42", "--block-size", "20"' in code
    # no command in the notebook names the test split
    assert '"--split", "test"' not in code and "split test" not in code
    assert "!python" not in code  # failures must stop the notebook, so commands go through cli()


def test_tune_sets_named_in_notebook_exist(notebook):
    from drone_rf.tuning import load_sets

    sets = load_sets(NOTEBOOK.parents[1] / "configs" / "tuning" / "sets.yaml")
    code = "\n".join(_code_cells(notebook))
    for name in ("models", "augment", "hparams"):
        assert f'"--set", "{name}"' in code and name in sets
