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


TEST_HEADING = "## 6. TEST SPLIT"


def _cells_before_test_section(nb):
    cells = nb["cells"]
    start = next(
        i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith(TEST_HEADING)
    )
    return cells[:start]


def _test_section_code(nb):
    cells = nb["cells"]
    start = len(_cells_before_test_section(nb))
    return [
        "".join(c["source"]) for c in cells[start:] if c["cell_type"] == "code"
    ]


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
    needed = {"index-labels", "split", "fetch-regions", "baselines", "tune", "compare", "error-gallery", "evaluate"}
    assert needed <= commands
    subcommands = _subcommands()
    for command, options in calls:
        assert command in subcommands, command
        known = set(subcommands[command]._option_string_actions)
        assert set(options) <= known, (command, set(options) - known)


def test_notebook_follows_the_project_rules(notebook):
    code = "\n".join(_code_cells(notebook))
    assert '"ddfcbce03785a3af"' in code and "raise RuntimeError" in code  # stops on a wrong split
    assert '"--seed", "42", "--block-size", "20"' in code
    # the test split is named only in the marked test section (see test_test_section_*), never earlier
    before_test_section = "\n".join(_code_cells({"cells": _cells_before_test_section(notebook)}))
    assert '"--split", "test"' not in before_test_section and "split test" not in before_test_section
    assert "!python" not in code  # failures must stop the notebook, so commands go through cli()


def test_tune_sets_named_in_notebook_exist(notebook):
    from drone_rf.tuning import load_sets

    sets = load_sets(NOTEBOOK.parents[1] / "configs" / "tuning" / "sets.yaml")
    code = "\n".join(_code_cells(notebook))
    for name in ("models", "augment", "hparams"):
        assert f'"--set", "{name}"' in code and name in sets


def test_test_section_is_marked_guarded_and_evaluates_once(notebook):
    """The test-set section must warn, stop unless the choice is recorded, and use only the existing path."""
    section_md = next(
        "".join(c["source"]) for c in notebook["cells"]
        if c["cell_type"] == "markdown" and "".join(c["source"]).startswith(TEST_HEADING)
    )
    assert "ONCE" in section_md.upper() and "re-tuned" in section_md and "EXPERIMENTS.md" in section_md
    cells = _test_section_code(notebook)
    assert len(cells) == 3
    settings, evaluation, tables = cells
    # one explicit list of chosen runs, defaulting to both required models, and a manual safety switch
    assert 'CHOSEN_RUNS = ["c1_scratch_cnn_all_snr", "c1b_resnet18_all_snr"]' in settings
    assert "CONFIRM_TEST_SPLIT_IS_USED_ONCE = False" in settings
    # guards come before anything touches the test split, and the settings cell raises if the switch is off
    assert settings.index("if not CONFIRM_TEST_SPLIT_IS_USED_ONCE") < settings.index("require_final_choice(")
    assert "FROZEN_SPLIT_HASH" in settings and "best.pt" in settings
    # the evaluation cell uses the existing evaluate command with --split test, once per run, skipping finished runs
    assert evaluation.count('"--split", "test"') == 1 and "already_evaluated" in evaluation
    assert evaluation.index("require_not_yet_evaluated") < evaluation.index('cli("evaluate"')
    assert "summarize_test" in tables
    # nothing in the test section trains, tunes or builds galleries
    joined = "\n".join(cells)
    for forbidden in ('cli("tune"', 'cli("error-gallery"', 'cli("baselines"', 'cli("split"'):
        assert forbidden not in joined
    # the test cell must be the last section's code: no later cell may use the test split
    after = notebook["cells"][len(_cells_before_test_section(notebook)) + 1 :]
    assert all(c["cell_type"] == "markdown" or "".join(c["source"]) in cells for c in after)
