"""The results walkthrough notebook must run end-to-end from the committed result files alone.

Unlike the Colab notebook, it needs no GPU, no dataset and no network, so the test really executes it
(in a temporary copy, so the committed outputs are not overwritten).
"""

import json
import shutil
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "results_walkthrough.ipynb"


def test_committed_notebook_has_outputs_and_no_errors():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code_cells and all(cell["outputs"] for cell in code_cells), "commit the notebook after Run All"
    assert not any(out["output_type"] == "error" for cell in code_cells for out in cell["outputs"])


def test_notebook_runs_end_to_end(tmp_path):
    copy = tmp_path / NOTEBOOK.name
    shutil.copy(NOTEBOOK, copy)
    notebook = nbformat.read(copy, as_version=4)
    # run with the notebooks/ folder as working directory, as Jupyter would
    client = nbclient.NotebookClient(notebook, timeout=300, kernel_name="python3",
                                     resources={"metadata": {"path": str(NOTEBOOK.parent)}})
    client.execute()  # raises CellExecutionError if any cell fails
