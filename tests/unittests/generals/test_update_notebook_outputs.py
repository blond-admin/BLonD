# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""Tests for ``dev_tools/update_notebook_outputs.py``."""

import hashlib
import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path

from blond.testing.backend_testing import BLonDTestCase

# Load the standalone dev_tools script by path (it is intentionally not part
# of the importable package).
_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = _REPO_ROOT / "dev_tools" / "update_notebook_outputs.py"
_spec = importlib.util.spec_from_file_location(
    "update_notebook_outputs", _SCRIPT
)
update_notebook_outputs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(update_notebook_outputs)

# nbformat >= 4.5 requires every cell to carry an id of this form
_CELL_ID_PATTERN = re.compile(r"^[a-zA-Z0-9-_]{1,64}$")
_NOTEBOOK = (
    _REPO_ROOT / "blond" / "examples" / "notebooks" / "getting_started.py"
)


def _exported_notebook() -> dict:
    return {
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": [
            {
                "cell_type": "code",
                "id": "marimo-cell",
                "metadata": {},
                "source": "",
            }
        ],
    }


class TestAddedCellsHaveIds(BLonDTestCase):
    def assert_valid_cell_ids(self, notebook: dict) -> None:
        ids = [cell.get("id") for cell in notebook["cells"]]
        for cell_id in ids:
            self.assertIsNotNone(cell_id)
            self.assertRegex(cell_id, _CELL_ID_PATTERN)
        self.assertEqual(len(ids), len(set(ids)))

    def test_rerun_hint_has_id(self):
        exported = _exported_notebook()
        update_notebook_outputs.add_rerun_hint(exported, _NOTEBOOK)
        self.assert_valid_cell_ids(exported)

    def test_rerun_hint_twice_keeps_ids_unique(self):
        exported = _exported_notebook()
        update_notebook_outputs.add_rerun_hint(exported, _NOTEBOOK)
        update_notebook_outputs.add_rerun_hint(exported, _NOTEBOOK)
        self.assertEqual(len(exported["cells"]), 2)
        self.assert_valid_cell_ids(exported)

    def test_hide_code_style_has_id(self):
        exported = _exported_notebook()
        update_notebook_outputs.add_hide_code_style(exported)
        self.assert_valid_cell_ids(exported)


def _code_cell(hide_code: bool, outputs: list) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": "Abcd",
        "metadata": {"marimo": {"config": {"hide_code": hide_code}}},
        "outputs": outputs,
        "source": 'mo.md(f"""| a | {b} |""")',
    }


def _display(data: dict) -> dict:
    return {"data": data, "metadata": {}, "output_type": "display_data"}


class TestInlineHiddenMarkdownCells(BLonDTestCase):
    """nbsphinx ignores hide_code, so hidden mo.md cells must lose code."""

    def inline(self, cell: dict) -> dict:
        exported = {"cells": [cell]}
        update_notebook_outputs.inline_hidden_markdown_cells(exported)
        return exported["cells"][0]

    def test_hidden_markdown_cell_becomes_markdown(self):
        markdown = ["| a | 1 |\n", "With $x = 1$."]
        cell = self.inline(
            _code_cell(True, [_display({"text/markdown": markdown})])
        )
        self.assertEqual(cell["cell_type"], "markdown")
        self.assertEqual(cell["source"], markdown)
        self.assertEqual(cell["id"], "Abcd")
        self.assertNotIn("outputs", cell)
        self.assertNotIn("execution_count", cell)

    def test_visible_markdown_cell_is_kept(self):
        original = _code_cell(False, [_display({"text/markdown": "x"})])
        self.assertEqual(self.inline(json.loads(json.dumps(original))),
                         original)  # fmt: skip

    def test_hidden_cell_with_other_output_is_kept(self):
        original = _code_cell(True, [_display({"image/png": "abc"})])
        self.assertEqual(self.inline(json.loads(json.dumps(original))),
                         original)  # fmt: skip

    def test_hidden_cell_without_output_is_kept(self):
        original = _code_cell(True, [])
        self.assertEqual(self.inline(json.loads(json.dumps(original))),
                         original)  # fmt: skip


class TestSourceHash(BLonDTestCase):
    def test_ignores_line_endings(self):
        """A CRLF checkout (git autocrlf) must not look like a new source."""
        with tempfile.TemporaryDirectory() as directory:
            lf_file = Path(directory) / "lf.py"
            crlf_file = Path(directory) / "crlf.py"
            lf_file.write_bytes(b"import marimo\n\nx = 1\n")
            crlf_file.write_bytes(b"import marimo\r\n\r\nx = 1\r\n")
            self.assertEqual(
                update_notebook_outputs.source_hash(lf_file),
                update_notebook_outputs.source_hash(crlf_file),
            )

    def test_lf_hash_is_plain_sha256(self):
        """Hashes of LF sources stay as before, so caches remain valid."""
        content = b"import marimo\n\nx = 1\n"
        with tempfile.TemporaryDirectory() as directory:
            lf_file = Path(directory) / "lf.py"
            lf_file.write_bytes(content)
            self.assertEqual(
                update_notebook_outputs.source_hash(lf_file),
                hashlib.sha256(content).hexdigest(),
            )


_MARK = "​﻿"


class TestGitlabSafeInlineMath(BLonDTestCase):
    """GitLab renders inline $ math only right after a whitespace."""

    def convert(self, markdown: str) -> str:
        return update_notebook_outputs.gitlab_safe_inline_math(markdown)

    def test_math_after_parenthesis_is_marked(self):
        self.assertEqual(
            self.convert(r"above transition ($\eta > 0$) to"),
            rf"above transition ({_MARK}$\eta > 0$) to",
        )

    def test_math_after_hyphen_is_marked(self):
        self.assertEqual(self.convert("low-$Q$ wake"),
                         f"low-{_MARK}$Q$ wake")  # fmt: skip

    def test_math_starting_a_paragraph_is_marked(self):
        self.assertEqual(self.convert("Intro.\n\n$x$ is"),
                         f"Intro.\n\n{_MARK}$x$ is")  # fmt: skip

    def test_math_starting_a_list_item_is_marked(self):
        self.assertEqual(
            self.convert("- $\\phi_s$, the phase\n  1. $y$ too"),
            f"- {_MARK}$\\phi_s$, the phase\n  1. {_MARK}$y$ too",
        )

    def test_math_after_a_space_is_kept(self):
        text = r"the phase $\phi_s$ and $x$, $y$."
        self.assertEqual(self.convert(text), text)

    def test_math_spanning_lines_is_one_formula(self):
        text = "where $a +\nb$ holds"
        self.assertEqual(self.convert(text), text)

    def test_display_math_is_kept(self):
        text = "Text\n\n$$a = b$$\n\nmore"
        self.assertEqual(self.convert(text), text)

    def test_code_is_kept(self):
        text = "Run `a=$x$` or\n\n```\nb=$y$\n```\n"
        self.assertEqual(self.convert(text), text)

    def test_escaped_dollar_is_kept(self):
        text = r"costs \$5 and (\$6)"
        self.assertEqual(self.convert(text), text)

    def test_converting_twice_changes_nothing(self):
        once = self.convert("($x$) and\n- $y$")
        self.assertEqual(self.convert(once), once)

    def test_applied_to_markdown_cells_only(self):
        exported = {
            "cells": [
                {"cell_type": "markdown", "source": ["($x$)\n", "($y$)"]},
                {"cell_type": "code", "source": "z = '($x$)'"},
            ]
        }
        update_notebook_outputs.make_markdown_gitlab_safe(exported)
        # kept as a list of lines, so the cached .ipynb stays diffable
        self.assertEqual(
            exported["cells"][0]["source"],
            [f"({_MARK}$x$)\n", f"({_MARK}$y$)"],
        )
        self.assertEqual(exported["cells"][1]["source"], "z = '($x$)'")


class TestCachedNotebooks(BLonDTestCase):
    def test_inline_math_is_gitlab_safe(self):
        """The committed caches were made with gitlab_safe_inline_math."""
        for name in update_notebook_outputs.NOTEBOOKS:
            cached = update_notebook_outputs.cache_path(_REPO_ROOT / name)
            notebook = json.loads(cached.read_text(encoding="utf-8"))
            for cell in notebook["cells"]:
                if cell["cell_type"] != "markdown":
                    continue
                source = "".join(cell["source"])
                with self.subTest(notebook=name, cell=cell["id"]):
                    self.assertEqual(
                        update_notebook_outputs.gitlab_safe_inline_math(
                            source
                        ),
                        source,
                    )

    def test_every_cell_has_a_unique_id(self):
        """The committed caches validate without MissingIDFieldWarning."""
        for name in update_notebook_outputs.NOTEBOOKS:
            cached = update_notebook_outputs.cache_path(_REPO_ROOT / name)
            notebook = json.loads(cached.read_text(encoding="utf-8"))
            with self.subTest(notebook=name):
                ids = [cell.get("id") for cell in notebook["cells"]]
                self.assertNotIn(None, ids)
                self.assertEqual(len(ids), len(set(ids)))

    def test_no_hidden_markdown_cell_shows_its_code(self):
        for name in update_notebook_outputs.NOTEBOOKS:
            cached = update_notebook_outputs.cache_path(_REPO_ROOT / name)
            notebook = json.loads(cached.read_text(encoding="utf-8"))
            with self.subTest(notebook=name):
                self.assertFalse(
                    any(
                        update_notebook_outputs.is_hidden_markdown_cell(cell)
                        for cell in notebook["cells"]
                    )
                )


if __name__ == "__main__":
    unittest.main()
