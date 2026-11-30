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


class TestCachedNotebooks(BLonDTestCase):
    def test_every_cell_has_a_unique_id(self):
        """The committed caches validate without MissingIDFieldWarning."""
        for name in update_notebook_outputs.NOTEBOOKS:
            cached = update_notebook_outputs.cache_path(_REPO_ROOT / name)
            notebook = json.loads(cached.read_text(encoding="utf-8"))
            with self.subTest(notebook=name):
                ids = [cell.get("id") for cell in notebook["cells"]]
                self.assertNotIn(None, ids)
                self.assertEqual(len(ids), len(set(ids)))


if __name__ == "__main__":
    unittest.main()
