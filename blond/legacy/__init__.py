# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""Access point for the legacy blond version, use ``from blond.legacy import blond2``."""

import ast
import functools
import importlib
import importlib.util
import inspect
import pkgutil
import types
from importlib.abc import MetaPathFinder

LEGACY_PACKAGE = "blond.legacy.blond2"

#: Subtrees of ``blond`` that are never redirected to BLonD 2:
#: ``blond.legacy`` *is* the v2 package, and ``blond.interfaces``
#: exists in both versions (too rare to disentangle).
NEVER_REDIRECTED = ("blond.legacy", "blond.interfaces")


def _legacy_module_name(module_name: str) -> str | None:
    """Name of the BLonD 2 twin of `module_name`, or None if it has none."""
    if module_name == "blond":
        return LEGACY_PACKAGE
    if not module_name.startswith("blond."):
        return None
    if module_name.startswith(NEVER_REDIRECTED):
        return None
    return f"{LEGACY_PACKAGE}.{module_name.removeprefix('blond.')}"


def _moved_hint(missing: str, kind: str, corrected_import: str) -> str:
    """Message telling the user that `missing` moved to BLonD 2.

    `missing` names what was looked up, `kind` is "module" or "object",
    and `corrected_import` holds the indented import line(s) that work.
    """
    return (
        f"{missing} does not exist in the current blond (v3) API.\n"
        f"The old blond (v2) package now lives at {LEGACY_PACKAGE}.\n"
        f"To keep using the v2 {kind}, update your import to:\n"
        f"{corrected_import}"
    )


@functools.lru_cache(maxsize=None)
def _names_bound_by_imports(module: types.ModuleType) -> frozenset[str]:
    """Names that module-level import statements bind in `module`.

    Empty if the source of `module` is unavailable or cannot be parsed.
    """
    try:
        tree = ast.parse(inspect.getsource(module))
    except (OSError, TypeError, SyntaxError):
        return frozenset()
    scopes = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    imported_names = set()
    pending = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound_name = alias.asname or alias.name.partition(".")[0]
                imported_names.add(bound_name)
        elif not isinstance(node, scopes):
            pending.extend(ast.iter_child_nodes(node))
    return frozenset(imported_names)


def _is_defined_in(module: types.ModuleType, name: str) -> bool:
    """Whether `module` defines `name` itself, not merely imports it.

    A submodule counts as defined in its parent package. Any other name
    counts unless an import statement of `module` binds it, which
    excludes helper imports such as ``np`` and names re-imported from
    other modules. The source is inspected because ``__module__`` is
    unreliable here: it is absent on constants, names the class for
    instances, and names the decorator for unwrapped decorated functions.
    """
    try:
        found = getattr(module, name)
    except AttributeError:
        return False
    if isinstance(found, types.ModuleType):
        return found.__name__ == f"{module.__name__}.{name}"
    return name not in _names_bound_by_imports(module)


def _defining_legacy_module(legacy_module_name: str, name: str) -> str | None:
    """Name of the module below `legacy_module_name` defining `name`.

    Searches `legacy_module_name` itself and, if it is a package, all of
    its submodules. Returns None if `name` is not found anywhere.
    """
    try:
        module = importlib.import_module(legacy_module_name)
    except ImportError:
        return None
    if _is_defined_in(module, name):
        return legacy_module_name
    if not hasattr(module, "__path__"):
        return None
    submodules = pkgutil.walk_packages(
        module.__path__,
        prefix=f"{legacy_module_name}.",
        onerror=lambda _: None,
    )
    for _, submodule_name, _ in submodules:
        try:
            submodule = importlib.import_module(submodule_name)
        # Importing runs the module body, which may raise anything (e.g.
        # FileNotFoundError in rf_noise_cpp), not only ImportError.
        except Exception:  # noqa: BLE001
            continue
        if _is_defined_in(submodule, name):
            return submodule_name
    return None


class DynamicLegacyFinder(MetaPathFinder):
    """
    Import hook that explains imports of moved BLonD 2 modules.

    Registered on ``sys.meta_path`` after the default finders, so it is
    only consulted for module names that do not exist in BLonD 3. If
    the same relative path exists below ``blond.legacy.blond2``, the
    import fails with a message telling the user where the module went.
    """

    def find_spec(self, fullname: str, path=None, target=None):
        """Never provide a module; raise ImportError if it moved to v2.

        `path` and `target` are part of the ``MetaPathFinder`` protocol
        and unused here.
        """
        legacy_target = _legacy_module_name(fullname)
        if legacy_target is None:
            return None
        try:
            if importlib.util.find_spec(legacy_target) is None:
                return None
        except (ImportError, AttributeError, ValueError):
            return None
        raise ImportError(
            _moved_hint(
                f"Module '{fullname}'",
                "module",
                f"  import {legacy_target}\n"
                f"  # or: from {legacy_target} import ...",
            )
        )


def legacy_getattr(module_name: str, name: str):
    """
    Explain a missing attribute that still exists in BLonD 2.

    Intended to be called from a module-level ``__getattr__`` of a
    BLonD 3 module (PEP 562), so that ``from blond import bigaussian``
    tells the user where the name went instead of failing silently.
    Never returns: raises ImportError naming the corrected import if
    `name` lives in the BLonD 2 twin of `module_name`, and
    AttributeError if `name` is private or gone from v2 as well.
    """
    legacy_module_name = _legacy_module_name(module_name)
    if legacy_module_name is not None and not name.startswith("_"):
        defining_module = _defining_legacy_module(legacy_module_name, name)
        if defining_module is not None:
            raise ImportError(
                _moved_hint(
                    f"'{name}' in module '{module_name}'",
                    "object",
                    f"  from {defining_module} import {name}",
                )
            )
    raise AttributeError(f"module '{module_name}' has no attribute '{name}'")
