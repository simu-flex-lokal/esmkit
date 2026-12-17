"""The dependency rule inside esmkit and the boundaries to foreign code, checked by an AST scan of the package."""

import ast
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).parents[1]

#: Foreign packages and the only modules that may import them.
ONLY_IN = {
    "matplotlib": ("esmkit.plotting",),
    "pyomo.contrib.appsi": ("esmkit.core.solverutils",),
    "pyomo.opt": ("esmkit.core.solverutils",),
    "highspy": (),
    "gurobipy": (),
}


def within(module: str, prefix: str) -> bool:
    """Whether `module` is `prefix` or lies below it, matched on dotted boundaries."""
    return module == prefix or module.startswith(f"{prefix}.")


def within_any(module: str, prefixes: Iterable[str]) -> bool:
    return any(within(module, prefix) for prefix in prefixes)


def module_name(path: Path) -> str:
    parts = path.relative_to(PACKAGE_ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def resolved_base(node: ast.ImportFrom, module: str, *, is_package: bool) -> str:
    """The absolute module of `from … import`, with relative imports resolved through their level."""
    if node.level == 0:
        return node.module or ""
    package = module.split(".") if is_package else module.split(".")[:-1]
    base = package[: len(package) - node.level + 1]
    return ".".join([*base, node.module] if node.module else base)


def imported_modules(source: str, module: str, *, is_package: bool) -> set[str]:
    """Every module `source` imports; `from a import b` yields a and a.b, since b may be a submodule."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolved_base(node, module, is_package=is_package)
            names.add(base)
            names.update(f"{base}.{alias.name}" for alias in node.names)
    return names


def scan() -> dict[str, set[str]]:
    """Module name -> imported modules, for every module of the package."""
    return {
        module_name(path): imported_modules(
            path.read_text(encoding="utf-8"), module_name(path), is_package=path.name == "__init__.py"
        )
        for path in sorted((PACKAGE_ROOT / "esmkit").rglob("*.py"))
    }


IMPORTS = scan()


#: Each layer and the layers of esmkit above it, which it may not import: core knows no component, the components
#: no thermal model, the thermal model no building. The package root imports every layer.
LAYERS = {
    "esmkit.core": ("esmkit.components", "esmkit.thermal", "esmkit.building", "esmkit.technologies"),
    "esmkit.components": ("esmkit.thermal", "esmkit.building", "esmkit.technologies"),
    "esmkit.thermal": ("esmkit.building", "esmkit.technologies"),
    "esmkit.technologies": ("esmkit.building", "esmkit.thermal"),
}


def layer_violations(imports: Mapping[str, set[str]]) -> list[str]:
    """Imports of a layer that reach a layer above it, the plots or the package root."""
    return [
        f"{module} imports {name}"
        for layer, above in LAYERS.items()
        for module, names in sorted(imports.items())
        if within(module, layer)
        for name in sorted(names)
        if within_any(name, (*above, "esmkit.plotting")) or name == "esmkit"
    ]


def misplaced_imports(imports: Mapping[str, set[str]], package: str, only_in: tuple[str, ...]) -> list[str]:
    return [
        f"{module} imports {package}"
        for module, names in sorted(imports.items())
        if module not in only_in and any(within(name, package) for name in names)
    ]


def test_no_layer_imports_a_layer_above_it():
    assert layer_violations(IMPORTS) == []


@pytest.mark.parametrize(("package", "only_in"), sorted(ONLY_IN.items()))
def test_foreign_package_is_imported_only_where_it_belongs(package, only_in):
    assert misplaced_imports(IMPORTS, package, only_in) == []


def test_components_use_no_solver():
    used = {name for module, names in IMPORTS.items() if within(module, "esmkit.components") for name in names}
    assert not any(within_any(name, ("pyomo.opt", "pyomo.contrib")) for name in used)


def test_the_scan_finds_the_package():
    assert {"esmkit", "esmkit.core.system", "esmkit.thermal.block", "esmkit.building"} <= set(IMPORTS)


def test_relative_imports_are_resolved():
    imports = imported_modules(
        "from ..core import series\nfrom .results import X", "esmkit.components.stock", is_package=False
    )
    assert {"esmkit.core.series", "esmkit.components.results"} <= imports
    assert "esmkit.core.system" in imported_modules("from .system import System", "esmkit.core", is_package=True)


def test_the_rules_catch_violations():
    imports = {
        "esmkit.core.system": {"esmkit.components.stock"},
        "esmkit.core.x": {"esmkit"},
        "esmkit.core.y": {"esmkitx"},
        "esmkit.thermal.load": {"esmkit.building"},
        "esmkit.building": {"esmkit.thermal.load"},
    }
    assert layer_violations(imports) == [
        "esmkit.core.system imports esmkit.components.stock",
        "esmkit.core.x imports esmkit",
        "esmkit.thermal.load imports esmkit.building",
    ]
    assert misplaced_imports({"esmkit.core.system": {"matplotlib.pyplot"}}, "matplotlib", ("esmkit.plotting",)) == [
        "esmkit.core.system imports matplotlib"
    ]


def test_the_standard_library_is_known():
    assert "ast" in sys.stdlib_module_names
