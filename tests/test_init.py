"""Test the layout of the package."""

import ast
from importlib import import_module
from pathlib import Path

import pytest

import imblearn_extra

FAMILIES = [
    'imblearn_extra.classification.smote',
    'imblearn_extra.classification.clover',
    'imblearn_extra.classification.generative.models',
    'imblearn_extra.classification.generative.curation',
    'imblearn_extra.classification.generative.llm',
    'imblearn_extra.classification.generative.text',
    'imblearn_extra.regression',
]
REMOVED_PATHS = [
    'imblearn_extra.classification.tabular',
    'imblearn_extra.classification.text',
    'imblearn_extra.tabular',
    'imblearn_extra.text',
    'imblearn_extra.clover',
    'imblearn_extra.gsmote',
]
PACKAGE = Path(imblearn_extra.__file__).parent
GROUPS = [path.parent for path in PACKAGE.rglob('_base.py') if any(path.parent.glob('*/__init__.py'))]


def imports_base(package, group):
    """Return whether a module of the package imports the `_base` module of the group."""
    for path in package.rglob('*.py'):
        level = len(path.relative_to(group).parts)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom) and node.module == '_base' and node.level == level:
                return True
    return False


@pytest.mark.parametrize('path', FAMILIES)
def test_family_imports(path):
    """Test that every family imports from its task and method."""
    assert import_module(path).__all__


@pytest.mark.parametrize('path', REMOVED_PATHS)
def test_removed_paths(path):
    """Test that the paths of earlier versions no longer import."""
    with pytest.raises(ModuleNotFoundError):
        import_module(path)


def test_base_modules_used_by_every_package():
    """Test that a base module beside subpackages is used by every one of them."""
    packages = [(init.parent, group) for group in GROUPS for init in group.glob('*/__init__.py')]
    assert packages
    assert [str(package) for package, group in packages if not imports_base(package, group)] == []
