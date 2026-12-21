"""Test the layout of the package."""

from importlib import import_module
from inspect import isclass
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
BASES = sorted(path.relative_to(PACKAGE.parent).as_posix() for path in PACKAGE.rglob('_base.py'))


def load_classes(path):
    """Return the classes that a module defines."""
    name = '.'.join(path.relative_to(PACKAGE.parent).with_suffix('').parts)
    return [value for value in vars(import_module(name)).values() if isclass(value) and value.__module__ == name]


def inherits(paths, bases):
    """Return whether a class of the modules inherits from one of the base classes."""
    return any(issubclass(cls, tuple(bases)) for path in paths for cls in load_classes(path))


@pytest.mark.parametrize('path', FAMILIES)
def test_family_imports(path):
    """Test that every family imports from its task and method."""
    assert import_module(path).__all__


@pytest.mark.parametrize('path', REMOVED_PATHS)
def test_removed_paths(path):
    """Test that the paths of earlier versions no longer import."""
    with pytest.raises(ModuleNotFoundError):
        import_module(path)


@pytest.mark.parametrize('base', BASES)
def test_base_module_serves_every_module(base):
    """Test that every module and every subpackage beside a base module inherits from one of its classes."""
    path = PACKAGE.parent / base
    bases = load_classes(path)
    modules = [[module] for module in path.parent.glob('*.py') if module.name not in ('__init__.py', path.name)]
    packages = [list(init.parent.rglob('_*.py')) for init in path.parent.glob('*/__init__.py')]
    assert bases
    assert [paths[0].as_posix() for paths in modules + packages if not inherits(paths, bases)] == []
