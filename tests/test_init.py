"""Test the layout of the package."""

from importlib import import_module

import pytest

FAMILIES = [
    'imblearn_extra.classification.tabular.clover',
    'imblearn_extra.classification.tabular.smote',
    'imblearn_extra.classification.tabular.generative',
    'imblearn_extra.classification.tabular.curation',
    'imblearn_extra.classification.tabular.llm',
    'imblearn_extra.classification.text.generation',
    'imblearn_extra.classification.text.embedding',
    'imblearn_extra.classification.text.llm',
]
REMOVED_PATHS = [
    'imblearn_extra.classification.tabular.simplicial',
    'imblearn_extra.tabular',
    'imblearn_extra.text',
    'imblearn_extra.clover',
    'imblearn_extra.gsmote',
]


@pytest.mark.parametrize('path', FAMILIES)
def test_family_imports(path):
    """Test that every family imports from its task and data type."""
    assert import_module(path).__all__


@pytest.mark.parametrize('path', REMOVED_PATHS)
def test_removed_paths(path):
    """Test that the paths of earlier versions no longer import."""
    with pytest.raises(ModuleNotFoundError):
        import_module(path)
