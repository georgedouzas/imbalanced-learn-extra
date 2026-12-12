"""Test that the package is grouped by data type and algorithm family."""

import ast
import importlib
import warnings
from pathlib import Path

import pytest

import imblearn_extra

PACKAGE_DIR = Path(imblearn_extra.__file__).parent
DATA_TYPES = ['tabular']
FAMILY_SURFACES = {
    'imblearn_extra.tabular.clover': [
        'BaseDistributor',
        'ClusterOverSampler',
        'DensityDistributor',
        'GeometricSOMO',
        'KMeansSMOTE',
        'SOM',
        'SOMO',
        'clone_modify',
        'extract_inter_data',
        'extract_intra_data',
        'generate_in_cluster',
        'generate_labels_mapping',
        'modify_nn',
    ],
    'imblearn_extra.tabular.gsmote': ['SELECTION_STRATEGIES', 'GeometricSMOTE', 'make_geometric_sample'],
}
OLD_PATHS = [
    'imblearn_extra.clover',
    'imblearn_extra.clover.over_sampling',
    'imblearn_extra.clover.clusterer',
    'imblearn_extra.clover.distribution',
    'imblearn_extra.clover.distribution.base',
    'imblearn_extra.gsmote',
    'imblearn_extra.gsmote.geometric_smote',
]


def module_name(path: Path) -> str:
    """Return the dotted name of a source file of the package."""
    parts = path.relative_to(PACKAGE_DIR.parent).with_suffix('').parts
    return '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)


def imported_modules(path: Path) -> list[str]:
    """Return the absolute names of the first-party modules a source file imports."""
    package = module_name(path) if path.name == '__init__.py' else module_name(path).rpartition('.')[0]
    names = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.level:
            base = '.'.join(package.split('.')[: len(package.split('.')) - node.level + 1])
            names.append(f'{base}.{node.module}' if node.module else base)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('imblearn_extra'):
            names.append(node.module)
        elif isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names if alias.name.startswith('imblearn_extra'))
    return names


def family_imports(family: str) -> list[str]:
    """Return the first-party modules imported by the source files of a family."""
    family_dir = PACKAGE_DIR.joinpath(*family.split('.')[1:])
    return [name for path in sorted(family_dir.rglob('*.py')) for name in imported_modules(path)]


@pytest.mark.parametrize(('family', 'names'), FAMILY_SURFACES.items())
def test_family_surface(family, names):
    """Test that a family exposes its names from one flat surface without a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        module = importlib.import_module(family)
    assert sorted(module.__all__) == sorted(names)
    assert all(hasattr(module, name) for name in names)


@pytest.mark.parametrize('data_type', DATA_TYPES)
def test_data_type_reexports_nothing(data_type):
    """Test that a data-type package re-exports nothing."""
    module = importlib.import_module(f'imblearn_extra.{data_type}')
    assert not hasattr(module, '__all__')


def test_no_core_subpackage():
    """Test that shared modules are flat at the top level."""
    assert not (PACKAGE_DIR / 'core').exists()
    assert (PACKAGE_DIR / '_types.py').exists()


@pytest.mark.parametrize('data_type', DATA_TYPES)
def test_imports_stay_inside_data_type(data_type):
    """Test that a data type imports only its own modules and the top-level shared modules."""
    allowed = (f'imblearn_extra.{data_type}', 'imblearn_extra._')
    imports = family_imports(f'imblearn_extra.{data_type}')
    assert imports
    assert all(name.startswith(allowed) for name in imports)


def test_family_imports_go_through_public_surface():
    """Test that clover reaches gsmote only through its surface, and gsmote does not import clover."""
    clover_imports = family_imports('imblearn_extra.tabular.clover')
    gsmote_imports = family_imports('imblearn_extra.tabular.gsmote')
    assert 'imblearn_extra.tabular.gsmote' in clover_imports
    assert not [name for name in clover_imports if name.startswith('imblearn_extra.tabular.gsmote.')]
    assert not [name for name in gsmote_imports if name.startswith('imblearn_extra.tabular.clover')]


def test_shared_types_come_from_top_level():
    """Test that the type aliases are imported from the top-level shared module."""
    assert 'imblearn_extra._types' in family_imports('imblearn_extra.tabular.clover')


@pytest.mark.parametrize('path', OLD_PATHS)
def test_old_paths_removed(path):
    """Test that the import paths of 0.3.0 no longer exist."""
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(path)
