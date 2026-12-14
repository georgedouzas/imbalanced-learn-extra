"""Test the fields of a prompt template."""

import pytest

from imblearn_extra.classification.text.llm import template_fields

TEMPLATES = [
    ('{examples}', ['examples']),
    ('Write {n_samples} texts of {label}:\n{examples}', ['n_samples', 'label', 'examples']),
    ('{label} and {label}', ['label']),
    ('a {broken', []),
    ('none', []),
]


@pytest.mark.parametrize(('template', 'fields'), TEMPLATES)
def test_template_fields(template, fields):
    """Test that the fields of a template are found once each in order, and none for a template that does not parse."""
    assert template_fields(template) == fields
