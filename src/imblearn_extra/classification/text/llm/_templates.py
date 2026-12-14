"""Read the fields of a prompt template."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from string import Formatter


def template_fields(template: str) -> list[str]:
    """Return the named fields of a prompt template, in order of first appearance.

    Args:
        template:
            The prompt template.

    Returns:
        The names of its fields, or an empty list when the template does not parse.

    Examples:
        >>> from imblearn_extra.classification.text.llm import template_fields
        >>> template_fields('Write {n_samples} texts of {label}, like {examples} and {label}.')
        ['n_samples', 'label', 'examples']
    """
    try:
        fields = [field for _, field, _, _ in Formatter().parse(template) if field]
    except ValueError:
        return []
    return list(dict.fromkeys(fields))
