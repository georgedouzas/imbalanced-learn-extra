"""Implementation of Self-Organizing Map."""

from ._som import SOM, generate_labels_mapping

__all__: list[str] = ['SOM', 'generate_labels_mapping']
