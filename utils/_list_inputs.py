"""Helpers for save nodes that declare ``is_input_list=True``.

ComfyUI passes linked inputs to an ``is_input_list`` node whole instead of
slicing them per item:

* a scalar upstream output arrives as the raw value;
* a list output (``Load Zip``, ``Load Image`` filename, ``Get File Count`` ...)
  arrives as a Python list;
* a missing/lazy link arrives as ``(None,)``;
* widget inputs arrive wrapped in a one-item list ``[value]``.

Receiving lists whole also keeps empty lists safe: without ``is_input_list``
ComfyUI's per-item mapping indexes ``v[-1]`` on the empty list and raises
``IndexError``, aborting the whole prompt.
"""

from __future__ import annotations


def first_input(value, default=None):
    """Return the actual value of a widget input wrapped by ``is_input_list``."""
    if isinstance(value, (list, tuple)):
        for item in value:
            if item is not None:
                return item
        return default
    return default if value is None else value


def list_input_items(value) -> list:
    """Normalize a linked media input into the list of items to process.

    ``None``, ``(None,)`` and ``[]`` all mean "nothing to save"; a single
    value becomes a one-item list; a list/tuple is flattened one level with
    ``None`` entries dropped.
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [item for item in value if item is not None]
    return [value]


def flatten_list_input(value) -> list:
    """Flatten nested list/tuple inputs into a flat list, dropping None."""
    items = []

    def walk(item):
        if isinstance(item, (list, tuple)):
            for child in item:
                walk(child)
        elif item is not None:
            items.append(item)

    walk(value)
    return items
