"""Compatibility shim for importing datacompy's Compare class across versions.

datacompy moved the class between releases:

- 0.14–0.18: ``datacompy.Compare`` and ``datacompy.core.Compare``
- 0.19: only ``datacompy.core.Compare`` (top-level alias removed)
- 1.x: ``datacompy.PandasCompare`` (``datacompy.core`` module removed)
"""

import typing as t


def import_datacompy_compare() -> t.Type:
    """Import datacompy's pandas Compare class, across supported versions."""
    try:
        from datacompy import Compare  # type: ignore[attr-defined]

        return Compare
    except ImportError:
        pass

    try:
        from datacompy.core import Compare

        return Compare
    except ImportError:
        pass

    try:
        from datacompy import PandasCompare

        return PandasCompare
    except ImportError:
        raise ImportError(
            "datacompy is required for DataCompyScore. "
            "Please install it using `pip install datacompy`"
        )
