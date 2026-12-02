"""Find datacompy's pandas comparison class across datacompy releases."""

import typing as t


def import_datacompy_compare() -> t.Any:
    """Return datacompy's pandas comparison class.

    datacompy >= 1.0 calls it ``PandasCompare`` and removed ``datacompy.core``;
    0.14-0.19 expose it as ``datacompy.core.Compare``; older releases expose
    ``datacompy.Compare``. Raises ``ImportError`` if datacompy is not installed.
    """
    try:
        from datacompy import PandasCompare

        return PandasCompare
    except ImportError:
        pass
    try:
        from datacompy.core import Compare

        return Compare
    except ImportError:
        pass
    from datacompy import Compare  # type: ignore[attr-defined]

    return Compare
