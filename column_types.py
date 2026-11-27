"""Column type checks that work on pandas 2 and pandas 3.

pandas 3 stores text in a new `str` dtype instead of `object`, so a check like
`dtype == 'object'` misses text columns there. `is_text` covers both.
"""
from pandas.api.types import is_object_dtype, is_string_dtype


def is_text(series):
    """True for text columns: `object` (pandas 2) or `str` / `string` (pandas 3)."""
    return is_object_dtype(series.dtype) or is_string_dtype(series.dtype)
