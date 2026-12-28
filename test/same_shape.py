"""Comparisons for the Python drivers of this folder, which hold the shape of a result before its values.

`np.testing.assert_allclose` and `assert_array_equal` compare a single number with every entry of an array, so a result
of shape `(1,)`, or a longer one of equal entries, passes where a number is expected.
"""
import numpy as np


def _same_shape(actual, expected, options):
    got, want = np.shape(actual), np.shape(expected)
    assert got == want, f"{options.get('err_msg') or 'the result'} has the shape {got}, expected {want}"


def close(actual, expected, **options):
    """`np.testing.assert_allclose` for two of one shape."""
    _same_shape(actual, expected, options)
    np.testing.assert_allclose(actual, expected, **options)


def equal(actual, expected, **options):
    """`np.testing.assert_array_equal` for two of one shape."""
    _same_shape(actual, expected, options)
    np.testing.assert_array_equal(actual, expected, **options)
