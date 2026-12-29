"""Compare result shapes before comparing values in the Python test drivers.

`np.testing.assert_allclose` and `assert_array_equal` compare a single number with every entry of an array, so a result
of shape `(1,)`, or a longer one of equal entries, passes where a number is expected.
"""
import numpy as np


def same_shape(actual, expected, err_msg=""):
    got, want = np.shape(actual), np.shape(expected)
    assert got == want, f"{err_msg or 'the result'} has shape {got}, expected {want}"


def close(actual, expected, **options):
    """Compare values within tolerance, requiring identical shapes."""
    same_shape(actual, expected, options.get("err_msg"))
    np.testing.assert_allclose(actual, expected, **options)


def equal(actual, expected, **options):
    """Compare values exactly, requiring identical shapes."""
    same_shape(actual, expected, options.get("err_msg"))
    np.testing.assert_array_equal(actual, expected, **options)
