"""Packaged datasets.

The same series ships with the R package ``doobr`` as ``data(itaload)``; the two
copies are checked against each other by ``tests/test_data.py``.
"""

from __future__ import annotations

import csv
import gzip
from importlib import resources

import numpy as np

__all__ = ["load_itaload", "DOW_LEVELS", "MONTH_LEVELS"]

DOW_LEVELS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MONTH_LEVELS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def load_itaload(as_frame=False):
    """Italian daily electricity load, 1 January 2023 to 30 September 2025.

    1004 daily observations with the calendar variables used in the worked
    example.  The series has the features that exercise the method: strong
    deterministic seasonality at the weekly and annual frequencies, genuine
    conditional heteroskedasticity, and a horizon long enough for the sampling
    error of a path ensemble to matter.

    Columns:

    ``date``
        ``numpy.datetime64[D]``.
    ``load``
        Daily total load in MWh.  Mean 426 GWh, coefficient of variation 0.15.
    ``temperature``
        Daily mean temperature in degrees Celsius.  **A stochastic regressor**:
        passing it to ``fit`` gives the law of load *conditional on a known
        temperature path*, not the predictive law of load.  See
        ``examples/electricity.py``.
    ``holiday``
        Italian national holiday not falling at a weekend.
    ``bridge``
        Weekday sandwiched between two non-working days.
    ``dow``
        Day of the week as 1--7, Monday to Sunday (see :data:`DOW_LEVELS`).
    ``month``
        Month as 1--12 (see :data:`MONTH_LEVELS`).

    Parameters
    ----------
    as_frame : bool
        If true, return a :class:`pandas.DataFrame` with ``dow`` and ``month``
        as ordered categoricals.  Requires pandas.  The default returns a plain
        dict of NumPy arrays and needs nothing beyond NumPy.

    Returns
    -------
    dict of numpy.ndarray, or pandas.DataFrame
    """
    with resources.files("doobpy.data").joinpath("itaload.csv.gz").open("rb") as fh:
        with gzip.open(fh, "rt", newline="") as gz:
            rows = list(csv.DictReader(gz))

    def col(name, cast):
        return np.array([cast(r[name]) for r in rows])

    data = {
        "date": col("date", np.datetime64),
        "load": col("load", float),
        "temperature": col("temperature", float),
        "holiday": col("holiday", lambda s: s == "True"),
        "bridge": col("bridge", lambda s: s == "True"),
        "dow": col("dow", int),
        "month": col("month", int),
    }

    if not as_frame:
        return data

    import pandas as pd

    df = pd.DataFrame(data)
    df["dow"] = pd.Categorical.from_codes(df["dow"] - 1, DOW_LEVELS, ordered=True)
    df["month"] = pd.Categorical.from_codes(df["month"] - 1, MONTH_LEVELS, ordered=True)
    return df


def dummies(codes, n_levels, drop_first=True):
    """Indicator columns for integer codes ``1..n_levels``.

    A three-line helper so the examples need no pandas and no patsy.
    """
    codes = np.asarray(codes, dtype=int)
    start = 2 if drop_first else 1
    return np.column_stack([(codes == k).astype(float)
                            for k in range(start, n_levels + 1)])
