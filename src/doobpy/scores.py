"""Proper scoring rules for path ensembles."""

from __future__ import annotations

import numpy as np

__all__ = ["es_score", "vs_score"]


def es_score(y_obs, dat):
    """Energy score of an ensemble against a realised path.

    Strictly proper; sensitive to both location and spread.
    Gneiting and Raftery (2007), eq. 22.  Lower is better.
    """
    from scipy.spatial.distance import pdist

    y_obs = np.asarray(y_obs, dtype=float)
    dat = np.asarray(dat, dtype=float)
    if dat.ndim == 1:
        dat = dat.reshape(-1, 1)
    m = dat.shape[1]
    t1 = np.mean(np.sqrt(np.sum((dat - y_obs[:, None]) ** 2, axis=0)))
    t2 = np.sum(pdist(dat.T)) / m ** 2
    return float(t1 - t2)


def vs_score(y_obs, dat, p=0.5):
    """Variogram score of order ``p``.

    Sensitive to the cross-horizon dependence structure but not to the
    marginals, so it complements :func:`es_score`.  Scheuerer and Hamill (2015).
    """
    y_obs = np.asarray(y_obs, dtype=float)
    dat = np.asarray(dat, dtype=float)
    if dat.ndim == 1:
        dat = dat.reshape(-1, 1)
    h = dat.shape[0]
    if h < 2:
        return 0.0
    obs_pw = np.abs(np.subtract.outer(y_obs, y_obs)) ** p
    diff = dat[:, np.newaxis, :] - dat[np.newaxis, :, :]
    sim_pw = np.mean(np.abs(diff) ** p, axis=2)
    return float(np.sum((obs_pw - sim_pw) ** 2))
