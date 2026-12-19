"""Integer ambiguity resolution by LAMBDA (backed by C++20 ``cssrlib._cpp``).

References:
  [1] P.J.G. Teunissen, The least-square ambiguity decorrelation adjustment:
      a method for fast GPS ambiguity estimation, J. Geodesy, Vol.70, 65-82, 1995.
  [2] X.-W. Chang, X. Yang, T. Zhou, MLAMBDA: A modified LAMBDA method for
      integer least-squares estimation, J. Geodesy, Vol.79, 552-565, 2005.
"""

from __future__ import annotations

import numpy as np

from cssrlib import _cpp


class LambdaError(np.linalg.LinAlgError):
    """Ambiguity-resolution failure (e.g. non positive-definite covariance)."""


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except _cpp.LambdaError as exc:
        raise LambdaError(str(exc)) from exc


def ldldecom(Q):
    """Compute LDL^T decomposition of symmetric positive-definite ``Q``."""
    return _call(_cpp.ldldecom, np.asarray(Q, dtype=np.float64))


def reduction(L, d):
    """Integer Gauss Z-transformation decorrelation."""
    return _cpp.reduction(
        np.asarray(L, dtype=np.float64),
        np.asarray(d, dtype=np.float64),
    )


def sr_boost(d):
    """Bootstrapping success-rate lower bound from conditional variances ``d``."""
    return float(_cpp.sr_boost(np.asarray(d, dtype=np.float64)))


def estimILS(L, d, ahat, ncands=2):
    """Schnorr-Euchner integer least-squares search."""
    return _cpp.estimILS(
        np.asarray(L, dtype=np.float64),
        np.asarray(d, dtype=np.float64),
        np.asarray(ahat, dtype=np.float64),
        int(ncands),
    )


def mlambda(ahat, Qahat, ncands=2, parmode=1, P0=0.995):
    """Modified LAMBDA method for integer ambiguity resolution."""
    return _call(
        _cpp.mlambda,
        np.asarray(ahat, dtype=np.float64),
        np.asarray(Qahat, dtype=np.float64),
        int(ncands),
        int(parmode),
        float(P0),
    )
