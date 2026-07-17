"""Eikonal / effective-refractive-index model of gravitational lensing.

This is the single physics-defining module in the package: it encodes
the approximation used to bend light around the black hole. Light
propagation is modeled as if it were passing through a medium with a
spatially varying refractive index ``n(r)`` that reproduces the
leading-order bending of light near a compact mass, rather than
integrating the full null-geodesic equations of the Schwarzschild
metric directly.

If this project is later extended to full geodesic ray tracing (or a
Kerr metric), this is the only module that needs to change —
``integrator.py`` only depends on the ``(n, n_x, n_y)`` interface
below, not on how it's computed.

Regime of validity: this is a near-field correction to the leading
1/r refractive index, not an exact solution of the Schwarzschild null
geodesic equation. It has not yet been validated here against the
analytic photon-ring radius (~2.6 Schwarzschild radii); see the
project README's Future Work section.
"""
from __future__ import annotations

import numpy as np


def refindex(
    x: np.ndarray, y: np.ndarray, a: float, eps: float = 1e-9
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Effective refractive index and its gradient at (x, y).

    Parameters
    ----------
    x, y : Cartesian coordinates (same units as ``a``).
    a : gravitational radius of the black hole. In geometrized units
        this corresponds to the Schwarzschild radius; it also marks
        the coordinate radius at which ``n`` diverges (the horizon).
    eps : small regularization added to the radius to avoid division
        by zero at ``r = 0``.

    Returns
    -------
    (n, n_x, n_y) : the refractive index and its partial derivatives
        with respect to x and y, each with the same shape as ``x``.
    """
    r = np.sqrt(x**2 + y**2)
    n = 1.0 / (1.0 - a / (r + eps))

    # Near-field correction factor to the leading 1/r term.
    fac = np.abs(1.0 - 9.0 * (a / (r + eps)) ** 2 / 8.0)

    n_x = -fac * n**2 * a * x / (r + eps) ** 3
    n_y = -fac * n**2 * a * y / (r + eps) ** 3
    return n, n_x, n_y
