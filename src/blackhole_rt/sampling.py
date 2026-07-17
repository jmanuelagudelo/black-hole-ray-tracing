"""Monte Carlo sampling utilities.

Two uniform-area sampling routines are used throughout the pipeline:
one to seed initial ray positions on a disk of radius ``R`` (the
observer plane), and one to seed accretion-disk points on an annulus
between ``R_in`` and ``R_out``. Both rely on inverse-transform
sampling so that points are uniformly distributed *by area*, not by
radius (naive uniform sampling of ``r`` would over-sample the center).
"""
from __future__ import annotations

import numpy as np


def sample_uniform_disk(
    n: int,
    r_outer: float,
    r_inner: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``n`` points uniformly (by area) on an annulus/disk.

    Setting ``r_inner=0`` (the default) samples a full disk, which is
    what the notebook uses for initial ray positions. Setting
    ``r_inner > 0`` samples an annulus, which is what the notebook
    uses for the accretion disk.

    Derivation: for a uniform area density, the CDF of the radius is
    ``F(r) = (r^2 - r_inner^2) / (r_outer^2 - r_inner^2)``. Inverting
    gives ``r = sqrt((r_outer^2 - r_inner^2) * u + r_inner^2)``.

    Parameters
    ----------
    n : number of points to sample.
    r_outer : outer radius.
    r_inner : inner radius (0 for a full disk).
    rng : optional numpy random Generator for reproducibility.

    Returns
    -------
    (r, theta) : radii and angles (radians), each shape ``(n,)``.
    """
    if rng is None:
        rng = np.random.default_rng()

    u = rng.random(n)
    v = rng.random(n)

    r = np.sqrt((r_outer**2 - r_inner**2) * u + r_inner**2)
    theta = 2.0 * np.pi * v
    return r, theta


def polar_to_cartesian_yz(
    r: np.ndarray, theta: np.ndarray, plane: str = "yz"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert polar (r, theta) samples into 3D Cartesian coordinates.

    The notebook places initial ray positions and disk points in the
    y-z plane (observer plane / disk plane before inclination), with
    the third axis held at zero. ``plane`` selects which two axes
    carry the polar coordinates; the remaining axis is zero.

    Returns
    -------
    (x, y, z) arrays, each shape matching ``r``.
    """
    a = r * np.cos(theta)
    b = r * np.sin(theta)
    zero = np.zeros_like(r)

    if plane == "yz":
        return zero, a, b
    if plane == "xy":
        return a, b, zero
    if plane == "xz":
        return a, zero, b
    raise ValueError(f"Unsupported plane {plane!r}; expected 'yz', 'xy', or 'xz'.")
