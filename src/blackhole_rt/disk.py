"""Accretion disk generation.

Builds a geometrically thin annular disk and tilts it to a chosen
inclination. Sampling reuses ``sampling.sample_uniform_disk`` (a full
disk is a degenerate annulus with ``r_inner=0``); the disk itself
sets ``r_inner=R_in``.

Inclination convention
-----------------------
``inc_deg`` follows the face-on convention used in observational
astronomy: ``inc_deg=0`` is face-on (disk normal pointing at the
observer along x), and ``inc_deg=90`` is edge-on. This matches how
inclination is reported for accretion disks and in EHT-style imaging
papers. The angle is passed directly to
``Rotation.from_euler('y', inc_deg, degrees=True)`` with no
complement — earlier exploratory code in this project used a
``90 - inc_deg`` complement, which silently swapped the meaning of
"inclination"; that convention has been dropped here in favor of the
more intuitive, standard one.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .sampling import sample_uniform_disk


def generate_disk(
    n_points: int,
    r_in: float,
    r_out: float,
    inc_deg: float,
    rng: np.random.Generator | None = None,
) -> tuple[dict, float]:
    """Sample and incline an accretion disk.

    Parameters
    ----------
    n_points : number of disk points to sample.
    r_in, r_out : inner and outer disk radii.
    inc_deg : inclination in degrees, face-on convention (0 = face-on,
        90 = edge-on).
    rng : optional numpy random Generator for reproducibility.

    Returns
    -------
    (pos_disk_data, d_ave) : a dict with keys ``x``, ``y``, ``z``
        (each shape ``(n_points,)``) giving the disk points in the
        inclined 3D frame, and ``d_ave``, the mean nearest-neighbor
        spacing used downstream as the ray-disk intersection
        threshold.
    """
    r_disk, theta_disk = sample_uniform_disk(n_points, r_out, r_in, rng=rng)

    x_disk = np.zeros(n_points)
    y_disk = r_disk * np.cos(theta_disk)
    z_disk = r_disk * np.sin(theta_disk)

    d_ave = np.sqrt(np.pi * r_out**2 / n_points)

    rot = Rotation.from_euler("y", inc_deg, degrees=True)
    pos_disk = np.vstack([x_disk, y_disk, z_disk]).T
    pos_disk_rot = rot.apply(pos_disk).T

    pos_disk_data = {
        "x": pos_disk_rot[0],
        "y": pos_disk_rot[1],
        "z": pos_disk_rot[2],
    }
    return pos_disk_data, d_ave
