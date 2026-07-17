"""Ray-frame rotation utilities.

Each integrated ray lives in a 2D (x, y) plane defined by its own
launch angle ``theta0`` (the plane containing the optical axis and
the ray's initial offset direction). To assemble a coherent 3D scene,
every ray's 2D trajectory is rotated about the x-axis by its own
``theta0`` back into the shared 3D observer frame.

This is distinct from the disk's inclination rotation in ``disk.py``:
that rotation tilts the *disk itself* about the y-axis by a single
shared angle, whereas this rotation places each *ray* into its
correct azimuthal position around the optical axis. They are both
implemented with elementary rotation matrices but act on different
objects for different physical reasons — kept in separate modules to
avoid conflating them.
"""
from __future__ import annotations

import numpy as np


def rotate_about_x(theta: float, points: np.ndarray) -> np.ndarray:
    """Rotate an (N, 3) array of points about the x-axis by ``theta`` radians."""
    c, s = np.cos(theta), np.sin(theta)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    return np.asarray(points).dot(rx.T)


def rays_to_3d(raw_data: list[dict]) -> list[dict]:
    """Rotate each ray's 2D (x, y) trajectory into the shared 3D frame.

    Parameters
    ----------
    raw_data : output of ``integrator.shoot_rays``. Each entry must
        have keys ``y`` (2 x T state history, rows are x(t), y(t)),
        ``theta0``, ``r0``, and ``motivo``.

    Returns
    -------
    List of dicts with keys ``x``, ``y``, ``z`` (each shape ``(T,)``),
    plus the carried-through ``theta0``, ``r0``, and ``motivo``.
    """
    data_allrays = []
    for ray in raw_data:
        state = ray["y"]
        theta = ray["theta0"]

        xs, ys = state[0], state[1]
        zs = np.zeros_like(xs)
        pts = np.vstack([xs, ys, zs]).T
        pts_rot = rotate_about_x(theta, pts)

        data_allrays.append(
            {
                "x": pts_rot[:, 0],
                "y": pts_rot[:, 1],
                "z": pts_rot[:, 2],
                "theta0": theta,
                "r0": ray["r0"],
                "motivo": ray["motivo"],
            }
        )
    return data_allrays
