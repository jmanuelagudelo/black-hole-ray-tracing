"""Ray-disk intersection detection.

For each ray's 3D trajectory, finds the nearest disk point and treats
it as a hit if the distance falls below ``d_ave`` (the disk's mean
inter-point spacing, computed in ``disk.py``). This is a
resolution-dependent heuristic: it will under- or over-report hits if
``d_ave`` isn't representative of the local disk sampling density —
worth keeping in mind if ray or disk point counts change
substantially between runs.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm


def find_disk_intersections(
    data_allrays: list[dict],
    pos_disk_data: dict,
    d_ave: float,
    show_progress: bool = True,
) -> list[dict]:
    """Annotate each ray in-place with hit / intersection-radius info.

    Parameters
    ----------
    data_allrays : output of ``geometry.rays_to_3d``. Mutated in
        place: each ray dict gains ``hit`` (bool), ``r_intersect``
        (float radial distance of the hit point, or ``None``), and
        ``hit_point`` (the (x, y, z) hit location, or ``None``).
    pos_disk_data : output of ``disk.generate_disk`` (the ``dict``
        half of the return tuple).
    d_ave : intersection distance threshold (mean disk point spacing).
    show_progress : show a tqdm progress bar.

    Returns
    -------
    The same ``data_allrays`` list, for convenience chaining.
    """
    disk_points = np.column_stack(
        (pos_disk_data["x"], pos_disk_data["y"], pos_disk_data["z"])
    )
    disk_tree = cKDTree(disk_points)

    iterator = (
        tqdm(data_allrays, desc="Finding ray-disk intersections")
        if show_progress
        else data_allrays
    )
    for ray in iterator:
        ray_points = np.column_stack((ray["x"], ray["y"], ray["z"]))
        d_min, _ = disk_tree.query(ray_points, k=1)

        i_hit = np.argmin(d_min)
        if d_min[i_hit] < d_ave:
            p_hit = ray_points[i_hit]
            ray["hit"] = True
            ray["r_intersect"] = float(np.linalg.norm(p_hit))
            ray["hit_point"] = p_hit
        else:
            ray["hit"] = False
            ray["r_intersect"] = None
            ray["hit_point"] = None

    return data_allrays
