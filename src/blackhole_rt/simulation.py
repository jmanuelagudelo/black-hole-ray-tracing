"""Simulation orchestrator.

``BlackHoleSimulation`` composes the pipeline modules in order and
holds per-run state. It deliberately contains no physics or geometry
logic of its own — everything here delegates to ``sampling``,
``integrator``, ``geometry``, ``disk``, and ``intersections``. This
is the fix for the original notebook's ``BlackHoleSimulation`` class,
which re-implemented ``refindex``, ``flow_deriv``, the termination
events, and the rotation matrix as methods, duplicating the
free-function versions defined earlier in the same notebook.

Inclination uses the face-on convention throughout: ``inc_deg=0`` is
face-on, ``inc_deg=90`` is edge-on. See ``disk.py`` for details.
"""
from __future__ import annotations

import numpy as np

from . import disk as disk_mod
from . import geometry
from . import intersections as intersections_mod
from . import visualization
from .integrator import shoot_rays
from .sampling import sample_uniform_disk


class BlackHoleSimulation:
    """End-to-end black hole silhouette simulation.

    Parameters
    ----------
    n_rays : number of light rays to shoot.
    inc_deg : accretion disk inclination in degrees, face-on
        convention (0 = face-on, 90 = edge-on).
    a : gravitational radius of the black hole (sets the horizon and
        the strength of lensing).
    n_disk : number of accretion disk sample points.
    r_in, r_out : inner and outer accretion disk radii.
    r_launch : radius of the observer-plane disk that initial ray
        positions are sampled from.
    x_init : x-coordinate rays are launched from (should be well
        outside the region where lensing is significant).
    vx0, vy0 : initial ray velocity components (natural units, c=1).
    t_span : integration time span passed to ``solve_ivp``.
    x_max, y_max : half-widths of the spatial domain; a ray exiting
        this box is considered escaped.
    seed : optional seed for reproducible sampling.
    """

    def __init__(
        self,
        n_rays: int,
        inc_deg: float,
        a: float,
        n_disk: int = 5000,
        r_in: float = 15.0,
        r_out: float = 50.0,
        r_launch: float = 70.0,
        x_init: float = -100.0,
        vx0: float = 1.0,
        vy0: float = 0.0,
        t_span: tuple[float, float] = (0.0, 400.0),
        x_max: float = 300.0,
        y_max: float = 300.0,
        seed: int | None = None,
    ) -> None:
        self.n_rays = n_rays
        self.inc_deg = inc_deg
        self.a = a
        self.n_disk = n_disk
        self.r_in = r_in
        self.r_out = r_out
        self.r_launch = r_launch
        self.x_init = x_init
        self.vx0 = vx0
        self.vy0 = vy0
        self.t_span = t_span
        self.x_max = x_max
        self.y_max = y_max
        self.rng = np.random.default_rng(seed)

        # Populated by run().
        self.r0: np.ndarray | None = None
        self.theta0: np.ndarray | None = None
        self.raw_data: list[dict] | None = None
        self.pos_disk_data: dict | None = None
        self.d_ave: float | None = None
        self.data_allrays: list[dict] | None = None

    def run(self, show_progress: bool = True) -> tuple[list[dict], dict]:
        """Run the full pipeline: sample, shoot, rotate, build disk, intersect.

        Returns
        -------
        (data_allrays, pos_disk_data) : the final per-ray 3D data
            (with hit/intersection info attached) and the disk point
            cloud, matching the notebook's original return signature.
        """
        self.r0, self.theta0 = sample_uniform_disk(self.n_rays, self.r_launch, rng=self.rng)

        self.raw_data = shoot_rays(
            r0=self.r0,
            theta0=self.theta0,
            a=self.a,
            x_init=self.x_init,
            vx0=self.vx0,
            vy0=self.vy0,
            t_span=self.t_span,
            x_max=self.x_max,
            y_max=self.y_max,
            show_progress=show_progress,
        )

        self.data_allrays = geometry.rays_to_3d(self.raw_data)

        self.pos_disk_data, self.d_ave = disk_mod.generate_disk(
            self.n_disk, self.r_in, self.r_out, self.inc_deg, rng=self.rng
        )

        intersections_mod.find_disk_intersections(
            self.data_allrays, self.pos_disk_data, self.d_ave, show_progress=show_progress
        )

        return self.data_allrays, self.pos_disk_data

    # -- Convenience plotting wrappers -------------------------------

    def show_blackhole(self, save_path: str | None = None) -> None:
        self._require_run()
        
        visualization.show_blackhole(
            self.data_allrays, self.r0, self.theta0, self.inc_deg, self.a, save_path=save_path
        )

    def plot_trajectories(self, sample_size: int = 120, show_horizon: bool = True):
        self._require_run()
        return visualization.plot_rays_and_disk_3d(
            self.data_allrays,
            self.pos_disk_data,
            self.a,
            sample_size=sample_size,
            show_horizon=show_horizon,
        )

    def _require_run(self) -> None:
        if self.data_allrays is None:
            raise RuntimeError("Call .run() before requesting plots or results.")
