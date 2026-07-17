"""Plotting functions.

Pure consumers of already-computed data — no physics or geometry is
computed here. Kept separate from the pipeline modules so figures can
be regenerated or restyled without re-running the (comparatively
expensive) ray-shooting step.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

_MOTIVO_COLORS = {
    "horizon": "red",
    "x_bound": "blue",
    "y_bound": "blue",
    "t_max": "gray",
    "failed": "orange",
}


def plot_initial_distribution(r0: np.ndarray, theta0: np.ndarray, r_outer: float) -> None:
    """Scatter plot of initial ray launch positions on the observer plane."""
    y0 = r0 * np.cos(theta0)
    z0 = r0 * np.sin(theta0)

    plt.style.use("dark_background")
    plt.figure(figsize=(6, 6))
    plt.scatter(y0, z0, s=25)
    phi = np.linspace(0, 2 * np.pi, len(r0))
    plt.plot(r_outer * np.cos(phi), r_outer * np.sin(phi), "w--", lw=1, label=f"R = {r_outer}")
    plt.axis("equal")
    plt.xlabel("y")
    plt.ylabel("z")
    plt.title(f"Uniform distribution of {len(r0)} initial ray positions")
    plt.legend()
    plt.show()


def plot_ray_trajectories_2d(raw_data: list[dict], a: float) -> go.Figure:
    """Interactive 2D plot of bent ray trajectories, colored by stop reason."""
    fig = go.Figure()

    for ray in raw_data:
        x, y = ray["y"][0], ray["y"][1]
        motivo = ray["motivo"]
        color = _MOTIVO_COLORS.get(motivo, "gray")
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                line=dict(color=color, width=1),
                name=f"Ray {ray['i']} ({motivo})",
                hovertemplate=(
                    f"<b>Ray {ray['i']}</b><br>x: %{{x:.2f}}<br>y: %{{y:.2f}}<br>"
                    f"stop reason: {motivo}<extra></extra>"
                ),
            )
        )

    theta = np.linspace(0, 2 * np.pi, 200)
    fig.add_trace(
        go.Scatter(
            x=a * np.cos(theta),
            y=a * np.sin(theta),
            mode="lines",
            line=dict(color="black", width=3),
            fill="toself",
            fillcolor="rgba(0,0,0,0.4)",
            name="Horizon (r=A)",
        )
    )

    fig.update_layout(
        title="Ray trajectories under the eikonal approximation",
        xaxis_title="x",
        yaxis_title="y",
        width=800,
        height=700,
        xaxis=dict(scaleanchor="y", scaleratio=1),
        yaxis=dict(),
        showlegend=False,
        template="plotly_dark",
    )
    return fig


def plot_disk_3d(pos_disk_data: dict, inc_deg: float) -> go.Figure:
    """Interactive 3D scatter of the inclined accretion disk."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=pos_disk_data["x"],
            y=pos_disk_data["y"],
            z=pos_disk_data["z"],
            mode="markers",
            marker=dict(size=2, color=pos_disk_data["z"], colorscale="viridis", opacity=0.7),
            name="Inclined disk",
        )
    )
    fig.update_layout(
        title=f"Accretion disk inclined {inc_deg}\u00b0 (face-on convention)",
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
        template="plotly_dark",
        width=800,
        height=700,
    )
    return fig


def plot_rays_and_disk_3d(
    data_allrays: list[dict],
    pos_disk_data: dict,
    a: float,
    sample_size: int = 120,
    show_horizon: bool = True,
) -> go.Figure:
    """Interactive 3D plot combining a subsample of rays, the disk, and the horizon."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter3d(
            x=pos_disk_data["x"],
            y=pos_disk_data["y"],
            z=pos_disk_data["z"],
            mode="markers",
            marker=dict(size=1.5, opacity=0.6, color="lightcyan"),
            name="Disk",
        )
    )

    total = len(data_allrays)
    indices = np.linspace(0, total - 1, min(sample_size, total)).astype(int)
    shown_legends: set[str] = set()

    for idx in indices:
        ray = data_allrays[idx]
        motivo = ray["motivo"]
        color = _MOTIVO_COLORS.get(motivo, "gray")
        showlegend = motivo not in shown_legends
        shown_legends.add(motivo)

        fig.add_trace(
            go.Scatter3d(
                x=ray["x"],
                y=ray["y"],
                z=ray["z"],
                mode="lines",
                line=dict(color=color, width=2),
                opacity=0.9,
                name=motivo if showlegend else None,
                showlegend=showlegend,
            )
        )

    if show_horizon:
        u = np.linspace(0, 2 * np.pi, 40)
        v = np.linspace(0, np.pi, 20)
        uu, vv = np.meshgrid(u, v)
        x_s = a * np.cos(uu) * np.sin(vv)
        y_s = a * np.sin(uu) * np.sin(vv)
        z_s = a * np.cos(vv)
        fig.add_trace(
            go.Surface(
                x=x_s,
                y=y_s,
                z=z_s,
                colorscale=[[0, "black"], [1, "black"]],
                showscale=False,
                opacity=0.8,
                name="Horizon",
            )
        )

    fig.update_layout(
        template="plotly_dark",
        scene=dict(aspectmode="data", xaxis_title="x", yaxis_title="y", zaxis_title="z"),
        width=900,
        height=700,
        title="3D ray trajectories, colored by stop reason",
    )
    return fig


def plot_hit_mask(data_allrays: list[dict], r0: np.ndarray, theta0: np.ndarray) -> None:
    """2D scatter distinguishing rays that hit the disk from those that didn't."""
    y_init = r0 * np.cos(theta0)
    z_init = r0 * np.sin(theta0)
    hit_mask = np.array([ray["r_intersect"] is not None for ray in data_allrays])
    hits = int(hit_mask.sum())

    plt.style.use("dark_background")
    plt.figure(figsize=(7, 7))
    plt.scatter(y_init, z_init, s=4, color="dodgerblue", alpha=0.3, label="Initial positions")
    plt.scatter(
        y_init[hit_mask], z_init[hit_mask], s=12, color="red", alpha=0.9, label="Hits disk"
    )
    plt.xlabel("y")
    plt.ylabel("z")
    plt.title(f"Distribution of {len(r0)} rays, {hits} hitting the disk")
    plt.axis("equal")
    plt.legend(loc="upper right")
    plt.show()


def show_blackhole(
    data_allrays: list[dict],
    r0: np.ndarray,
    theta0: np.ndarray,
    inc_deg: float,
    a: float,
    save_path: str | None = None,
) -> None:
    """Render the synthesized black hole silhouette, colored by intersection radius."""
    y_init = r0 * np.cos(theta0)
    z_init = r0 * np.sin(theta0)

    r_hits = np.array(
        [
            ray["r_intersect"] if ray["r_intersect"] is not None else np.nan
            for ray in data_allrays
        ]
    )
    hit_mask = ~np.isnan(r_hits)
    valid_r = r_hits[hit_mask]
    vmin, vmax = np.percentile(valid_r, [1, 99])
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.cm.inferno

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(8, 8))

    sc = ax.scatter(
        y_init[hit_mask],
        z_init[hit_mask],
        c=r_hits[hit_mask],
        cmap=cmap,
        norm=norm,
        s=10,
        alpha=0.9,
        label="Disk hit",
    )

    theta = np.linspace(0, 2 * np.pi, 300)
    ax.plot(a * np.cos(theta), a * np.sin(theta), color="white", lw=1.0, label="Event horizon")

    cbar = fig.colorbar(sc, ax=ax, label="Intersection radius (r_hit)")
    cbar.ax.invert_yaxis()

    ax.set_xlabel("y")
    ax.set_ylabel("z")
    ax.set_title(
        f"Black hole silhouette ({len(data_allrays)} rays) "
        f"— Disk inclination = {inc_deg:.1f}°"
    )
    ax.axis("equal")

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()
