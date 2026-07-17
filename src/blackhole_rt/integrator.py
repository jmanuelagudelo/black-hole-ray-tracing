"""Light-ray integration under the eikonal approximation.

Consolidates logic that appeared twice in the original notebook: once
as free functions, and again duplicated almost verbatim as methods of
the ``BlackHoleSimulation`` class. Event functions are built by a
factory (``make_events``) rather than closing over module-level
globals, so a single set of functions can be reused safely across
multiple simulation configurations (different ``A``, bounds, etc.)
without cross-talk.
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np
from scipy.integrate import solve_ivp
from tqdm import tqdm

from .metrics import refindex

EventFn = Callable[[float, np.ndarray], float]


def flow_deriv(t: float, state: np.ndarray, a: float) -> list[float]:
    """Right-hand side of the eikonal ray-tracing ODE.

    State vector is ``(x, y, vx, vy)``. Position derivatives are
    scaled by the local refractive index; velocity derivatives are
    sourced by its gradient (the local ray curvature).
    """
    x, y, vx, vy = state
    n, n_x, n_y = refindex(x, y, a)
    return [vx / n, vy / n, n_x, n_y]


def make_events(a: float, x_max: float, y_max: float) -> tuple[EventFn, EventFn, EventFn]:
    """Build the three terminal event functions for a given configuration.

    - ``event_horizon``: fires when the ray crosses into the horizon
      (r < a). ``direction=-1`` restricts triggering to radius
      *decreasing* through the boundary.
    - ``event_xbound`` / ``event_ybound``: fire when the ray exits the
      finite integration domain.

    All three are marked terminal, so ``solve_ivp`` stops integrating
    a ray as soon as any one of them fires.
    """

    def event_horizon(t: float, state: np.ndarray) -> float:
        x, y, _, _ = state
        return np.sqrt(x**2 + y**2) - a

    event_horizon.terminal = True
    event_horizon.direction = -1

    def event_xbound(t: float, state: np.ndarray) -> float:
        x, _, _, _ = state
        return x_max - abs(x)

    event_xbound.terminal = True
    event_xbound.direction = 0

    def event_ybound(t: float, state: np.ndarray) -> float:
        _, y, _, _ = state
        return y_max - abs(y)

    event_ybound.terminal = True
    event_ybound.direction = 0

    return event_horizon, event_xbound, event_ybound


def classify_termination(sol) -> str:
    """Map a ``solve_ivp`` result to a human-readable stop reason.

    One of ``"horizon"``, ``"x_bound"``, ``"y_bound"``, ``"t_max"``,
    or ``"failed"``. Extracted here because the notebook computed
    this identically in two separate places.
    """
    if not sol.success:
        return "failed"
    if sol.status == 1:
        if sol.t_events[0].size > 0:
            return "horizon"
        if sol.t_events[1].size > 0:
            return "x_bound"
        if sol.t_events[2].size > 0:
            return "y_bound"
    return "t_max"


class RayResult(NamedTuple):
    i: int
    r0: float
    theta0: float
    y: np.ndarray
    motivo: str
    sol: object


def shoot_rays(
    r0: np.ndarray,
    theta0: np.ndarray,
    a: float,
    x_init: float,
    vx0: float,
    vy0: float,
    t_span: tuple[float, float],
    x_max: float,
    y_max: float,
    atol: float = 1e-8,
    rtol: float = 1e-8,
    max_step: float = 1.0,
    show_progress: bool = True,
) -> list[dict]:
    """Integrate one light ray per (r0, theta0) launch position.

    Each ray is launched from ``x = x_init`` with initial transverse
    position ``y = r0[i]`` and initial velocity ``(vx0, vy0)``, then
    integrated with an adaptive RK45 scheme until it either crosses
    the horizon, exits the spatial domain, or reaches ``t_span[1]``.

    Returns a list of dicts (one per ray) with keys: ``i``, ``r0``,
    ``theta0``, ``y`` (the solver's state-history array), ``motivo``
    (stop reason), ``sol`` (the raw ``OdeResult``), ``t_events``.
    """
    events = make_events(a, x_max, y_max)
    n = len(r0)
    raw_data = []

    # Bind `a` via closure rather than solve_ivp's `args=`, since
    # `args` is forwarded to every event function too, and our event
    # functions don't (and shouldn't need to) accept it.
    def _flow_deriv(t: float, state: np.ndarray) -> list[float]:
        return flow_deriv(t, state, a)

    iterator = tqdm(range(n), desc="Shooting rays") if show_progress else range(n)
    for i in iterator:
        state0 = [x_init, r0[i], vx0, vy0]
        sol = solve_ivp(
            fun=_flow_deriv,
            t_span=t_span,
            y0=state0,
            atol=atol,
            rtol=rtol,
            events=events,
            max_step=max_step,
        )

        raw_data.append(
            {
                "i": i,
                "r0": r0[i],
                "theta0": theta0[i],
                "y": sol.y,
                "sol": sol,
                "motivo": classify_termination(sol),
                "t_events": sol.t_events,
            }
        )

    return raw_data
