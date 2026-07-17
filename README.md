# black-hole-ray-tracing# Black Hole Ray Tracing: Monte Carlo Synthesis of a Gravitational Lensing Silhouette

<p align="center">
  <img src="images/banner_placeholder.png" alt="Black hole silhouette at multiple inclinations" width="800">
  <br>
  <em>Placeholder — replace with a composite of the 20°/45°/70° silhouette renders once regenerated from <code>src/</code>.</em>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/status-active-brightgreen.svg" alt="Status: active">
</p>

A from-scratch Monte Carlo ray tracer that synthesizes the observed silhouette of a black hole surrounded by a thin, inclined accretion disk, using the eikonal (refractive-index) approximation to gravitational light bending. Originally developed for the *Astrofísica Moderna* course at Universidad de Antioquia, and reorganized here as a reproducible open-source project.

---

## Scientific Motivation

The 2019 and 2022 Event Horizon Telescope images of M87\* and Sgr A\* turned the "shadow" of a black hole from a theoretical prediction into an observed feature. That shadow is not a picture of the event horizon itself, but the imprint of strong gravitational lensing on the light emitted by a surrounding accretion flow: photons passing close to the black hole are bent, some fall in, and the boundary between capture and escape traces a sharp silhouette against the disk's glow.

This project reproduces that phenomenon numerically, at a level of physical approximation appropriate for an undergraduate computational astrophysics exercise: instead of integrating the full geodesic equations of the Schwarzschild metric, light propagation is modeled using an **eikonal approximation**, in which curved spacetime is replaced by a flat medium with a spatially varying refractive index that reproduces the leading-order bending of light near a compact mass. This lets the problem be posed and solved as a standard ODE initial-value problem, while still capturing the qualitative (and much of the quantitative) behavior of photon capture and lensing.

## Features

- Monte Carlo generation of uniformly distributed ray origins and disk emission points via inverse-transform sampling.
- Light-ray propagation under an eikonal / effective-refractive-index model of gravitational lensing.
- Adaptive ODE integration (`scipy.integrate.solve_ivp`) with event detection for event-horizon capture and domain escape.
- Construction of an arbitrarily inclined, geometrically thin accretion disk.
- 3D ray–disk intersection via `k`-d tree nearest-neighbor search.
- Image synthesis of the black hole silhouette, colored by disk intersection radius.
- A reusable `BlackHoleSimulation` class parametrized by ray count and disk inclination, enabling quick inclination sweeps (20°, 45°, 70° shown here).

## Physics Background

**Eikonal approximation to light bending.** In the geometric-optics limit, light rays in a medium of refractive index `n(r)` obey the same equations as light rays in a curved spacetime whose metric produces an equivalent bending. Near a point mass, this project uses:

```
n(r) = 1 / (1 − A/r),      r = √(x² + y²)
```

where `A` is the gravitational radius of the black hole (in geometrized units, `A = 2GM/c²`, i.e. the Schwarzschild radius). The index diverges at `r = A`, marking the horizon. Ray trajectories are then obtained by integrating the eikonal flow equations for the state vector `(x, y, vₓ, v_y)`, with the local ray curvature sourced by the gradient of `n(r)`.

*(Documentation to expand: an explicit derivation connecting this refractive-index formulation to the null-geodesic equation of the Schwarzschild metric, and a discussion of the approximation's regime of validity relative to full general-relativistic ray tracing, belongs here — see `paper/paper.md` §3.)*

**Accretion disk model.** The disk is treated as a geometrically thin, optically thick annulus (`R_in` to `R_out`) with photons/emission points sampled uniformly in area, then inclined by an angle `i` about a fixed axis via a rigid rotation. No relativistic Doppler beaming or gravitational redshift is currently modeled — intersection radius alone is used as a coloring proxy.

**Validation target (planned):** the photon-ring radius for a non-spinning point-mass lens is expected near `r ≈ 2.6 Rs` in the strong-lensing limit; comparing the simulated capture cross-section against this analytic benchmark is a natural correctness check (see Future Work).

## Numerical Methods

| Step | Method |
|---|---|
| Ray/disk point sampling | Inverse-transform sampling from uniform random variates |
| Light-ray integration | `solve_ivp` (adaptive RK45), `atol=rtol=1e-8`, `max_step=1.0` |
| Termination handling | Event functions for horizon capture and spatial-domain escape |
| Disk inclination | Rigid rotation via `scipy.spatial.transform.Rotation` (Euler angles) |
| Ray–disk intersection | `scipy.spatial.cKDTree` nearest-neighbor query against disk points |

## Repository Structure

```
blackhole-raytracing/
├── src/blackhole_rt/     # Reusable, importable simulation package
│   ├── sampling.py        # Uniform disk/annulus Monte Carlo sampling
│   ├── metrics.py         # Refractive index n(r) and its gradient
│   ├── integrator.py      # ODE right-hand side, event functions, shooting
│   ├── disk.py             # Accretion disk generation + inclination
│   ├── intersections.py   # k-d tree ray-disk intersection logic
│   ├── simulation.py      # BlackHoleSimulation orchestrator class
│   └── visualization.py   # Plotting (matplotlib + plotly)
├── notebooks/              # Narrative, explanatory notebook(s)
├── docs/                    # Future rendered documentation site
├── paper/                   # Short scientific report (paper.md, references.bib)
├── images/                  # Static figures for README/paper
├── animations/              # Inclination sweeps, ray-bending animations
├── results/                 # Saved simulation outputs (arrays, silhouette images)
└── tests/                   # Unit tests for sampling, metrics, integration
```

## Installation

```bash
git clone https://github.com/jmanuelagudelo/blackhole-raytracing.git
cd blackhole-raytracing
python -m venv .venv
source .venv/bin/activate      

venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                # installs src/blackhole_rt as an editable package
```

## Quick Start

```python
from blackhole_rt.simulation import BlackHoleSimulation

sim = BlackHoleSimulation(N_rays=10_000, inc_deg=45, A=10.0)
data_allrays, pos_disk = sim.run()
sim.show_blackhole()
```

## Usage Examples

**Reproduce the inclination sweep shown in `results/`:**

```python
from blackhole_rt.simulation import BlackHoleSimulation

for inc in (20, 45, 70):
    sim = BlackHoleSimulation(N_rays=10_000, inc_deg=inc, A=10.0)
    sim.run()
    sim.show_blackhole(save_path=f"results/silhouette_inc{inc}.png")
```

**Inspect a single ray's trajectory:**

```python
from blackhole_rt.integrator import shoot_single_ray

trajectory = shoot_single_ray(y0=35.0, A=10.0)
```

*(API above reflects the target post-refactor interface; see `src/blackhole_rt/` docstrings once modules are generated.)*

## Results

<p align="center">
  <img src="images/silhouette_inc20_placeholder.png" width="260">
  <img src="images/silhouette_inc45_placeholder.png" width="260">
  <img src="images/silhouette_inc70_placeholder.png" width="260">
</p>
<p align="center"><em>Simulated black hole silhouettes for accretion-disk inclinations of 20°, 45°, and 70° (N = 10,000 rays each). Placeholders — replace with regenerated figures.</em></p>

At the current fiducial parameters (`A = 10`, `R_in = 15`, `R_out = 50`), a substantial fraction of rays are captured by the horizon or intersect the disk within the integration domain; see `results/` for per-run hit statistics once logged.

## Future Work

- Derive and document the eikonal approximation's connection to the Schwarzschild null-geodesic equation explicitly.
- Validate the simulated photon-capture cross-section against the analytic photon-ring radius.
- Add relativistic Doppler beaming and gravitational redshift to the disk emission model.
- Vectorize or parallelize the ray-shooting loop (currently one `solve_ivp` call per ray).
- Extend to a Kerr (spinning) black hole metric.
- Produce inclination-sweep and ray-bending animations for `animations/`.
- Add unit tests validating sampling uniformity, refractive-index sign/divergence behavior, and event-triggered integration termination.

## References

- Event Horizon Telescope Collaboration, "First M87 Event Horizon Telescope Results," *ApJL*, 2019.
- Chandrasekhar, S., *The Mathematical Theory of Black Holes*, Oxford University Press, 1983.
- Documentation for `scipy.integrate.solve_ivp` and `scipy.spatial.cKDTree`, SciPy Project.

*(Full derivation references for the eikonal/refractive-index formulation of gravitational lensing to be added — see `paper/references.bib`.)*

## License

This project is released under the [MIT License](LICENSE).

## Citation

If you use this code or figures, please cite:

```bibtex
@misc{blackhole_raytracing,
  author = {J. Manuel Agudelo},
  title  = {Black Hole Ray Tracing: Monte Carlo Synthesis of a Gravitational Lensing Silhouette},
  year   = {2026},
  url    = {https://github.com/jmanuelagudelo/blackhole-raytracing}
}
```

## Acknowledgments

Developed for *Astrofísica Moderna*, Facultad de Ciencias Exactas y Naturales, Universidad de Antioquia (2025-2).