# Active-Inference Swarm Oscillator (JAX)

JAX-accelerated implementation of an Active-Inference-style swarm oscillator (Tanaka–Iwasa reduced equations), with a simple animation demo and a parameter-sweep (phase diagram) helper script.

- `swarm_osc_ai_jax.py`: Single-run simulation with Matplotlib animation. JIT-compiled with JAX for CPU/GPU/TPU.
- `phase_diagram.py`: Batch runs over a (c1, c2) grid and saves time-series/plots/movies per run.

Note: The current `phase_diagram.py` expects a functional API from `swarm_osc_ai_jax.py` (`default_params()` and a `simulate(...)` that returns a trajectory array). The provided `swarm_osc_ai_jax.py` exposes a CLI-oriented `simulate(args)` that renders an animation and does not return a trajectory. See “Known gaps” below.

## Quick start

- Python: 3.9–3.11 recommended
- OS: macOS (works on Linux/Windows as well)

```bash
# 1) (Recommended) create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # zsh / bash

# 2) Install dependencies (CPU-only JAX by default)
pip install -U pip
pip install -r requirement.txt

# Optional: if you want to save MP4 animations, install ffmpeg
# macOS (Homebrew):
brew install ffmpeg
```

If you have a CUDA GPU and want GPU acceleration, follow the official JAX wheels guide and install a matching `jaxlib` (see below).

## Run the single simulation + animation

```bash
# Example run (shows animation window unless --save is given)
python swarm_osc_ai_jax.py --N 150 --steps 6000 \
  --omega0 0.8 --Pi_omega 2.0 --alpha 1.57 --kappa 0.12 \
  --c1 0.0 --c2 1.4 --c3 0.8 --L 10

# Save an MP4 instead of showing a window (requires ffmpeg available to Matplotlib)
python swarm_osc_ai_jax.py --save
```

Tips:
- Use `--seed` for reproducible initial conditions.
- Colors are the oscillator phase (HSV colormap). Positions wrap in a periodic box of size `L`.

## Run the phase diagram sweep (experimental)

```bash
# Will create an output directory (default: runs/) with per-run arrays/plots/movies
python phase_diagram.py --out runs --steps 4000 --dt 0.01 --save-every 10
```

Outputs per (c1, c2) pair (example directory `runs/c1_0.00_c2_0.00/`):
- `trajectory.npy`           — raw trajectory (steps × N × 3: x, y, phi)
- `order_param.npy`          — Kuramoto order parameter R(t)
- `free_energy_particles.npy`— per-particle free energy F_i(t)
- `free_energy_total.npy`    — total free energy F_total(t)
- `omega.npy`                — instantaneous phase velocities ω_i(t)
- `order_param.png`, `free_energy_total.png`
- `animation.mp4`            — quick-look scatter movie

## Known gaps / compatibility notes

- API mismatch: `phase_diagram.py` currently imports `swarm_osc_ai_jax` as a module and expects:
  - `default_params()` → returns a dict of default parameters
  - `simulate(params_dict, steps=...)` → runs without plotting and returns a trajectory array with shape `(steps, N, 3)`
  
  The present `swarm_osc_ai_jax.py` exposes a CLI function `simulate(args)` that renders an animation and returns nothing. Running `phase_diagram.py` as-is will therefore fail. Two paths forward:
  1) Refactor/add thin wrappers in `swarm_osc_ai_jax.py` to provide the functional API (recommended for batch usage).
  2) Modify `phase_diagram.py` to call `swarm_osc_ai_jax.py` as a subprocess, or adapt it to the current API.

- MP4 saving:
  - `swarm_osc_ai_jax.py` uses Matplotlib’s animation writer, which relies on a system `ffmpeg`. Install it (e.g., `brew install ffmpeg` on macOS) or omit `--save` to just display the animation.
  - `phase_diagram.py` uses `imageio` and can leverage `imageio-ffmpeg` (included in requirements). If you still see issues, installing system `ffmpeg` usually resolves them.

- Hardware acceleration:
  - The provided `requirement.txt` installs CPU wheels for JAX by default. For NVIDIA GPUs, install a matching CUDA wheel per JAX docs.

## Installing JAX (GPU optional)

- CPU-only (already covered by `requirement.txt`):
  ```bash
  pip install "jax[cpu]"
  ```
- NVIDIA CUDA (example; pick versions that match your system):
  ```bash
  pip install --upgrade jax jaxlib==0.4.28+cuda12.cudnn89 -f \
    https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
  ```
  See: https://github.com/google/jax#installation

## Project structure

```
.
├── swarm_osc_ai_jax.py   # JAX-based single-run simulation + animation (CLI)
├── phase_diagram.py      # Experimental parameter sweep (expects different API)
├── requirement.txt       # Python dependencies
└── readme.md             # This document
```

## Troubleshooting

- "No module named jax": Ensure the virtual environment is active and `pip install -r requirement.txt` succeeded.
- Animation save fails (writer not found): Install `ffmpeg` (system) or ensure it’s on PATH.
- `phase_diagram.py` import/attribute errors: See “Known gaps” above; the two scripts are slightly out of sync regarding the simulation API.

## License

If you plan to publish, pick a license (e.g., MIT) and add a `LICENSE` file.
