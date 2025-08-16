#!/usr/bin/env python3
"""
Phase‑diagram sweep for the swarm_osc_ai_jax model.

* c₁, c₂ are scanned from 0 to 2π in 0.5‑rad increments (13 × 13 grid).
* For each parameter pair a simulation is executed with GPU‑accelerated JAX.
* Observable time‑series & quick‑look graphics / movies are stored per run.

The **animation** now replicates *swarm_ai_jax.mp4*: 2‑D positions in the
periodic box coloured by phase (HSV), black background.

Usage (example):
    python phase_diagram.py --out runs --steps 4000 --dt 0.01

Directory structure created (default --out=runs):
    runs/
      c1_0.00_c2_0.00/
        trajectory.npy              # raw trajectory (steps × N × 3)
        order_param.npy             # R(t)
        free_energy_particles.npy   # Fᵢ(t)
        free_energy_total.npy       # F_total(t)
        omega.npy                   # ωᵢ(t)
        order_param.png             # plot of R(t)
        free_energy_total.png       # plot of F_total(t)
        animation.mp4               # scatter movie like swarm_ai_jax.mp4
      c1_0.00_c2_0.50/ …
"""

from __future__ import annotations

import os
import argparse
import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import imageio.v2 as imageio
from io import BytesIO
from tqdm import tqdm

import swarm_osc_ai_jax as model  # ensure this module is discoverable

# ────────────────────────────────────────────────────────────────────────────────
# Parameter grid helper
# ────────────────────────────────────────────────────────────────────────────────

def param_grid(start: float = 0.0, stop: float = 2 * np.pi, step: float = 0.5):
    """Return list of (c1, c2) tuples covering square [start, stop]^2 inclusive."""
    c_vals = np.arange(start, stop + 1e-9, step)
    return [(float(c1), float(c2)) for c1 in c_vals for c2 in c_vals]

# ────────────────────────────────────────────────────────────────────────────────
# Simulation helper (no JIT wrapper to avoid recompilation storm)
# ────────────────────────────────────────────────────────────────────────────────

def run_sim(c1: float, c2: float, params: dict, steps: int):
    """Return trajectory array with shape (steps, N, 3)."""
    sim_params = params.copy()
    sim_params["c1"] = c1
    sim_params["c2"] = c2
    return model.simulate(sim_params, steps=steps)

# ────────────────────────────────────────────────────────────────────────────────
# Utility functions
# ────────────────────────────────────────────────────────────────────────────────

def free_energy(omega_dot: jnp.ndarray, omega0: float, precision: float = 1.0):
    return 0.5 * precision * jnp.square(omega_dot - omega0)


def order_parameter(phases: jnp.ndarray):
    return jnp.abs(jnp.mean(jnp.exp(1j * phases), axis=-1))

# ────────────────────────────────────────────────────────────────────────────────
# Main driver
# ────────────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs", help="Output base directory")
    parser.add_argument("--steps", type=int, default=4000, help="# integration steps")
    parser.add_argument("--dt", type=float, default=0.01, help="timestep size")
    parser.add_argument("--save-every", type=int, default=10,
                        help="Step interval between animation frames")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # Base parameters
    base_params = model.default_params()
    base_params["dt"] = args.dt

    grid = param_grid()
    total = len(grid)

    for idx, (c1, c2) in enumerate(grid, 1):
        tag = f"c1_{c1:.2f}_c2_{c2:.2f}"
        run_dir = os.path.join(args.out, tag)
        if os.path.exists(os.path.join(run_dir, "trajectory.npy")):
            print(f"[skip] {tag} already done")
            continue

        os.makedirs(run_dir, exist_ok=True)
        print(f"[{idx}/{total}] running {tag}")

        # ── simulate ────────────────────────────────────────────────────────────
        traj = run_sim(c1, c2, base_params, args.steps)

        # ── observables ─────────────────────────────────────────────────────────
        phases = traj[..., 2]  # φ index
        omega = jnp.diff(phases, axis=0, prepend=phases[:1]) / args.dt
        R = order_parameter(phases)
        F_i = free_energy(omega, base_params["omega0"], precision=base_params.get("Pi_omega", 1.0))
        F_total = jnp.sum(F_i, axis=-1)

        # ── save numpy arrays ───────────────────────────────────────────────────
        np.save(os.path.join(run_dir, "trajectory.npy"), np.array(traj, copy=False))
        np.save(os.path.join(run_dir, "order_param.npy"), np.array(R, copy=False))
        np.save(os.path.join(run_dir, "free_energy_particles.npy"), np.array(F_i, copy=False))
        np.save(os.path.join(run_dir, "free_energy_total.npy"), np.array(F_total, copy=False))
        np.save(os.path.join(run_dir, "omega.npy"), np.array(omega, copy=False))

        # ── quick plots ─────────────────────────────────────────────────────────
        def _quick_plot(y, ylabel, path):
            plt.figure()
            plt.plot(y)
            plt.xlabel("step")
            plt.ylabel(ylabel)
            plt.tight_layout()
            plt.savefig(path, dpi=160)
            plt.close()

        _quick_plot(R, "R", os.path.join(run_dir, "order_param.png"))
        _quick_plot(F_total, "F_total", os.path.join(run_dir, "free_energy_total.png"))

        # ── animation matching swarm_ai_jax.mp4 ────────────────────────────────
        L = base_params.get("L", 10.0)
        frames = []
        for t in range(0, args.steps, args.save_every):
            fig, ax = plt.subplots(figsize=(4, 4))
            x = traj[t, :, 0]
            y = traj[t, :, 1]
            c = (phases[t] % (2 * np.pi))
            sc = ax.scatter(x, y, c=c, cmap="hsv", s=15, vmin=0, vmax=2 * np.pi)
            ax.set(xlim=(0, L), ylim=(0, L), aspect="equal", xticks=[], yticks=[])
            fig.patch.set_facecolor("black"); ax.set_facecolor("black")
            ax.text(0.03, 0.93, f"step {t}", transform=ax.transAxes, color="w", fontsize=8)

            buf = BytesIO()
            fig.savefig(buf, format="png", dpi=120)
            plt.close(fig)
            buf.seek(0)
            frames.append(imageio.imread(buf))
            buf.close()

        fps = int(1.0 / (args.dt * args.save_every))
        imageio.mimwrite(os.path.join(run_dir, "animation.mp4"), frames,
                         fps=fps, macro_block_size=None)

        print(f"    finished → {run_dir}")


if __name__ == "__main__":
    main()
