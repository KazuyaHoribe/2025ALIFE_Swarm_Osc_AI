#!/usr/bin/env python3
"""
swarm_osc_ai_jax.py
-------------------
Active‑Inference‑style Swarm Oscillator (Tanaka‑Iwasa reduced equations)
JAX‑accelerated implementation (CPU / GPU / TPU) preserving all equations of
swarm_osc_ai.py provided by the user.

Key points
~~~~~~~~~~
* Vectorised with **jax.numpy** and JIT‑compiled (`@jax.jit`) for high‑speed
  execution on any backend supported by JAX.
* Physics / maths are **unchanged** from the original NumPy version.
* Matplotlib animation is retained – data are copied back to NumPy only for
  drawing, so compute‑intensive parts stay on the device.

Run example
-----------
    python swarm_osc_ai_jax.py --N 150 --steps 6000 \
        --omega0 0.8 --Pi_omega 2.0 --alpha 1.57 --kappa 0.12 \
        --c1 0.0 --c2 1.4 --c3 0.8 --L 10 --save

Install JAX (choose the wheel matching your hardware):
    # CPU‑only
    pip install --upgrade "jax[cpu]"
    # CUDA 12 example (GPU)
    pip install --upgrade jax jaxlib==0.4.28+cuda12.cudnn89 -f \
        https://storage.googleapis.com/jax-releases/jax_cuda_releases.html

"""
from __future__ import annotations
import argparse
from flax import struct
import functools
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ────────────────────────────────────────────────────────────────────────────────
# Argument parser
# ────────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, default=120, help="number of particles")
    p.add_argument("--steps", type=int, default=4000, help="simulation steps")
    p.add_argument("--dt", type=float, default=0.02, help="Euler step size")
    # Interaction parameters
    p.add_argument("--alpha", type=float, default=np.pi/2,
                   help="phase–distance coupling (rad per unit dist)")
    p.add_argument("--kappa", type=float, default=1.0,
                   help="interaction range decay κ")
    p.add_argument("--c1", type=float, default=0.0,
                   help="phase bias in dφ equation")
    p.add_argument("--c2", type=float, default=1.4,
                   help="bias in motion sine term")
    p.add_argument("--c3", type=float, default=0.8,
                   help="speed scaling of position update")
    # Active‑Inference parameters
    p.add_argument("--omega0", type=float, default=1.5,
                   help="phase‑velocity prior Ω₀")
    p.add_argument("--Pi_omega", type=float, default=2.5,
                   help="precision (gain) for phase prior error minimisation")
    # Domain size (periodic box)
    p.add_argument("--L", type=float, default=10.0, help="box size")
    # Miscellaneous
    p.add_argument("--seed", type=int, default=None, help="rng seed")
    p.add_argument("--save", action="store_true", help="save mp4 animation")
    return p.parse_args()

# ────────────────────────────────────────────────────────────────────────────────
# Parameters as a JAX‑compatible dataclass
# ────────────────────────────────────────────────────────────────────────────────

@struct.dataclass
class Params:
    alpha: float
    kappa: float
    c1: float
    c2: float
    c3: float
    omega0: float
    Pi_omega: float
    dt: float
    L: float

# ────────────────────────────────────────────────────────────────────────────────
# Utility for torus geometry (periodic BC)
# ────────────────────────────────────────────────────────────────────────────────

def minimum_image(d: jnp.ndarray, L: float) -> jnp.ndarray:
    """Apply minimum‑image convention to displacement vectors d."""
    return d - L * jnp.round(d / L)

# ────────────────────────────────────────────────────────────────────────────────
# Core dynamics (vectorised)
# ────────────────────────────────────────────────────────────────────────────────

@functools.partial(jax.jit)
def interaction_terms(state: tuple[jnp.ndarray, jnp.ndarray], params: Params):
    """Compute coupling matrices and unit vectors under periodic BC."""
    r, phi = state
    N = r.shape[0]
    L = params.L

    diff = r[:, None, :] - r[None, :, :]                # shape (N,N,2)
    diff = minimum_image(diff, L)
    dist = jnp.linalg.norm(diff, axis=-1) + jnp.eye(N)   # +eye avoids 0 div
    uvec = diff / dist[..., None]
    kernel = jnp.exp(-params.kappa * dist)

    psi_phase = phi[:, None] - phi[None, :] + params.alpha * dist - params.c1
    psi_move  = phi[:, None] - phi[None, :] + params.alpha * dist - params.c2

    S_phase = kernel * jnp.sin(psi_phase)
    S_move  = kernel * jnp.sin(psi_move)
    return S_phase, S_move, uvec

@functools.partial(jax.jit)
def step(state: tuple[jnp.ndarray, jnp.ndarray], params: Params):
    """One Euler step with Active‑Inference phase prior."""
    r, phi = state

    S_phase, S_move, uvec = interaction_terms(state, params)

    coupling = jnp.sum(S_phase, axis=1)
    # ε_ω = (dφ − Ω₀); approximate dφ with coupling term (as in original code)
    dphi = params.omega0 + coupling - params.Pi_omega * coupling

    dr = params.c3 * jnp.sum(uvec * S_move[..., None], axis=1)

    phi_new = (phi + params.dt * dphi) % (2 * jnp.pi)
    r_new = (r + params.dt * dr) % params.L
    return (r_new, phi_new)

# ────────────────────────────────────────────────────────────────────────────────
# Simulation & animation
# ────────────────────────────────────────────────────────────────────────────────

def simulate(args):
    # RNG initialisation (NumPy → convert to JAX array for ease of seeding)
    rng = np.random.default_rng(args.seed)
    r0 = rng.uniform(0, args.L, size=(args.N, 2)).astype(np.float32)
    phi0 = rng.uniform(0, 2 * np.pi, size=args.N).astype(np.float32)
    state = (jnp.asarray(r0), jnp.asarray(phi0))

    # Pack parameters into a dataclass (pytree, so JIT friendly)
    params = Params(alpha=args.alpha, kappa=args.kappa,
                    c1=args.c1,      c2=args.c2, c3=args.c3,
                    omega0=args.omega0, Pi_omega=args.Pi_omega,
                    dt=args.dt, L=args.L)

    # Prepare matplotlib animation
    fig, ax = plt.subplots(figsize=(6, 6))
    scat = ax.scatter(r0[:, 0], r0[:, 1], c=phi0,
                      cmap='hsv', s=15, vmin=0, vmax=2 * np.pi)
    ax.set(xlim=(0, args.L), ylim=(0, args.L), aspect='equal', xticks=[], yticks=[])
    
    # パラメータ情報をタイトルに表示
    title = f"N={args.N}, α={args.alpha:.2f}, κ={args.kappa:.2f}\n" \
            f"c₁={args.c1:.2f}, c₂={args.c2:.2f}, c₃={args.c3:.2f}\n" \
            f"Ω₀={args.omega0:.2f}, Π_ω={args.Pi_omega:.2f}"
    fig.suptitle(title, color='w', fontsize=9)
    
    txt = ax.text(0.02, 0.95, '', transform=ax.transAxes, color='w')
    fig.patch.set_facecolor('black'); ax.set_facecolor('black')

    # Compile step once (reduces Python overhead during animation)
    step_compiled = functools.partial(step, params=params)

    def update(frame):
        nonlocal state
        # Do 4 sub‑steps per animation frame (as in original)
        for _ in range(4):
            state = step_compiled(state)
        r_draw, phi_draw = map(np.asarray, state)  # transfer to host for plotting
        scat.set_offsets(r_draw)
        scat.set_array(phi_draw % (2 * np.pi))
        txt.set_text(f"step {frame * 4}")
        return scat, txt

    ani = FuncAnimation(fig, update, frames=args.steps // 4,
                        interval=30, blit=True)
    if args.save:
        # ファイル名にパラメータ情報を含める
        filename = f"swarm_ai_N{args.N}_a{args.alpha:.2f}_k{args.kappa:.2f}_c1{args.c1:.2f}_c2{args.c2:.2f}_c3{args.c3:.2f}_o{args.omega0:.2f}_pi{args.Pi_omega:.2f}.mp4"
        ani.save(filename, fps=30, bitrate=1800)
        print(f"Animation saved as {filename}")
    else:
        plt.show()
# ────────────────────────────────────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    args = parse_args()
    simulate(args)
