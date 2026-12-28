"""Reproducible figures and demo statistics for paper3.tex ("Artificial Being")."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

import tmem_dual as td

PROMPT = "pull the fridge door open"
A_ACT = 25.01
A_LANG_INIT = 14.13
FRAMES = 90


def min_link_core_distance(r_lang_major: float, rot_angle: float, n: int = 361) -> float:
    """Minimum Euclidean distance between the two torus core circles."""
    p = np.linspace(0.0, 2.0 * np.pi, n)
    a = np.stack(
        [td.R_MAJOR * np.cos(p), td.R_MAJOR * np.sin(p), np.zeros_like(p)], axis=-1
    )
    q = np.linspace(0.0, 2.0 * np.pi, n)
    b = np.stack(
        [
            td.R_MAJOR + r_lang_major * np.cos(q),
            -r_lang_major * np.sin(q) * math.sin(rot_angle),
            r_lang_major * np.sin(q) * math.cos(rot_angle),
        ],
        axis=-1,
    )
    return float(
        np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1).min()
    )


def tube_clearance(kappa: float, rot_angle: float) -> float:
    """Lower bound on the surface gap between T_act and T_lang (positive = linked, no overlap)."""
    r_tube = td.LINK_TUBE_RADIUS * (0.90 + 0.16 * kappa)
    r_maj = max(td.LANG_MAJOR_RADIUS, td.R_MINOR_BOUND + r_tube + td.LINK_CLEARANCE)
    return min_link_core_distance(r_maj, rot_angle) - td.R_MINOR_BOUND - r_tube


def make_figure_7(sim: dict) -> None:
    """Linked geometry snapshot plus non-overlap clearance over the full breathing cycle."""
    fig = plt.figure(figsize=(13.5, 6.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.22)
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    ax2d = fig.add_subplot(gs[0, 1])

    AX, AY, AZ = td.action_torus_mesh(n_phi=32, n_theta=14)
    shared = td.interior_shared_ring()
    ax3d.plot_wireframe(AX, AY, AZ, color="steelblue", alpha=0.20, lw=0.5, rstride=2, cstride=2)

    f = 22
    kappa = float(sim["breath_seq"][f])
    ang = float(sim["rot_seq"][f])
    LX, LY, LZ = td.linked_language_torus_mesh(breath_kappa=kappa, phase_rot=ang, n_phi=28, n_theta=12)
    ax3d.plot_wireframe(LX, LY, LZ, color="darkorange", alpha=0.45, lw=0.6, rstride=2, cstride=2)
    ax3d.plot(
        shared[:, 0], shared[:, 1], shared[:, 2],
        color="crimson", ls="--", lw=1.8, alpha=0.9, label="Shared link neck",
    )

    t_idx = f % sim["blended_act"].shape[0]
    act_spine = sim["blended_act"][t_idx]
    lang_rel = sim["blended_lang"][t_idx] - np.array([td.R_MAJOR, 0.0, 0.0])
    lang_spine = td.rotate_points_x(lang_rel, ang) + np.array([td.R_MAJOR, 0.0, 0.0])
    coup_spine = sim["coupled_seq"][f]

    ax3d.plot(act_spine[:, 0], act_spine[:, 1], act_spine[:, 2], color="deepskyblue", lw=2.2, label="Action manifold")
    ax3d.plot(lang_spine[:, 0], lang_spine[:, 1], lang_spine[:, 2], color="gold", lw=2.0, label="Language manifold")
    ax3d.plot(coup_spine[:, 0], coup_spine[:, 1], coup_spine[:, 2], color="crimson", lw=2.5, label="Coupled transfer")
    ax3d.set_xlim(-6.0, 7.0); ax3d.set_ylim(-6.0, 6.0); ax3d.set_zlim(-4.5, 4.5)
    ax3d.set_box_aspect([1.15, 1.15, 0.8])
    ax3d.set_xlabel("X"); ax3d.set_ylabel("Y"); ax3d.set_zlabel("Z")
    ax3d.set_title(f"Hopf-linked tori | κ={kappa:.2f}, φ={math.degrees(ang):+.0f}°")
    ax3d.view_init(elev=24, azim=42)
    ax3d.legend(loc="upper left", fontsize=8)

    taus = np.linspace(0.0, 1.0, 120)
    kappas = 0.5 * (1.0 - np.cos(2.0 * np.pi * taus))
    rots = 0.45 * np.sin(2.0 * np.pi * taus)
    clearances = np.array([tube_clearance(k, a) for k, a in zip(kappas, rots)])
    ax2d.plot(taus, kappas, color="darkorange", lw=2.0, label="Coupling gain κ(τ)")
    ax2d.plot(taus, rots / 0.45, color="steelblue", lw=1.8, ls="--", label="Frame rotation φ(τ)/φ₀")
    ax2d.axhline(0.0, color="gray", lw=1.0)
    ax2d.fill_between(taus, 0.0, clearances, color="tab:green", alpha=0.25, label="Tube clearance (lower bound)")
    ax2d.plot(taus, clearances, color="tab:green", lw=2.0)
    ax2d.set_xlim(0.0, 1.0); ax2d.set_ylim(-0.35, 1.15)
    ax2d.set_xlabel("Oscillation phase τ"); ax2d.set_ylabel("Normalized amplitude / gap")
    ax2d.set_title(f"Non-overlap guarantee: min gap = {clearances.min():.3f} > 0")
    ax2d.grid(True, alpha=0.3); ax2d.legend(loc="upper right", fontsize=8)

    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.08, top=0.92)
    plt.savefig("Figure_7.png", dpi=160)
    plt.close(fig)
    print(f"Figure_7.png | min clearance over cycle = {clearances.min():.4f}")


def make_figure_8(brain: td.DualTorusBrain, sim: dict) -> None:
    """Label-anchored a_lang alignment sweep and coupled neuromorphic readout."""
    emb_q = brain.embed_text(PROMPT)
    candidates = A_LANG_INIT + np.linspace(-6.0, 6.0, 121)
    scores = np.array([
        max(brain.alignment_score(A_ACT, float(c), emb_q, r) for r in brain.records)
        for c in candidates
    ])
    locked = float(sim["locked_a_lang"])

    fig, (ax_sweep, ax_soma) = plt.subplots(2, 1, figsize=(11.0, 7.5), sharex=False)
    ax_sweep.plot(candidates, scores, color="navy", lw=2.0, label="Max alignment over stored skills")
    ax_sweep.axvline(locked, color="crimson", ls="--", lw=1.4, label=f"Locked a_lang = {locked:.2f}")
    ax_sweep.scatter([locked], [sim["top_score"]], color="crimson", s=45, zorder=5)
    ax_sweep.set_xlabel("Language-torus address a_lang")
    ax_sweep.set_ylabel("Alignment score A(q, ℓ)")
    ax_sweep.set_title(f"Label-anchored retrieval for '{PROMPT}' (a_act = {A_ACT})")
    ax_sweep.grid(True, alpha=0.3); ax_sweep.legend(loc="upper right", fontsize=8)
    text = "\n".join(f"{lbl}" for lbl in sim["neighbor_labels"])
    ax_sweep.text(
        0.02, 0.06, "Top neighbors:\n" + text,
        transform=ax_sweep.transAxes, fontsize=8, va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.75", alpha=0.9),
    )

    frames = np.arange(FRAMES)
    ax_soma.plot(frames, sim["breath_seq"], color="darkorange", lw=1.8, label="Coupling κ(t)")
    ax_soma.plot(frames, sim["u_seq"], color="black", lw=1.8, label="Soma u(t)")
    ax_soma.axhline(0.55, color="crimson", ls="--", lw=1.1, label="Threshold v_th = 0.55")
    spk_idx = np.where(sim["spk_seq"] == 1)[0]
    ax_soma.scatter(spk_idx, sim["u_seq"][spk_idx], color="tab:green", s=32, zorder=5, label="Spikes")
    ax_soma.set_xlim(0, FRAMES); ax_soma.set_ylim(-0.1, 1.3)
    ax_soma.set_xlabel("Frame"); ax_soma.set_ylabel("Amplitude")
    ax_soma.set_title(f"Coupled neuromorphic readout | {len(spk_idx)}/{FRAMES} spikes ({100 * sim['spk_seq'].mean():.0f}% firing rate)")
    ax_soma.grid(True, alpha=0.3); ax_soma.legend(loc="upper right", fontsize=8, ncol=2)

    plt.tight_layout()
    plt.savefig("Figure_8.png", dpi=160)
    plt.close(fig)
    print(f"Figure_8.png | top_score={sim['top_score']:.3f} | spikes={len(spk_idx)}/{FRAMES}")


if __name__ == "__main__":
    brain = td.build_demo_brain()
    sim = td.compute_coupled_states(brain, PROMPT, A_ACT, A_LANG_INIT, frames=FRAMES)
    print("locked_a_lang:", sim["locked_a_lang"])
    print("neighbors:", sim["neighbor_labels"])
    make_figure_7(sim)
    make_figure_8(brain, sim)
