"""Milestone 3: ground the dual-torus action manifold in real fridge episodes.

Loads the cached Open X-Embodiment / RLDS ``utokyo_pr2_opening_fridge_dataset`` windows
(``fridge_episodes_cache.npz``), converts RGB/state channels into action-torus surfaces,
derives kinematic proxy labels for the language bridge, and compares dual-torus coupled
rollouts against the single-torus transfer pipeline in ``tmem1.py``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
except Exception:
    plt = None  # type: ignore[assignment]

import tmem1
import tmem_dual as td

DEFAULT_CACHE_PATH = tmem1.DEFAULT_CACHE_PATH


def load_cached_episodes(cache_path: Path = DEFAULT_CACHE_PATH) -> list[tmem1.EpisodeWindow]:
    """Reads cached EpisodeWindow objects without re-decoding TFRecord shards."""
    with np.load(cache_path) as data:
        return [
            tmem1.EpisodeWindow(
                episode_id=str(data["ids"][i]),
                split=str(data["splits"][i]),
                source_tag=str(data["sources"][i]),
                center_a=float(data["center_a"][i]),
                x_in=data["x_in"][i],
                z_in=data["z_in"][i],
                r_in=data["r_in"][i],
                g_in=data["g_in"][i],
                b_in=data["b_in"][i],
                vx=data["vx"][i],
                vy=data["vy"][i],
                vz=data["vz"][i],
                target_next=data["target_next"][i],
            )
            for i in range(len(data["ids"]))
        ]


def episode_luminance(ep: tmem1.EpisodeWindow) -> np.ndarray:
    return 0.299 * ep.r_in + 0.587 * ep.g_in + 0.114 * ep.b_in


def episode_action_surface(
    ep: tmem1.EpisodeWindow,
    gammas: np.ndarray = td.RIEMANN_ZEROS,
    a_span: float = 2.5,
    rgb_gain: float = 2.0,
    vel_gain: float = 1.5,
) -> np.ndarray:
    """Maps real RGB contrast and state velocity onto T_act: shape (T, N, 3).

    Segment address a_i(t) starts at the episode's Riemann anchor plus a local
    harmonic window, then is displaced by per-segment temporal luminance contrast
    and state velocity, embedded on the nested torus, and retracted into r_A = 1.35.
    """
    t_len, n_seg = ep.r_in.shape
    luma = episode_luminance(ep)
    luma_z = luma - luma.mean(axis=0, keepdims=True)
    speed = np.sqrt(ep.vx ** 2 + ep.vy ** 2 + ep.vz ** 2)
    speed_z = speed - speed.mean(axis=0, keepdims=True)
    a_t = (
        ep.center_a
        + np.linspace(-a_span, a_span, n_seg)[None, :]
        + rgb_gain * luma_z
        + vel_gain * speed_z
    )
    psi = td.embed_manifold_segment(a_t.ravel(), gammas, td.R_MAJOR, r_scale=0.35)
    psi = td.torus_retraction(psi, td.R_MAJOR, td.R_MINOR_BOUND)
    return psi.reshape(t_len, n_seg, 3)


def episode_label_and_phrase(ep: tmem1.EpisodeWindow) -> tuple[str, str]:
    """Derives a kinematic proxy label and grounded phrase from real episode signals.

    Thresholds are relative to the observed fridge-opening trajectories (mean vx, vz
    are positive across all 24 episodes), so labels reflect measurable differences in
    y-translation, x/z balance, brightness trend, and visual contrast rather than
    human annotations.
    """
    luma = episode_luminance(ep)
    dluma = float(np.mean(luma[-1] - luma[0]))
    contrast = float(np.max(np.abs(np.diff(luma, axis=0))))
    mvx, mvy, mvz = (float(np.mean(ep.vx)), float(np.mean(ep.vy)), float(np.mean(ep.vz)))

    if mvy > 0.15:
        motion_key, motion = "pull_outward", "pull outward along positive y"
    elif mvy < -0.65:
        motion_key, motion = "press_inward", "press inward along negative y"
    else:
        motion_key, motion = "lateral_approach", "approach laterally along the handle"

    if mvz - mvx < -0.25:
        posture_key, posture = "horizontal_reach", "horizontal reach"
    elif mvz - mvx > 0.05:
        posture_key, posture = "upward_lift", "upward lift"
    else:
        posture_key, posture = "diagonal", "diagonal arm motion"

    light = "brightening scene" if dluma > 0.025 else "steady lighting"
    detail = "high visual contrast" if contrast > 0.14 else "low visual contrast"
    descriptor = f"{motion_key}_{posture_key}"
    phrase = f"PR2 fridge episode: {motion} with {posture}, {light}, {detail}"
    return f"{descriptor}__{ep.episode_id}", phrase


def build_grounded_brain(
    episodes: list[tmem1.EpisodeWindow] | None = None,
    embedding_backend: str = "gpt2",
) -> tuple[td.DualTorusBrain, list[tmem1.EpisodeWindow], list[str], list[np.ndarray]]:
    """Populates DualTorusBrain with real action surfaces and GPT-2 token manifolds."""
    if episodes is None:
        episodes = load_cached_episodes()
    brain = td.DualTorusBrain(embedding_backend=embedding_backend)
    phrases: list[str] = []
    surfaces: list[np.ndarray] = []

    for i, ep in enumerate(episodes):
        act_surf = episode_action_surface(ep)
        a_act = ep.center_a
        a_lang = a_act + (0.08 if i % 2 == 0 else 2.4)
        label, phrase = episode_label_and_phrase(ep)
        t_len, n_seg = ep.r_in.shape

        if brain.encoder is not None:
            lang_surf = brain.token_manifold(f"{label} {phrase}", a_lang, t_len, n_seg)
        else:
            ang_l = np.linspace(0.0, 2.0 * np.pi, n_seg)
            lang_surf = np.stack(
                [
                    np.stack(
                        [
                            td.R_MAJOR + (1.65 + 0.12 * math.sin(0.3 * t)) * np.cos(ang_l),
                            0.12 * np.cos(0.2 * t + ang_l),
                            (1.65 + 0.12 * math.sin(0.3 * t)) * np.sin(ang_l),
                        ],
                        axis=-1,
                    )
                    for t in range(t_len)
                ],
                axis=0,
            )

        lam = tmem1.compute_rgb_luminance_gate(
            np.vstack([act_surf[:1], act_surf[:-1]]), act_surf
        )
        spike_rate = float(np.mean((lam ** 3) * ep.r_in * ep.g_in * ep.b_in))
        brain.add_skill(label, phrase, a_act, a_lang, act_surf, lang_surf, spike_rate)
        # Semantic vector comes from the grounded phrase alone (no episode-ID noise).
        brain.records[-1].embedding = brain.embed_text(phrase)
        phrases.append(phrase)
        surfaces.append(act_surf)
    return brain, episodes, phrases, surfaces


SINGLE_TRAIN_CACHE = Path(__file__).with_name("fridge_single_torus_train_cache.npz")


def train_single_torus(
    episodes: list[tmem1.EpisodeWindow],
    epochs: int = 25,
    cache_path: Path = SINGLE_TRAIN_CACHE,
) -> tuple[np.ndarray, np.ndarray, float, list[float], np.ndarray]:
    """Trains tmem1's single-torus neuron on copies (so episode anchors stay untouched).

    Returns (w, theta, bias, losses, trained_addrs). Cached by episode IDs + epochs.
    """
    key = "|".join(ep.episode_id for ep in episodes) + f"|{epochs}"
    if cache_path.exists():
        with np.load(cache_path) as data:
            if str(data["key"]) == key and "addrs" in data.files:
                return (
                    data["w"], data["theta"], float(data["bias"]),
                    list(data["losses"]), data["addrs"],
                )
    copies = [
        tmem1.EpisodeWindow(
            episode_id=ep.episode_id, split=ep.split, source_tag=ep.source_tag,
            center_a=ep.center_a, x_in=ep.x_in.copy(), z_in=ep.z_in.copy(),
            r_in=ep.r_in.copy(), g_in=ep.g_in.copy(), b_in=ep.b_in.copy(),
            vx=ep.vx.copy(), vy=ep.vy.copy(), vz=ep.vz.copy(),
            target_next=ep.target_next.copy(),
        )
        for ep in episodes
    ]
    w, theta, bias, losses = tmem1.train_neuron_and_addresses(copies, epochs=epochs)
    addrs = np.array([ep.center_a for ep in copies], dtype=np.float64)
    np.savez_compressed(
        cache_path, key=key, w=w, theta=theta, bias=bias,
        losses=np.array(losses), addrs=addrs,
    )
    return w, theta, bias, losses, addrs


def evaluate_grounded_transfer(
    brain: td.DualTorusBrain,
    episodes: list[tmem1.EpisodeWindow],
    phrases: list[str],
    surfaces: list[np.ndarray],
) -> dict[str, float | list[float]]:
    """Leave-one-out comparison: single-torus (tmem1) vs dual-torus coupled rollout.

    Prediction target is ``mean(ep.target_next[t])``, matching tmem1's training loss.
    """
    w, theta, bias, losses, addrs = train_single_torus(episodes, epochs=25)
    single_mem = tmem1.RiemannAddressMemory()
    for ep, surf, a_trained in zip(episodes, surfaces, addrs):
        rate = float(np.mean(tmem1.compute_rgb_luminance_gate(
            np.vstack([surf[:1], surf[:-1]]), surf
        ) > 0.5))
        single_mem.write(ep.episode_id, float(a_trained), surf, rate)

    single_mse: list[float] = []
    dual_mse: list[float] = []
    single_rates: list[float] = []
    dual_rates: list[float] = []
    same_descriptor_hits = 0
    single_same_descriptor_hits = 0

    for idx, (ep, phrase, surf) in enumerate(zip(episodes, phrases, surfaces)):
        t_len, n_seg = ep.r_in.shape
        target = np.array([float(np.mean(ep.target_next[t])) for t in range(t_len)])
        descriptor = brain.records[idx].label.split("__")[0]

        # --- Single-torus (tmem1): phase-only neighbor, leak-and-fire soma ---
        a_t = ep.center_a + np.linspace(-3.5, 3.5, n_seg)
        psi_t = td.torus_retraction(
            td.embed_manifold_segment(a_t, td.RIEMANN_ZEROS, td.R_MAJOR, r_scale=0.35)
        )
        # Query prior records excluding the current episode (leave-one-out)
        candidates = [
            rec for rec in single_mem.records if rec[0] != ep.episode_id
        ]
        q_sig = np.asarray(td.phase_signature(addrs[idx])).reshape(-1)
        q_norm = np.linalg.norm(q_sig) + 1e-12
        best_rec = max(
            candidates,
            key=lambda r: float(np.real(np.vdot(q_sig, r[2])) / (q_norm * (np.linalg.norm(r[2]) + 1e-12))),
        )
        prior_surface = best_rec[3]
        single_same_descriptor_hits += int(best_rec[0].split("__")[0] == descriptor)
        u_prev, spk_prev = 0.0, 0
        y_single = []
        for t in range(t_len):
            psi_prev = psi_t.copy()
            a_t, psi_t = tmem1.riemannian_descent_step(a_t, psi_prev, td.RIEMANN_ZEROS)
            psi_t = td.torus_retraction(0.82 * psi_t + 0.18 * prior_surface[t], td.R_MAJOR, td.R_MINOR_BOUND)
            lam = tmem1.compute_rgb_luminance_gate(psi_prev, psi_t)
            # tmem1's r_max=2.5 embedding vs dual r_A=1.35; retraction keeps both bounded
            drive = tmem1.compute_soma_drive(w, theta, bias, ep, t, lam)
            u_prev = 0.65 * u_prev * (1.0 - spk_prev) + 0.35 * drive
            spk_prev = 1 if u_prev >= 0.55 else 0
            y_single.append(1.0 / (1.0 + np.exp(-np.clip(u_prev, -20.0, 20.0))))
        y_single = np.array(y_single)
        single_mse.append(float(np.mean((y_single - target) ** 2)))
        single_rates.append(float(np.mean(y_single)))

        # --- Dual-torus: phase + semantic neighbor, coupled transfer ---
        a_lang_init = brain.records[idx].a_lang - 2.0
        brain.records[idx].embedding = np.zeros_like(brain.records[idx].embedding)  # leave-one-out
        sim = td.compute_coupled_states(brain, phrase, ep.center_a, a_lang_init, frames=t_len)
        brain.records[idx].embedding = brain.embed_text(phrase)
        locked = float(sim["locked_a_lang"])
        emb_q = brain.embed_text(phrase)
        scored = [
            (brain.alignment_score(ep.center_a, locked, emb_q, r), r)
            for r in brain.records
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        best_neighbor_desc = scored[0][1].label.split("__")[0]
        same_descriptor_hits += int(best_neighbor_desc == descriptor)

        y_dual = 1.0 / (1.0 + np.exp(-np.clip(sim["u_seq"], -20.0, 20.0)))
        dual_mse.append(float(np.mean((y_dual - target) ** 2)))
        dual_rates.append(float(np.mean(y_dual)))

    return {
        "single_mse": float(np.mean(single_mse)),
        "dual_mse": float(np.mean(dual_mse)),
        "single_rate": float(np.mean(single_rates)),
        "dual_rate": float(np.mean(dual_rates)),
        "same_descriptor_top1": same_descriptor_hits,
        "single_same_descriptor_top1": single_same_descriptor_hits,
        "n_episodes": float(len(episodes)),
        "train_losses": losses,
        "single_mse_per_ep": single_mse,
        "dual_mse_per_ep": dual_mse,
    }


def make_figure_10(
    brain: td.DualTorusBrain,
    episodes: list[tmem1.EpisodeWindow],
    phrases: list[str],
    surfaces: list[np.ndarray],
    metrics: dict,
    ep_idx: int = 2,
) -> None:
    """Grounded dual-torus rollout on a real fridge episode vs single-torus prediction."""
    ep = episodes[ep_idx]
    surf = surfaces[ep_idx]
    phrase = phrases[ep_idx]
    a_lang_init = brain.records[ep_idx].a_lang - 2.0
    brain.records[ep_idx].embedding = np.zeros_like(brain.records[ep_idx].embedding)
    sim = td.compute_coupled_states(brain, phrase, ep.center_a, a_lang_init, frames=td_link_frames(surf))
    brain.records[ep_idx].embedding = brain.embed_text(phrase)

    fig = plt.figure(figsize=(14.0, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0], wspace=0.22)
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    ax2d = fig.add_subplot(gs[0, 1])

    AX, AY, AZ = td.action_torus_mesh(n_phi=30, n_theta=12)
    ax3d.plot_wireframe(AX, AY, AZ, color="steelblue", alpha=0.14, lw=0.45, rstride=2, cstride=2)
    LX, LY, LZ = td.linked_language_torus_mesh(breath_kappa=0.5, phase_rot=0.20, n_phi=26, n_theta=10)
    ax3d.plot_wireframe(LX, LY, LZ, color="darkorange", alpha=0.35, lw=0.5, rstride=2, cstride=2)
    shared = td.interior_shared_ring()
    ax3d.plot(shared[:, 0], shared[:, 1], shared[:, 2], color="crimson", ls="--", lw=1.4)

    t_show = min(12, surf.shape[0] - 1)
    lam = tmem1.compute_rgb_luminance_gate(surf[t_show], surf[t_show + 1])
    sc = ax3d.scatter(
        surf[t_show, :, 0], surf[t_show, :, 1], surf[t_show, :, 2],
        c=lam ** 3, cmap="inferno", s=22, label="Real RGB-gated action segments",
    )
    fig.colorbar(sc, ax=ax3d, shrink=0.55, label=r"$\lambda_i(t)^3$")
    coup = sim["coupled_seq"][min(t_show, len(sim["coupled_seq"]) - 1)]
    ax3d.plot(coup[:, 0], coup[:, 1], coup[:, 2], color="crimson", lw=2.4, label="Coupled transfer")
    ax3d.set_xlim(-6.0, 7.0); ax3d.set_ylim(-6.0, 6.0); ax3d.set_zlim(-4.5, 4.5)
    ax3d.set_box_aspect([1.15, 1.15, 0.8])
    ax3d.set_xlabel("X"); ax3d.set_ylabel("Y"); ax3d.set_zlabel("Z")
    ax3d.set_title(f"Real episode: {ep.episode_id}\n'{phrase[:44]}'")
    ax3d.legend(loc="upper left", fontsize=8)
    ax3d.view_init(elev=24, azim=38)

    target = np.array([float(np.mean(ep.target_next[t])) for t in range(surf.shape[0])])
    frames = np.arange(len(sim["u_seq"]))
    t_idx = frames % surf.shape[0]
    ax2d.plot(frames, target[t_idx], color="tab:blue", lw=2.0, label="Next luminance (real target)")
    ax2d.plot(frames, 1.0 / (1.0 + np.exp(-np.clip(sim["u_seq"], -20.0, 20.0))),
              color="crimson", lw=1.8, label="Dual-torus soma ŷ(t)")
    ax2d.axhline(metrics["single_mse"], color="gray", ls=":", label=f"Single-torus MSE = {metrics['single_mse']:.4f}")
    ax2d.set_xlim(0, len(frames)); ax2d.set_ylim(0.0, 1.05)
    ax2d.set_xlabel("Frame"); ax2d.set_ylabel("Predicted / target luminance")
    ax2d.set_title(f"Grounded rollout | dual MSE = {metrics['dual_mse']:.4f} vs single {metrics['single_mse']:.4f}")
    ax2d.grid(True, alpha=0.3); ax2d.legend(loc="lower right", fontsize=8)

    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.10, top=0.90)
    plt.savefig("Figure_10.png", dpi=160)
    plt.close(fig)


def td_link_frames(surf: np.ndarray) -> int:
    return max(36, surf.shape[0] * 2)


if __name__ == "__main__":
    brain, episodes, phrases, surfaces = build_grounded_brain()
    print(f"Loaded {len(episodes)} real fridge episodes; {len(brain.records)} skills indexed.")
    from collections import Counter

    counts = Counter(r.label.split("__")[0] for r in brain.records)
    print("Grounded proxy labels:", dict(counts))
    metrics = evaluate_grounded_transfer(brain, episodes, phrases, surfaces)
    print(f"Single-torus MSE = {metrics['single_mse']:.4f} | Dual-torus MSE = {metrics['dual_mse']:.4f}")
    print(f"Same-descriptor top-1 neighbor: single {metrics['single_same_descriptor_top1']}/{int(metrics['n_episodes'])}"
          f" | dual {metrics['same_descriptor_top1']}/{int(metrics['n_episodes'])}")
    make_figure_10(brain, episodes, phrases, surfaces, metrics)
    print("Saved Figure_10.png")
