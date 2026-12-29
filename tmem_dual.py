from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from llm_manifolds import OpenSourceLanguageEncoder

import numpy as np

# ---------------------------------------------------------------------------
# 1. Constants & Riemann Harmonic Basis
# ---------------------------------------------------------------------------
RIEMANN_ZEROS = np.array([
    14.134725142, 21.022039639, 25.010857580, 30.424876126, 32.935061588,
    37.586178159, 40.918719012, 43.327073281, 48.005150881, 49.773832478,
    52.970321478, 56.446247697, 59.347044003, 60.831778525, 65.112544048,
    67.079810529, 69.546401711, 72.067157674, 75.704690699, 77.144840069,
    79.337375020, 82.910380854, 84.735492981, 87.425274613, 88.809111208
])

R_MAJOR = 4.0
R_MINOR_BOUND = 1.35
LINK_TUBE_RADIUS = 0.65
LANG_MAJOR_RADIUS = 2.35
LINK_CLEARANCE = 0.20


def phase_signature_matrix(
    a_vals: float | np.ndarray,
    gammas: np.ndarray = RIEMANN_ZEROS,
    decay: float = 0.4,
) -> np.ndarray:
    """Encodes M addresses into an (M, K) matrix of Hilbert phase signatures."""
    a_arr = np.atleast_1d(np.asarray(a_vals, dtype=np.float64))[:, None]
    weights = np.concatenate([[1.0], 1.5 * (decay ** np.arange(len(gammas) - 1))])
    phases = (np.pi * a_arr) / gammas[None, :]
    return weights[None, :] * np.exp(1j * phases)


def phase_signature(
    a: float | np.ndarray,
    gammas: np.ndarray = RIEMANN_ZEROS,
    decay: float = 0.4,
) -> np.ndarray:
    """Encodes coordinate `a` into a decayed multi-frequency Hilbert phase vector."""
    is_scalar = np.ndim(a) == 0
    sig = phase_signature_matrix(np.ravel(a), gammas, decay)
    return sig[0] if is_scalar else sig.reshape(np.shape(a) + (len(gammas),))


def phase_cosine_matrix(
    a_vals: float | np.ndarray,
    b_vals: float | np.ndarray,
    gammas: np.ndarray = RIEMANN_ZEROS,
    decay: float = 0.4,
) -> np.ndarray:
    """Normalized Hermitian cosine matrix of shape (len(a_vals), len(b_vals))."""
    sa = phase_signature_matrix(np.atleast_1d(a_vals), gammas, decay)
    sb = phase_signature_matrix(np.atleast_1d(b_vals), gammas, decay)
    denom = np.linalg.norm(sa, axis=1)[:, None] * np.linalg.norm(sb, axis=1)[None, :] + 1e-12
    return np.real(sa @ sb.conj().T) / denom


def phase_cosine_similarity(
    a: float,
    b: float,
    gammas: np.ndarray = RIEMANN_ZEROS,
) -> float:
    return float(phase_cosine_matrix([a], [b], gammas)[0, 0])


# ---------------------------------------------------------------------------
# 2. Nested-Torus Embedding, Retraction & Interlocking Link Geometry
# ---------------------------------------------------------------------------
def embed_manifold_segment(
    a_vals: np.ndarray,
    gammas: np.ndarray = RIEMANN_ZEROS,
    r_major: float = R_MAJOR,
    r_scale: float = 0.35,
) -> np.ndarray:
    a_arr = np.atleast_1d(np.asarray(a_vals, dtype=np.float64))
    radial = np.full_like(a_arr, r_major, dtype=np.float64)
    z = np.zeros_like(a_arr, dtype=np.float64)
    for idx, g in enumerate(gammas):
        phase = (np.pi * a_arr) / g
        if idx > 0:
            radius = r_scale * (0.4 ** (idx - 1))
            radial += radius * np.cos(phase)
            z += radius * np.sin(phase)
    theta_main = (np.pi * a_arr) / gammas[0]
    return np.stack(
        [radial * np.cos(theta_main), radial * np.sin(theta_main), z],
        axis=-1,
    )


def torus_retraction(
    psi: np.ndarray,
    R: float = R_MAJOR,
    r_max: float = R_MINOR_BOUND,
) -> np.ndarray:
    pts = np.asarray(psi, dtype=np.float64)
    orig_shape = pts.shape
    flat = pts.reshape(-1, 3)
    x, y, z = flat[:, 0], flat[:, 1], flat[:, 2]
    rho = np.hypot(x, y)
    d_rho = rho - R
    dist = np.hypot(d_rho, z)
    scale = np.where(dist > r_max, r_max / np.maximum(dist, 1e-12), 1.0)
    phi = np.arctan2(y, x)
    out = np.stack(
        [
            (R + d_rho * scale) * np.cos(phi),
            (R + d_rho * scale) * np.sin(phi),
            z * scale,
        ],
        axis=-1,
    )
    return out.reshape(orig_shape)


def rotate_points_x(pts: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    return pts @ rot.T


def rotate_points_y(pts: np.ndarray, angle: float) -> np.ndarray:
    """Rotates points in the XZ plane (around the Y axis), shifting ring phase phi."""
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], dtype=np.float64)
    return pts @ rot.T


def rotate_points_z(pts: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return pts @ rot.T


def action_torus_mesh(
    R: float = R_MAJOR,
    r: float = R_MINOR_BOUND,
    n_phi: int = 44,
    n_theta: int = 18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Action torus T_act in the XY plane centered at (0, 0, 0)."""
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi)
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta)
    PHI, TH = np.meshgrid(phi, theta)
    X = (R + r * np.cos(TH)) * np.cos(PHI)
    Y = (R + r * np.cos(TH)) * np.sin(PHI)
    Z = r * np.sin(TH)
    return X, Y, Z


def linked_language_torus_mesh(
    r_act_major: float = R_MAJOR,
    r_act_minor: float = R_MINOR_BOUND,
    r_lang_major: float = LANG_MAJOR_RADIUS,
    r_lang_minor: float = LINK_TUBE_RADIUS,
    breath_kappa: float = 0.0,
    phase_rot: float = 0.0,
    n_phi: int = 40,
    n_theta: int = 16,
    rot_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Interlocking language torus T_lang in the XZ plane, centered at (R_MAJOR, 0, 0)
    so it threads through the central hole of T_act without cutting across its walls.
    Core circles are at minimum distance r_maj; disjointness therefore requires
    r_maj > r_act_minor + r_tube, which is enforced for every breathing phase kappa.
    """
    r_tube = r_lang_minor * (0.90 + 0.16 * breath_kappa)
    r_maj = max(r_lang_major, r_act_minor + r_tube + LINK_CLEARANCE)

    phi = np.linspace(0.0, 2.0 * np.pi, n_phi)
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta)
    PHI, TH = np.meshgrid(phi, theta)

    # Ring in XZ plane (major loop around Y, tube cross-section in XY)
    x = (r_maj + r_tube * np.cos(TH)) * np.cos(PHI)
    z = (r_maj + r_tube * np.cos(TH)) * np.sin(PHI)
    y = r_tube * np.sin(TH)

    # Twist around the link axis (X) for harmonic phase sweeping
    c, s = math.cos(phase_rot), math.sin(phase_rot)
    y_rot = y * c - z * s
    z_rot = y * s + z * c

    pts = np.stack([x, y_rot, z_rot], axis=-1)
    if rot_fn is not None:
        pts = rot_fn(pts.reshape(-1, 3)).reshape(x.shape + (3,))
    pts[..., 0] += r_act_major
    return pts[..., 0], pts[..., 1], pts[..., 2]


def interior_shared_ring(
    r_act_major: float = R_MAJOR,
    r_lang_major: float = LANG_MAJOR_RADIUS,
    r_shared: float | None = None,
    n_pts: int = 80,
    phase_rot: float = 0.0,
) -> np.ndarray:
    """Interior coupling guide circle threading the link neck between T_act and T_lang.

    Defaults to radius min(r_lang_major, 0.52 r_act_major) = 2.08. It lies a constant
    offset |r_lang_major - r_shared| = 0.27 inside T_lang's core tube (r_L >= 0.585)
    and at distance >= r_shared from T_act's core circle (r_A = 1.35), for every
    phase rotation about the link axis.
    """
    r_ring = min(r_lang_major, 0.52 * r_act_major) if r_shared is None else float(r_shared)
    ang = np.linspace(0.0, 2.0 * np.pi, n_pts)
    x = r_ring * np.cos(ang)
    z = r_ring * np.sin(ang)
    y = np.zeros_like(ang)
    c, s = math.cos(phase_rot), math.sin(phase_rot)
    y_rot = y * c - z * s
    z_rot = y * s + z * c
    return np.stack([r_act_major + x, y_rot, z_rot], axis=-1)


# ---------------------------------------------------------------------------
# 3. Dual Interlocking Toroidal Memory (Action + Language)
# ---------------------------------------------------------------------------
@dataclass
class SkillRecord:
    label: str
    phrase: str
    a_act: float
    a_lang: float
    embedding: np.ndarray
    action_surface: np.ndarray  # (T, N, 3)
    lang_surface: np.ndarray    # (T, N, 3)
    spike_rate: float
    token_ids: list[int] | None = None
    tokens: list[str] | None = None


class DualTorusBrain:
    def __init__(
        self,
        gammas: np.ndarray = RIEMANN_ZEROS,
        dim: int | None = None,
        embedding_backend: str = "gpt2",
    ):
        self.gammas = gammas
        self.embedding_backend = embedding_backend
        self.encoder: OpenSourceLanguageEncoder | None = None
        if embedding_backend == "gpt2":
            from llm_manifolds import OpenSourceLanguageEncoder

            self.encoder = OpenSourceLanguageEncoder()
            self.dim = dim if dim is not None else self.encoder.dim
        elif embedding_backend == "hash":
            self.dim = dim if dim is not None else 32
        else:
            raise ValueError(f"Unknown embedding_backend: {embedding_backend}")
        self.records: list[SkillRecord] = []

    @staticmethod
    def _stable_seed(text: str) -> int:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big")

    @classmethod
    def text_to_embedding(cls, text: str, dim: int = 32) -> np.ndarray:
        """Deterministic hash-seeded baseline embedding (for comparison with real LLMs)."""
        rng = np.random.default_rng(cls._stable_seed(text))
        vec = rng.normal(0.0, 1.0, size=dim)
        tokens = [t.strip().lower() for t in text.replace("_", " ").split() if t.strip()]
        for tok in tokens:
            trng = np.random.default_rng(cls._stable_seed(tok))
            vec += 0.65 * trng.normal(0.0, 1.0, size=dim)
        norm = np.linalg.norm(vec) + 1e-12
        return (vec / norm).astype(np.float64)

    def embed_text(self, text: str) -> np.ndarray:
        """Semantic phrase vector from the configured backend."""
        if self.encoder is not None:
            return self.encoder.phrase_embedding(text)
        return self.text_to_embedding(text, dim=self.dim)

    def token_manifold(
        self,
        phrase: str,
        a_anchor: float,
        t_len: int = 24,
        n_seg: int = 20,
    ) -> np.ndarray:
        """Builds a GPT-2 token-driven surface on T_lang: shape (T, N, 3).

        Each frame carries one BPE token; its cosine similarity to the phrase's
        token-mean vector sets the local address offset and tube modulation, so
        semantically central tokens sit near the anchor while tangential tokens
        fan out along the linked ring. Tube radius stays inside r_L(tau) for all tau.
        """
        if self.encoder is None:
            raise RuntimeError("token_manifold requires embedding_backend='gpt2'")
        weights = self.encoder.token_semantic_weights(phrase)
        if len(weights) == 0:
            weights = np.array([1.0], dtype=np.float64)

        frames = np.arange(t_len)
        tok_idx = frames % len(weights)
        wj = weights[tok_idx][:, None]
        a = (
            float(a_anchor)
            + 1.20 * (1.0 - wj)
            + 0.60 * np.linspace(-1.0, 1.0, n_seg)[None, :]
        )
        phi = np.pi * a / self.gammas[0]
        theta = (
            0.55 * wj * np.sin(2.0 * np.pi * frames[:, None] / t_len)
            + 0.35 * np.cos(np.pi * a / self.gammas[1])
        )
        r_tube = LINK_TUBE_RADIUS * (0.70 + 0.20 * wj)  # <= 0.585 = min r_L(tau)
        radial = LANG_MAJOR_RADIUS + r_tube * np.cos(theta)
        return np.stack(
            [
                R_MAJOR + radial * np.cos(phi),
                r_tube * np.sin(theta),
                radial * np.sin(phi),
            ],
            axis=-1,
        )

    def add_skill(
        self,
        label: str,
        phrase: str,
        a_act: float,
        a_lang: float,
        action_surface: np.ndarray,
        lang_surface: np.ndarray,
        spike_rate: float,
    ) -> None:
        text = f"{label} {phrase}"
        emb = self.embed_text(text)
        token_ids = self.encoder.token_ids(text) if self.encoder is not None else None
        tokens = self.encoder.token_strings(text) if self.encoder is not None else None
        self.records.append(
            SkillRecord(
                label=label,
                phrase=phrase,
                a_act=float(a_act),
                a_lang=float(a_lang),
                embedding=emb,
                action_surface=action_surface,
                lang_surface=lang_surface,
                spike_rate=float(spike_rate),
                token_ids=token_ids,
                tokens=tokens,
            )
        )

    def alignment_score(self, a_act: float, a_lang: float, emb_q: np.ndarray, rec: SkillRecord) -> float:
        s_act = phase_cosine_similarity(a_act, rec.a_act, self.gammas)
        s_lang = phase_cosine_similarity(a_lang, rec.a_lang, self.gammas)
        s_sem = float(np.dot(emb_q, rec.embedding))
        return 0.30 * s_act + 0.30 * s_lang + 0.40 * s_sem

    def query_neighbors(
        self,
        prompt: str,
        a_act: float,
        a_lang_init: float,
        top_k: int = 3,
    ) -> tuple[float, list[tuple[float, SkillRecord]]]:
        if not self.records:
            return a_lang_init, []
        emb_q = self.embed_text(prompt)
        candidates = a_lang_init + np.linspace(-6.0, 6.0, 121)
        rec_a_act = np.array([r.a_act for r in self.records], dtype=np.float64)
        rec_a_lang = np.array([r.a_lang for r in self.records], dtype=np.float64)
        sem = np.array([np.dot(emb_q, r.embedding) for r in self.records], dtype=np.float64)

        s_act = phase_cosine_matrix([a_act], rec_a_act, self.gammas)[0]
        s_lang = phase_cosine_matrix(candidates, rec_a_lang, self.gammas)
        scores = 0.30 * s_act[None, :] + 0.30 * s_lang + 0.40 * sem[None, :]

        best_cand_idx, _ = np.unravel_index(int(np.argmax(scores)), scores.shape)
        best_a = float(candidates[best_cand_idx])
        scored = sorted(
            ((float(scores[best_cand_idx, j]), r) for j, r in enumerate(self.records)),
            key=lambda x: x[0],
            reverse=True,
        )
        return best_a, scored[:top_k]


def build_demo_brain(
    n_skills: int = 12,
    t_len: int = 24,
    n_seg: int = 20,
    embedding_backend: str = "gpt2",
) -> DualTorusBrain:
    rng = np.random.default_rng(7)
    brain = DualTorusBrain(embedding_backend=embedding_backend)
    templates = [
        ("approach_handle", "reach toward refrigerator handle"),
        ("grasp_handle", "close gripper on handle"),
        ("pull_door", "pull refrigerator door outward"),
        ("swing_open", "swing door open ninety degrees"),
        ("inspect_shelf", "scan upper shelf with camera"),
        ("hold_steady", "stabilize wrist pose"),
    ]
    for i in range(n_skills):
        label, phrase = templates[i % len(templates)]
        a_act = float(RIEMANN_ZEROS[i % len(RIEMANN_ZEROS)] + 0.12 * (i // len(RIEMANN_ZEROS)))
        a_lang = float(a_act + (0.08 if i % 2 == 0 else 2.4))

        grid_a = a_act + np.linspace(-2.5, 2.5, n_seg)
        base_act = embed_manifold_segment(grid_a, RIEMANN_ZEROS, R_MAJOR, r_scale=0.35)
        act_surf = np.stack(
            [
                torus_retraction(
                    base_act + 0.18 * np.sin(0.25 * t + np.linspace(0, np.pi, n_seg))[:, None],
                    R=R_MAJOR,
                    r_max=R_MINOR_BOUND,
                )
                for t in range(t_len)
            ],
            axis=0,
        )

        if brain.encoder is not None:
            # Real GPT-2 BPE token-driven manifold on the linked language torus
            lang_surf = brain.token_manifold(f"{label}_{i:02d} {phrase}", a_lang, t_len, n_seg)
        else:
            # Legacy hash baseline: generic ring template (no token geometry)
            ang_l = np.linspace(0.0, 2.0 * np.pi, n_seg)
            r_ring = 1.65
            lang_surf = np.stack(
                [
                    np.stack(
                        [
                            R_MAJOR + (r_ring + 0.12 * math.sin(0.3 * t)) * np.cos(ang_l),
                            0.12 * np.cos(0.2 * t + ang_l),
                            (r_ring + 0.12 * math.sin(0.3 * t)) * np.sin(ang_l),
                        ],
                        axis=-1,
                    )
                    for t in range(t_len)
                ],
                axis=0,
            )

        brain.add_skill(
            label=f"{label}_{i:02d}",
            phrase=phrase,
            a_act=a_act,
            a_lang=a_lang,
            action_surface=act_surf,
            lang_surface=lang_surf,
            spike_rate=float(rng.uniform(0.15, 0.45)),
        )
    return brain


def compute_coupled_states(
    brain: DualTorusBrain,
    prompt: str,
    a_act: float,
    a_lang_init: float,
    frames: int = 90,
) -> dict[str, np.ndarray | list[str] | float]:
    locked_a_lang, neighbors = brain.query_neighbors(prompt, a_act, a_lang_init, top_k=3)
    top_score = neighbors[0][0]

    weights = np.array([max(0.05, s) for s, _ in neighbors], dtype=np.float64)
    weights /= np.sum(weights)
    blended_act = sum(w * r.action_surface for w, (_, r) in zip(weights, neighbors))
    # Rotate each neighbor's language surface to the locked phase on the link ring
    # before blending, so their token charts stay in the same angular neighborhood.
    link_center = np.array([R_MAJOR, 0.0, 0.0])
    aligned_lang_surfaces = []
    for _, rec in neighbors:
        d_phi = np.pi * (locked_a_lang - rec.a_lang) / RIEMANN_ZEROS[0]
        rel = rec.lang_surface - link_center
        aligned_lang_surfaces.append(rotate_points_y(rel.reshape(-1, 3), d_phi).reshape(rel.shape) + link_center)
    blended_lang = sum(w * surf for w, surf in zip(weights, aligned_lang_surfaces))

    t_steps = blended_act.shape[0]
    coupled_seq = []
    breath_seq = []
    rot_seq = []
    u_seq = []
    spk_seq = []

    u_prev = 0.0
    spk_prev = 0
    v_th = 0.55

    for f in range(frames):
        tau = f / max(1, frames - 1)
        t_idx = f % t_steps
        kappa = 0.5 * (1.0 - math.cos(2.0 * math.pi * tau))
        rot_angle = 0.45 * math.sin(2.0 * math.pi * tau)

        act_t = blended_act[t_idx]
        # Shift language manifold relative to link center (R_MAJOR, 0, 0), twist, then restore
        lang_rel = blended_lang[t_idx] - np.array([R_MAJOR, 0.0, 0.0])
        lang_rot = rotate_points_x(lang_rel, rot_angle) + np.array([R_MAJOR, 0.0, 0.0])

        # Transient coupling pulls toward the shared interior neck without leaving T_act
        coupled_t = torus_retraction(
            (1.0 - 0.35 * kappa) * act_t + 0.35 * kappa * lang_rot,
            R=R_MAJOR,
            r_max=R_MINOR_BOUND,
        )

        disp = np.linalg.norm(coupled_t - act_t, axis=-1)
        lam_cube = float(np.mean((disp / (np.max(disp) + 1e-8)) ** 3))
        drive = float(np.tanh(0.8 * top_score + 1.2 * kappa * lam_cube - 0.35) * 1.6)
        u_t = 0.65 * u_prev * (1.0 - spk_prev) + 0.35 * drive
        spk = 1 if u_t >= v_th else 0

        coupled_seq.append(coupled_t)
        breath_seq.append(kappa)
        rot_seq.append(rot_angle)
        u_seq.append(u_t)
        spk_seq.append(spk)
        u_prev = u_t
        spk_prev = spk

    return {
        "locked_a_lang": locked_a_lang,
        "top_score": top_score,
        "neighbor_labels": [f"{r.label} ({s:.2f})" for s, r in neighbors],
        "blended_act": blended_act,
        "blended_lang": blended_lang,
        "coupled_seq": np.stack(coupled_seq, axis=0),
        "breath_seq": np.array(breath_seq),
        "rot_seq": np.array(rot_seq),
        "u_seq": np.array(u_seq),
        "spk_seq": np.array(spk_seq),
    }


def animate_dual_tori(
    brain: DualTorusBrain,
    prompt: str = "pull the fridge door open",
    a_act: float = 25.01,
    a_lang_init: float = 14.13,
    frames: int = 48,
    save_gif: str | None = "dual_tori_motion.gif",
    show_window: bool = True,
) -> None:
    import matplotlib.animation as animation
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    sim = compute_coupled_states(brain, prompt, a_act, a_lang_init, frames=frames)
    blended_act = sim["blended_act"]
    blended_lang = sim["blended_lang"]
    coupled_seq = sim["coupled_seq"]
    breath_seq = sim["breath_seq"]
    rot_seq = sim["rot_seq"]
    u_seq = sim["u_seq"]
    spk_seq = sim["spk_seq"]
    neighbor_labels = sim["neighbor_labels"]

    fig = plt.figure(figsize=(6.75, 3.0), dpi=100)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0])
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    ax_sig = fig.add_subplot(gs[0, 1])

    AX, AY, AZ = action_torus_mesh(R=R_MAJOR, r=R_MINOR_BOUND, n_phi=28, n_theta=12)
    shared_ring = interior_shared_ring()

    def draw_frame(f: int):
        ax3d.cla()
        # Ghosted solid + wireframe so the torus volume reads but structure stays visible.
        ax3d.plot_surface(AX, AY, AZ, color="steelblue", alpha=0.10, linewidth=0, antialiased=True, shade=True)
        ax3d.plot_wireframe(AX, AY, AZ, color="steelblue", alpha=0.30, lw=0.45, rstride=2, cstride=2)
        ax3d.plot(
            shared_ring[:, 0], shared_ring[:, 1], shared_ring[:, 2],
            color="crimson", ls="--", lw=1.6, alpha=0.85, label="Shared link neck"
        )

        kappa = float(breath_seq[f])
        ang = float(rot_seq[f])
        LX, LY, LZ = linked_language_torus_mesh(
            breath_kappa=kappa, phase_rot=ang, n_phi=24, n_theta=10
        )
        ax3d.plot_surface(LX, LY, LZ, color="darkorange", alpha=0.14, linewidth=0, antialiased=True, shade=True)
        ax3d.plot_wireframe(LX, LY, LZ, color="darkorange", alpha=0.55, lw=0.55, rstride=2, cstride=2)

        t_idx = f % blended_act.shape[0]
        act_spine = blended_act[t_idx]
        lang_rel = blended_lang[t_idx] - np.array([R_MAJOR, 0.0, 0.0])
        lang_spine = rotate_points_x(lang_rel, ang) + np.array([R_MAJOR, 0.0, 0.0])
        coup_spine = coupled_seq[f]

        ax3d.plot(act_spine[:, 0], act_spine[:, 1], act_spine[:, 2], color="deepskyblue", lw=2.2, label="Action manifold")
        ax3d.plot(lang_spine[:, 0], lang_spine[:, 1], lang_spine[:, 2], color="gold", lw=2.0, label="Language manifold")
        ax3d.plot(coup_spine[:, 0], coup_spine[:, 1], coup_spine[:, 2], color="crimson", lw=2.5, label="Coupled transfer")

        ax3d.set_xlim(-6.5, 7.5); ax3d.set_ylim(-6.5, 6.5); ax3d.set_zlim(-4.5, 4.5)
        ax3d.set_box_aspect([1.15, 1.15, 0.8])
        ax3d.set_xlabel("X"); ax3d.set_ylabel("Y"); ax3d.set_zlabel("Z")
        ax3d.set_title(f"Interlocking Tori | kappa={kappa:.2f} | rot={math.degrees(ang):.0f} deg")
        ax3d.legend(loc="upper left", fontsize=8)
        ax3d.view_init(elev=24, azim=35 + 0.8 * f)

        ax_sig.cla()
        xs = np.arange(f + 1)
        ax_sig.plot(xs, breath_seq[: f + 1], color="darkorange", lw=1.8, label="Coupling kappa(t)")
        ax_sig.plot(xs, u_seq[: f + 1], color="black", lw=1.8, label="Soma u(t)")
        ax_sig.axhline(0.55, color="crimson", ls="--", lw=1.1, label="Threshold")
        spk_idx = np.where(spk_seq[: f + 1] == 1)[0]
        if len(spk_idx):
            ax_sig.scatter(spk_idx, u_seq[spk_idx], color="tab:green", s=28, zorder=5, label="Spikes")
        ax_sig.set_xlim(0, frames); ax_sig.set_ylim(-1.6, 1.8)
        ax_sig.set_xlabel("Frame"); ax_sig.set_ylabel("Amplitude")
        ax_sig.set_title(f"Neighbors: {', '.join(neighbor_labels[:2])}")
        ax_sig.grid(True, alpha=0.3)
        ax_sig.legend(loc="lower left", fontsize=8)

    ani = animation.FuncAnimation(fig, draw_frame, frames=frames, interval=80, blit=False)
    fig.canvas.draw()  # force one clean pass before saving/showing
    if save_gif:
        def _progress(i, n):
            if i % 10 == 0 or i == n - 1:
                print(f"[gif] frame {i + 1}/{n}", flush=True)
        ani.save(save_gif, writer="pillow", fps=12, dpi=80, progress_callback=_progress)
        print(f"Saved animation to {save_gif}", flush=True)
    if show_window and plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def visualize_skill_manifolds(
    brain: DualTorusBrain,
    save_path: str | None = "brain_manifolds.png",
    show_window: bool = False,
    max_skills: int = 24,
) -> None:
    """Render stored action/language manifolds placed on the two interlocking tori."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    records = brain.records[:max_skills]
    if not records:
        raise ValueError("brain has no skill records")

    fig = plt.figure(figsize=(10.5, 5.0), dpi=120)
    ax = fig.add_subplot(111, projection="3d")

    AX, AY, AZ = action_torus_mesh(R=R_MAJOR, r=R_MINOR_BOUND, n_phi=36, n_theta=14)
    ax.plot_surface(AX, AY, AZ, color="steelblue", alpha=0.07, linewidth=0, antialiased=True, shade=True)
    ax.plot_wireframe(AX, AY, AZ, color="steelblue", alpha=0.18, lw=0.35, rstride=2, cstride=2)

    LX, LY, LZ = linked_language_torus_mesh(n_phi=30, n_theta=12)
    ax.plot_surface(LX, LY, LZ, color="darkorange", alpha=0.10, linewidth=0, antialiased=True, shade=True)
    ax.plot_wireframe(LX, LY, LZ, color="darkorange", alpha=0.28, lw=0.35, rstride=2, cstride=2)

    shared = interior_shared_ring()
    ax.plot(shared[:, 0], shared[:, 1], shared[:, 2], color="crimson", ls="--", lw=1.4, alpha=0.8)

    cmap = plt.get_cmap("tab20")
    for i, rec in enumerate(records):
        color = cmap(i % 20)
        # Mean spine over time gives a stable manifold placement.
        act = rec.action_surface.mean(axis=0)
        lang = rec.lang_surface.mean(axis=0)
        ax.plot(act[:, 0], act[:, 1], act[:, 2], color=color, lw=1.4, alpha=0.85)
        ax.scatter(act[:: max(1, len(act)//6), 0], act[:: max(1, len(act)//6), 1], act[:: max(1, len(act)//6), 2],
                   color=color, s=8, alpha=0.7)
        ax.plot(lang[:, 0], lang[:, 1], lang[:, 2], color=color, lw=1.0, alpha=0.55, ls=":")
        ax.scatter(lang[[0], 0], lang[[0], 1], lang[[0], 2], color=color, s=14, marker="^", alpha=0.8)

    ax.set_xlim(-6.5, 7.5); ax.set_ylim(-6.5, 6.5); ax.set_zlim(-4.5, 4.5)
    ax.set_box_aspect([1.15, 1.15, 0.8])
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.set_title(f"Skill manifolds on interlocking tori (n={len(records)})\nsolid=action, dotted/triangle=language")
    ax.view_init(elev=24, azim=38)
    fig.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=140)
        print(f"Saved {save_path}", flush=True)
    if show_window and plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    brain = build_demo_brain()
    animate_dual_tori(brain, save_gif="dual_tori_motion.gif")
