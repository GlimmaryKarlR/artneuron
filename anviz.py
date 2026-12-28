import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# Reuse your core constants & functions
RIEMANN_ZEROS = np.array([
    14.134725142, 21.022039639, 25.010857580, 30.424876126, 32.935061588,
    37.586178159, 40.918719012, 43.327073281, 48.005150881, 49.773832478,
    52.970321478, 56.446247697, 59.347044003, 60.831778525, 65.112544048,
    67.079810529, 69.546401711, 72.067157674, 75.704690699, 77.144840069,
    79.337375020, 82.910380854, 84.735492981, 87.425274613, 88.809111208
])
R_MAJOR = 4.0
R_MINOR_BOUND = 2.5


def embed_manifold_segment(a_vals: np.ndarray, gammas: np.ndarray) -> np.ndarray:
    radial = np.full_like(a_vals, R_MAJOR, dtype=np.float64)
    z = np.zeros_like(a_vals, dtype=np.float64)
    for idx, g in enumerate(gammas):
        phase = (np.pi * a_vals) / g
        if idx > 0:
            radius = 1.5 * (0.4 ** (idx - 1))
            radial += radius * np.cos(phase)
            z += radius * np.sin(phase)
    theta_main = (np.pi * a_vals) / gammas[0]
    return np.stack([radial * np.cos(theta_main), radial * np.sin(theta_main), z], axis=-1)


def coherence_potential(a_vals: np.ndarray, gammas: np.ndarray) -> np.ndarray:
    log_f = np.zeros_like(a_vals, dtype=np.float64)
    for g in gammas:
        c = np.abs(np.cos((np.pi * a_vals) / g))
        log_f += 2.0 * np.log(np.maximum(c, 1e-12))
    return log_f


def torus_retraction(psi: np.ndarray, R: float = R_MAJOR, r_max: float = R_MINOR_BOUND) -> np.ndarray:
    x, y, z = psi[:, 0], psi[:, 1], psi[:, 2]
    rho = np.hypot(x, y)
    d_rho = rho - R
    dist = np.hypot(d_rho, z)
    scale = np.where(dist > r_max, r_max / np.maximum(dist, 1e-12), 1.0)
    phi = np.arctan2(y, x)
    return np.stack([(R + d_rho * scale) * np.cos(phi), (R + d_rho * scale) * np.sin(phi), z * scale], axis=-1)


def riemannian_descent_step(a_curr, psi_curr, gammas, lr=0.04, eps_fd=1e-4):
    grad_a = (-coherence_potential(a_curr + eps_fd, gammas) + coherence_potential(a_curr - eps_fd, gammas)) / (2.0 * eps_fd)
    grad_a = np.clip(grad_a, -10.0, 10.0)
    a_next = a_curr - lr * grad_a
    psi_next = torus_retraction(0.5 * psi_curr + 0.5 * embed_manifold_segment(a_next, gammas))
    return a_next, psi_next


def compute_rgb_luminance_gate(psi_prev, psi_curr, eps=1e-8):
    d_i = np.linalg.norm(psi_curr - psi_prev, axis=-1)
    return (d_i - d_i.min()) / (d_i.max() - d_i.min() + eps)


def neuron_step_with_terms(w, x, z, r, g, b_chan, theta, vx, vy, vz, bias, lambda_i, v_th=1.0):
    n = len(w)
    t_spatial = float(np.sum(w * x * z))
    t_rgb = float(np.sum((lambda_i ** 3) * (r * g * b_chan)))
    t_ang_vel = float(np.sum(theta) + n * np.sum(vx * vy * vz))
    u_t = t_spatial + t_rgb + t_ang_vel + float(bias)
    y_hat = float(1.0 / (1.0 + np.exp(-np.clip(u_t, -30.0, 30.0))))
    spike = 1 if u_t >= v_th else 0
    return {
        "spatial": t_spatial,
        "rgb": t_rgb,
        "ang_vel": t_ang_vel,
        "bias": float(bias),
        "u": u_t,
        "y_hat": y_hat,
        "spike": spike,
    }


def visualize_neuron(n_segments=64, n_steps=30, v_th=0.85, seed=42, animate=False):
    rng = np.random.default_rng(seed)
    a_t = 21.022039639 + np.linspace(-2.5, 2.5, n_segments)
    psi_t = torus_retraction(embed_manifold_segment(a_t, RIEMANN_ZEROS))

    w = rng.normal(0.05, 0.02, n_segments)
    x_in = rng.uniform(0.2, 1.0, n_segments)
    z_in = rng.uniform(0.2, 1.0, n_segments)
    r_in = rng.uniform(0.4, 1.0, n_segments)
    g_in = rng.uniform(0.4, 1.0, n_segments)
    b_in = rng.uniform(0.4, 1.0, n_segments)
    theta = rng.normal(0.0, 0.01, n_segments)
    vx = rng.normal(0.01, 0.005, n_segments)
    vy = rng.normal(0.01, 0.005, n_segments)
    vz = rng.normal(0.01, 0.005, n_segments)
    bias = -0.35

    psis = [psi_t.copy()]
    lambdas, records = [], []

    for _ in range(n_steps):
        psi_prev = psi_t.copy()
        a_t, psi_t = riemannian_descent_step(a_t, psi_prev, RIEMANN_ZEROS)
        lam = compute_rgb_luminance_gate(psi_prev, psi_t)
        rec = neuron_step_with_terms(w, x_in, z_in, r_in, g_in, b_in, theta, vx, vy, vz, bias, lam, v_th=v_th)
        psis.append(psi_t.copy())
        lambdas.append(lam)
        records.append(rec)

    steps = np.arange(1, n_steps + 1)
    u_vals = np.array([r["u"] for r in records])
    y_vals = np.array([r["y_hat"] for r in records])
    spikes = np.array([r["spike"] for r in records])
    lam_mat = np.array(lambdas)  # (T, n_segments)

    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])

    # 1. Manifold frame ("thought" geometry)
    ax_3d = fig.add_subplot(gs[0, 0], projection="3d")
    ax_3d.plot(psis[0][:, 0], psis[0][:, 1], psis[0][:, 2], color="gray", alpha=0.35, lw=1.0, label="t=0")
    sc = ax_3d.scatter(psis[-1][:, 0], psis[-1][:, 1], psis[-1][:, 2], c=lam_mat[-1], cmap="inferno", s=36)
    ax_3d.set_title(f"Dendritic Manifold Frame (t={n_steps})")
    ax_3d.set_xlabel("X"); ax_3d.set_ylabel("Y"); ax_3d.set_zlabel("Z")
    fig.colorbar(sc, ax=ax_3d, shrink=0.65, label="λ_i(t)")

    # 2. Sparse dendritic illumination raster
    ax_hm = fig.add_subplot(gs[0, 1])
    im = ax_hm.imshow(lam_mat.T, aspect="auto", cmap="inferno", origin="lower")
    spike_t = steps[spikes == 1]
    if len(spike_t):
        ax_hm.vlines(spike_t - 1, 0, n_segments - 1, colors="cyan", linestyles="--", lw=1.0, label="Soma Spike")
        ax_hm.legend(loc="upper right")
    ax_hm.set_title("Sparse Segment Gate λ_i(t) & Output Spikes")
    ax_hm.set_xlabel("Timestep t"); ax_hm.set_ylabel("Segment i")
    fig.colorbar(im, ax=ax_hm, label="λ_i(t)")

    # 3. Dendritic current budget (equation terms)
    ax_terms = fig.add_subplot(gs[1, 0])
    ax_terms.plot(steps, [r["spatial"] for r in records], label="Spatial Σ w·x·z")
    ax_terms.plot(steps, [r["rgb"] for r in records], label="Gated RGB Σ λ³·r·g·b")
    ax_terms.plot(steps, [r["ang_vel"] for r in records], label="θ + n·Σ vx·vy·vz")
    ax_terms.axhline(bias, color="gray", ls=":", label="Bias b")
    ax_terms.set_title("Synaptic / Dendritic Current Components")
    ax_terms.set_xlabel("Timestep t"); ax_terms.set_ylabel("Current")
    ax_terms.grid(True, alpha=0.3); ax_terms.legend(fontsize=8, ncol=2)

    # 4. Soma potential u(t), firing rate ŷ(t), and spike train
    ax_soma = fig.add_subplot(gs[1, 1])
    ax_soma.plot(steps, u_vals, color="black", lw=1.8, label="Membrane u(t)")
    ax_soma.axhline(v_th, color="crimson", ls="--", lw=1.3, label=f"Threshold v_th={v_th}")
    ax_soma.plot(steps, y_vals, color="tab:blue", lw=1.5, label="Rate ŷ(t) = σ(u)")
    if len(spike_t):
        ax_soma.stem(spike_t, np.ones_like(spike_t) * (max(u_vals.max(), v_th) + 0.15),
                     linefmt="tab:orange", markerfmt="o", basefmt=" ", label="Spike Events")
    ax_soma.set_title("Artificial Neuron Soma Response & Spike Train")
    ax_soma.set_xlabel("Timestep t"); ax_soma.set_ylabel("Potential / Rate")
    ax_soma.grid(True, alpha=0.3); ax_soma.legend(fontsize=8, loc="upper left")

    plt.tight_layout()

    if animate:
        def update(frame):
            t_idx = frame + 1
            sc._offsets3d = (psis[t_idx][:, 0], psis[t_idx][:, 1], psis[t_idx][:, 2])
            sc.set_array(lam_mat[frame])
            ax_3d.set_title(f"Dendritic Manifold Frame (t={t_idx})")
            return (sc,)
        anim = FuncAnimation(fig, update, frames=n_steps, interval=250, blit=False)
        fig._anim = anim  # keep reference alive

    plt.show()


if __name__ == "__main__":
    visualize_neuron(animate=False)