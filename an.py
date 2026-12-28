import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ---------------------------------------------------------------------------
# 1. Riemann Zeros & Nested-Torus Hilbert Embedding (from space4 / space6)
# ---------------------------------------------------------------------------
# First 25 non-trivial Riemann zeta zeros (imaginary parts gamma_k)
RIEMANN_ZEROS = np.array([
    14.134725142, 21.022039639, 25.010857580, 30.424876126, 32.935061588,
    37.586178159, 40.918719012, 43.327073281, 48.005150881, 49.773832478,
    52.970321478, 56.446247697, 59.347044003, 60.831778525, 65.112544048,
    67.079810529, 69.546401711, 72.067157674, 75.704690699, 77.144840069,
    79.337375020, 82.910380854, 84.735492981, 87.425274613, 88.809111208
])

R_MAJOR = 4.0
R_MINOR_BOUND = 2.5  # Exact geometric series limit: 1.5 / (1 - 0.4)


def embed_manifold_segment(a_vals: np.ndarray, gammas: np.ndarray) -> np.ndarray:
    """
    Maps parameter coordinates `a_vals` onto the 3D nested-torus Hilbert projection.
    Returns shape (len(a_vals), 3) -> [X, Y, Z].
    """
    radial = np.full_like(a_vals, R_MAJOR, dtype=np.float64)
    z = np.zeros_like(a_vals, dtype=np.float64)

    for idx, g in enumerate(gammas):
        phase = (np.pi * a_vals) / g
        if idx > 0:
            radius = 1.5 * (0.4 ** (idx - 1))
            radial += radius * np.cos(phase)
            z += radius * np.sin(phase)

    theta_main = (np.pi * a_vals) / gammas[0]
    x = radial * np.cos(theta_main)
    y = radial * np.sin(theta_main)
    return np.stack([x, y, z], axis=-1)


def coherence_potential(a_vals: np.ndarray, gammas: np.ndarray) -> np.ndarray:
    """
    Computes log-coherence filter F(a) = prod cos^2(pi * a / gamma_k).
    Higher values correspond to constructive Riemann zero resonance peaks.
    """
    log_f = np.zeros_like(a_vals, dtype=np.float64)
    for g in gammas:
        c = np.abs(np.cos((np.pi * a_vals) / g))
        log_f += 2.0 * np.log(np.maximum(c, 1e-12))
    return log_f


# ---------------------------------------------------------------------------
# 2. Riemannian Gradient Descent & Torus Retraction
# ---------------------------------------------------------------------------
def torus_retraction(psi: np.ndarray, R: float = R_MAJOR, r_max: float = R_MINOR_BOUND) -> np.ndarray:
    """
    Retracts 3D Hilbert points back into the solid bounding torus
    (sqrt(X^2 + Y^2) - R)^2 + Z^2 <= r_max^2.
    """
    x, y, z = psi[:, 0], psi[:, 1], psi[:, 2]
    rho = np.hypot(x, y)
    # Vector from torus core circle (radius R) to point
    d_rho = rho - R
    dist_from_core = np.hypot(d_rho, z)

    # Clamp points exceeding minor radius bound r_max
    scale = np.where(dist_from_core > r_max, r_max / np.maximum(dist_from_core, 1e-12), 1.0)
    new_rho = R + d_rho * scale
    new_z = z * scale

    phi = np.arctan2(y, x)
    return np.stack([new_rho * np.cos(phi), new_rho * np.sin(phi), new_z], axis=-1)


def riemannian_descent_step(
    a_curr: np.ndarray,
    psi_curr: np.ndarray,
    gammas: np.ndarray,
    lr: float = 0.05,
    eps_fd: float = 1e-4
) -> tuple[np.ndarray, np.ndarray]:
    """
    Advances manifold segment parameters `a_curr` via gradient ascent on the
    Riemann coherence potential (descent on -log F(a)), followed by manifold
    embedding and solid-torus retraction.
    """
    # Central finite-difference gradient of loss L(a) = -log_F(a)
    loss_plus = -coherence_potential(a_curr + eps_fd, gammas)
    loss_minus = -coherence_potential(a_curr - eps_fd, gammas)
    grad_a = (loss_plus - loss_minus) / (2.0 * eps_fd)

    # Clip extreme gradients near log singularities for numerical stability
    grad_a = np.clip(grad_a, -10.0, 10.0)

    # Update intrinsic coordinate and project onto Hilbert manifold
    a_next = a_curr - lr * grad_a
    psi_raw = embed_manifold_segment(a_next, gammas)

    # Apply tangent-like momentum + torus retraction
    psi_next = torus_retraction(0.5 * psi_curr + 0.5 * psi_raw)
    return a_next, psi_next


# ---------------------------------------------------------------------------
# 3. Geodesic RGB Gating & Neuromorphic Activation Layer
# ---------------------------------------------------------------------------
def compute_rgb_luminance_gate(psi_prev: np.ndarray, psi_curr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Computes normalized dark-to-light scalar lambda_i(t) in [0, 1] from
    inter-manifold Hilbert distances d_i(t) = ||psi_i^(t) - psi_i^(t-1)||.
    """
    d_i = np.linalg.norm(psi_curr - psi_prev, axis=-1)
    d_min = np.min(d_i)
    d_max = np.max(d_i)
    lambda_i = (d_i - d_min) / (d_max - d_min + eps)
    return lambda_i


def neuromorphic_activation(
    w: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    r: np.ndarray,
    g: np.ndarray,
    b_chan: np.ndarray,
    theta: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    bias: float,
    lambda_i: np.ndarray,
    v_th: float = 1.0
) -> tuple[float, float, int]:
    """
    Evaluates the corrected higher-dimensional neuromorphic equation:
      u(t) = sum(w_i * x_i * z_i)
           + sum(lambda_i^3 * r_i * g_i * b_i)
           + sum(theta_i + sum(vx_j * vy_j * vz_j))
           + bias
    Returns (membrane_potential u(t), firing_rate sigma(u), binary_spike).
    """
    n = len(w)
    term_spatial = np.sum(w * x * z)
    # Cubic luminance gating enforces biological sparsity on stationary segments
    term_rgb = np.sum((lambda_i ** 3) * (r * g * b_chan))
    # Nested velocity sum is independent of outer index i -> scales by n
    inner_vel_sum = np.sum(vx * vy * vz)
    term_angular_vel = np.sum(theta) + n * inner_vel_sum

    u_t = float(term_spatial + term_rgb + term_angular_vel + bias)
    y_hat = 1.0 / (1.0 + np.exp(-np.clip(u_t, -30.0, 30.0)))
    spike = 1 if u_t >= v_th else 0
    return u_t, float(y_hat), spike


# ---------------------------------------------------------------------------
# 4. Simulation: Sequential "Thoughts" Evolving on the Riemann Torus
# ---------------------------------------------------------------------------
def run_simulation(n_segments: int = 64, n_steps: int = 12, seed: int = 42):
    rng = np.random.default_rng(seed)

    # Initialize focal center i^(0) and segmented manifold window around it
    center_a = 21.022039639  # Near 2nd Riemann zero
    a_t = center_a + np.linspace(-2.5, 2.5, n_segments)
    psi_t = torus_retraction(embed_manifold_segment(a_t, RIEMANN_ZEROS))

    # Fixed synaptic weights & sensory channel inputs for demonstration
    w = rng.normal(0.05, 0.02, n_segments)
    x_in = rng.uniform(0.2, 1.0, n_segments)
    z_in = rng.uniform(0.2, 1.0, n_segments)
    r_in = rng.uniform(0.4, 1.0, n_segments)
    g_in = rng.uniform(0.4, 1.0, n_segments)
    b_in = rng.uniform(0.4, 1.0, n_segments)
    theta = rng.normal(0.0, 0.01, n_segments)
    vx = rng.normal(0.02, 0.01, n_segments)
    vy = rng.normal(0.02, 0.01, n_segments)
    vz = rng.normal(0.02, 0.01, n_segments)
    bias = -0.35

    history_psi = [psi_t.copy()]
    history_lambda = []
    history_outputs = []

    print(f"{'Step (t)':<10} | {'Active Segs (>0.5)':<18} | {'u(t)':<10} | {'y_hat(t)':<10} | {'Spike'}")
    print("-" * 66)

    for t in range(1, n_steps + 1):
        psi_prev = psi_t.copy()
        a_t, psi_t = riemannian_descent_step(a_t, psi_prev, RIEMANN_ZEROS, lr=0.04)

        lambda_t = compute_rgb_luminance_gate(psi_prev, psi_t)
        u_t, y_hat, spike = neuromorphic_activation(
            w, x_in, z_in, r_in, g_in, b_in, theta, vx, vy, vz, bias, lambda_t
        )

        active_count = int(np.sum(lambda_t > 0.5))
        history_psi.append(psi_t.copy())
        history_lambda.append(lambda_t)
        history_outputs.append((u_t, y_hat, spike))

        print(f"{t:<10d} | {active_count:>2d} / {n_segments:<13d} | {u_t:<10.4f} | {y_hat:<10.4f} | {spike}")

    # Visualization: Manifold evolution & dark-to-light RGB gate activation
    fig = plt.figure(figsize=(14, 6))

    ax1 = fig.add_subplot(121, projection="3d")
    for idx, psi_frame in enumerate(history_psi[::2]):
        ax1.plot(
            psi_frame[:, 0], psi_frame[:, 1], psi_frame[:, 2],
            alpha=0.35 + 0.65 * (idx / (len(history_psi[::2]))),
            label=f"Manifold t={idx*2}"
        )
    # Highlight final step colored by dark-to-light luminance lambda_i(t)
    sc = ax1.scatter(
        history_psi[-1][:, 0], history_psi[-1][:, 1], history_psi[-1][:, 2],
        c=history_lambda[-1], cmap="inferno", s=35, zorder=5
    )
    fig.colorbar(sc, ax=ax1, shrink=0.6, label="Normalized Displacement $\\lambda_i(t)$")
    ax1.set_title("Sequential Hilbert Manifolds on Riemann Torus")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")

    ax2 = fig.add_subplot(122)
    lambda_matrix = np.array(history_lambda)
    im = ax2.imshow(lambda_matrix.T, aspect="auto", cmap="inferno", origin="lower")
    fig.colorbar(im, ax=ax2, label="Luminance Gate $\\lambda_i(t)$")
    ax2.set_title("Sparse Geodesic Illumination Across Segments & Time")
    ax2.set_xlabel("Thought Timestep (t)")
    ax2.set_ylabel("Manifold Segment Index (i)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_simulation()