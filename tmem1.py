from __future__ import annotations

import glob
import json
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
except Exception:  # optional for headless robotic runtime
    plt = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# 1. Constants & Riemann Harmonic Basis
# ---------------------------------------------------------------------------
DEFAULT_DATA_DIR = Path("/Users/karlroesch/Desktop/karl/VSworking/ArtNueron/1.0.0")
DEFAULT_LINKS_FILE = Path("/Users/karlroesch/Desktop/karl/VSworking/ArtNueron/data_links.txt")
DEFAULT_CACHE_PATH = Path("/Users/karlroesch/Desktop/karl/VSworking/ArtNueron/fridge_episodes_cache.npz")

RIEMANN_ZEROS = np.array([
    14.134725142, 21.022039639, 25.010857580, 30.424876126, 32.935061588,
    37.586178159, 40.918719012, 43.327073281, 48.005150881, 49.773832478,
    52.970321478, 56.446247697, 59.347044003, 60.831778525, 65.112544048,
    67.079810529, 69.546401711, 72.067157674, 75.704690699, 77.144840069,
    79.337375020, 82.910380854, 84.735492981, 87.425274613, 88.809111208
])

R_MAJOR = 4.0
R_MINOR_BOUND = 2.5  # 1.5 / (1 - 0.4)


def phase_signature(
    a: float | np.ndarray,
    gammas: np.ndarray = RIEMANN_ZEROS,
    decay: float = 0.4
) -> np.ndarray:
    """Encodes coordinate `a` into a decayed multi-frequency Hilbert phase vector."""
    is_scalar = np.ndim(a) == 0
    a_arr = np.atleast_1d(np.asarray(a, dtype=np.float64))[..., None]
    weights = np.concatenate([[1.0], 1.5 * (decay ** np.arange(len(gammas) - 1))])
    phases = (np.pi * a_arr) / gammas[None, ...]
    sig = weights * np.exp(1j * phases)
    return sig[0] if is_scalar else sig


def coherence_curve(a_grid: np.ndarray, gammas: np.ndarray = RIEMANN_ZEROS) -> np.ndarray:
    """Window-normalized resonance filter F(a) = prod cos^2(pi * a / gamma_k) in log space."""
    a_arr = np.asarray(a_grid, dtype=np.float64)
    log_f = np.zeros_like(a_arr, dtype=np.float64)
    for g in gammas:
        c = np.abs(np.cos((np.pi * a_arr) / g))
        log_f += 2.0 * np.log(np.maximum(c, 1e-12))
    shifted = log_f - np.max(log_f)
    return np.exp(np.clip(shifted, -50.0, 0.0))


def phase_cosine_similarity(a: float, b: float, gammas: np.ndarray = RIEMANN_ZEROS) -> float:
    sa = phase_signature(a, gammas).reshape(-1)
    sb = phase_signature(b, gammas).reshape(-1)
    denom = (np.linalg.norm(sa) * np.linalg.norm(sb)) + 1e-12
    return float(np.real(np.vdot(sa, sb)) / denom)


# ---------------------------------------------------------------------------
# 2. Nested-Torus Embedding & Solid-Torus Retraction
# ---------------------------------------------------------------------------
def embed_manifold_segment(a_vals: np.ndarray, gammas: np.ndarray = RIEMANN_ZEROS) -> np.ndarray:
    a_arr = np.atleast_1d(np.asarray(a_vals, dtype=np.float64))
    radial = np.full_like(a_arr, R_MAJOR, dtype=np.float64)
    z = np.zeros_like(a_arr, dtype=np.float64)
    for idx, g in enumerate(gammas):
        phase = (np.pi * a_arr) / g
        if idx > 0:
            radius = 1.5 * (0.4 ** (idx - 1))
            radial += radius * np.cos(phase)
            z += radius * np.sin(phase)
    theta_main = (np.pi * a_arr) / gammas[0]
    return np.stack(
        [radial * np.cos(theta_main), radial * np.sin(theta_main), z],
        axis=-1
    )


def torus_retraction(
    psi: np.ndarray,
    R: float = R_MAJOR,
    r_max: float = R_MINOR_BOUND
) -> np.ndarray:
    x, y, z = psi[:, 0], psi[:, 1], psi[:, 2]
    rho = np.hypot(x, y)
    d_rho = rho - R
    dist = np.hypot(d_rho, z)
    scale = np.where(dist > r_max, r_max / np.maximum(dist, 1e-12), 1.0)
    phi = np.arctan2(y, x)
    return np.stack(
        [(R + d_rho * scale) * np.cos(phi), (R + d_rho * scale) * np.sin(phi), z * scale],
        axis=-1
    )


def riemannian_descent_step(
    a_curr: np.ndarray,
    psi_curr: np.ndarray,
    gammas: np.ndarray = RIEMANN_ZEROS,
    lr: float = 0.05,
    eps_fd: float = 1e-4,
    blend: float = 0.85
) -> tuple[np.ndarray, np.ndarray]:
    grad_a = (
        -coherence_curve(a_curr + eps_fd, gammas)
        + coherence_curve(a_curr - eps_fd, gammas)
    ) / (2.0 * eps_fd)
    grad_a = np.clip(grad_a, -10.0, 10.0)
    a_next = a_curr - lr * grad_a
    raw = embed_manifold_segment(a_next, gammas)
    psi_next = torus_retraction((1.0 - blend) * psi_curr + blend * raw)
    return a_next, psi_next


# ---------------------------------------------------------------------------
# 3. RLDS / TFRecord & Link Loader for utokyo_pr2_opening_fridge_dataset
# ---------------------------------------------------------------------------
@dataclass
class EpisodeWindow:
    episode_id: str
    split: str
    source_tag: str
    center_a: float
    x_in: np.ndarray          # (T, N)
    z_in: np.ndarray          # (T, N)
    r_in: np.ndarray          # (T, N)
    g_in: np.ndarray          # (T, N)
    b_in: np.ndarray          # (T, N)
    vx: np.ndarray            # (T, N)
    vy: np.ndarray            # (T, N)
    vz: np.ndarray            # (T, N)
    target_next: np.ndarray   # (T, N)


def _pool_rgb_grid(rgb_frame: np.ndarray, n_segments: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w, _ = rgb_frame.shape
    rows = max(1, int(np.floor(np.sqrt(n_segments))))
    cols = max(1, int(np.ceil(n_segments / rows)))
    r_ch = rgb_frame[..., 0].astype(np.float32) / 255.0
    g_ch = rgb_frame[..., 1].astype(np.float32) / 255.0
    b_ch = rgb_frame[..., 2].astype(np.float32) / 255.0

    r_out, g_out, b_out = [], [], []
    for ri in range(rows):
        r0, r1 = int(ri * h / rows), max(int(ri * h / rows) + 1, int((ri + 1) * h / rows))
        for ci in range(cols):
            if len(r_out) >= n_segments:
                break
            c0, c1 = int(ci * w / cols), max(int(ci * w / cols) + 1, int((ci + 1) * w / cols))
            r_out.append(float(np.mean(r_ch[r0:r1, c0:c1])))
            g_out.append(float(np.mean(g_ch[r0:r1, c0:c1])))
            b_out.append(float(np.mean(b_ch[r0:r1, c0:c1])))
    return np.array(r_out), np.array(g_out), np.array(b_out)


def _decode_tf_example_to_episode(
    raw_bytes: bytes,
    split: str,
    source_tag: str,
    idx: int,
    n_segments: int,
    max_steps: int,
) -> EpisodeWindow | None:
    import tensorflow as tf

    ex = tf.train.Example()
    ex.ParseFromString(raw_bytes)
    feat = ex.features.feature

    img_keys = [k for k in feat.keys() if "image" in k and len(feat[k].bytes_list.value) > 0]
    state_keys = [k for k in feat.keys() if "state" in k and len(feat[k].float_list.value) > 0]
    if not img_keys:
        return None

    img_key = sorted(img_keys)[0]
    encoded_imgs = feat[img_key].bytes_list.value[:max_steps]
    t_len = len(encoded_imgs)
    if t_len < 3:
        return None

    rgb_seq = [
        tf.io.decode_image(b, channels=3, expand_animations=False).numpy()
        for b in encoded_imgs
    ]
    rgb_arr = np.stack(rgb_seq, axis=0)

    if state_keys:
        state_flat = np.asarray(feat[sorted(state_keys)[0]].float_list.value, dtype=np.float32)
        dim = max(1, state_flat.size // max(1, len(feat[img_key].bytes_list.value)))
        usable = min(t_len, state_flat.size // dim)
        state_seq = state_flat[: usable * dim].reshape(usable, dim)
        t_len = usable
        rgb_arr = rgb_arr[:t_len]
    else:
        state_seq = np.zeros((t_len, 3), dtype=np.float32)

    r_seq, g_seq, b_seq = [], [], []
    for t in range(t_len):
        rt, gt, bt = _pool_rgb_grid(rgb_arr[t], n_segments)
        r_seq.append(rt)
        g_seq.append(gt)
        b_seq.append(bt)

    r_in = np.stack(r_seq, axis=0)
    g_in = np.stack(g_seq, axis=0)
    b_in = np.stack(b_seq, axis=0)

    pos = state_seq[:, : min(3, state_seq.shape[1])]
    if pos.shape[1] < 3:
        pos = np.pad(pos, ((0, 0), (0, 3 - pos.shape[1])))
    vel = np.vstack([np.zeros((1, 3), dtype=np.float32), np.diff(pos, axis=0)])

    x_in = np.broadcast_to(np.clip(pos[:, 0:1] + 0.5, 0.0, 1.0), (t_len, n_segments)).copy()
    z_in = np.broadcast_to(np.clip(pos[:, 2:3] + 0.5, 0.0, 1.0), (t_len, n_segments)).copy()
    vx = np.broadcast_to(np.clip(vel[:, 0:1] * 10.0, -1.0, 1.0), (t_len, n_segments)).copy()
    vy = np.broadcast_to(np.clip(vel[:, 1:2] * 10.0, -1.0, 1.0), (t_len, n_segments)).copy()
    vz = np.broadcast_to(np.clip(vel[:, 2:3] * 10.0, -1.0, 1.0), (t_len, n_segments)).copy()

    luma = 0.299 * r_in + 0.587 * g_in + 0.114 * b_in
    target_next = np.vstack([luma[1:], luma[-1:]])

    zero_anchor = RIEMANN_ZEROS[idx % len(RIEMANN_ZEROS)]
    center_a = float(zero_anchor + 0.15 * (idx // len(RIEMANN_ZEROS)))

    return EpisodeWindow(
        episode_id=f"{split}_{source_tag}_ep_{idx:03d}",
        split=split,
        source_tag=source_tag,
        center_a=center_a,
        x_in=x_in,
        z_in=z_in,
        r_in=r_in,
        g_in=g_in,
        b_in=b_in,
        vx=vx,
        vy=vy,
        vz=vz,
        target_next=target_next,
    )


def _load_shard_file(
    shard_path: Path,
    source_tag: str,
    episodes: list[EpisodeWindow],
    n_segments: int,
    max_steps: int,
    max_episodes: int,
) -> None:
    import tensorflow as tf

    split = "val" if "-val." in shard_path.name or "val" in shard_path.stem else "train"
    for raw in tf.data.TFRecordDataset(str(shard_path)):
        if len(episodes) >= max_episodes:
            break
        ep = _decode_tf_example_to_episode(
            raw.numpy(), split, source_tag, len(episodes), n_segments, max_steps
        )
        if ep is not None:
            episodes.append(ep)


def _parse_links_file(links_file: Path) -> list[str]:
    if not links_file.exists():
        return []
    raw = links_file.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        return [str(u).strip() for u in json.loads(raw) if str(u).strip()]
    return [
        line.strip()
        for line in raw.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def load_fridge_episodes(
    data_dir: Path = DEFAULT_DATA_DIR,
    links_file: Path = DEFAULT_LINKS_FILE,
    cache_path: Path = DEFAULT_CACHE_PATH,
    n_segments: int = 48,
    max_steps: int = 24,
    max_episodes: int = 24,
    refresh_cache: bool = False,
) -> list[EpisodeWindow]:
    features_file = data_dir / "features.json"
    if features_file.exists():
        with features_file.open("r", encoding="utf-8") as f:
            _ = json.load(f)

    local_shards = sorted(Path(p) for p in glob.glob(str(data_dir / "*.tfrecord-*")))
    link_entries = _parse_links_file(links_file)
    episodes: list[EpisodeWindow] = []

    if refresh_cache or local_shards or link_entries:
        try:
            import tensorflow as tf  # noqa: F401

            for shard in local_shards:
                if len(episodes) >= max_episodes:
                    break
                _load_shard_file(shard, "local", episodes, n_segments, max_steps, max_episodes)

            with tempfile.TemporaryDirectory() as tmpdir:
                for i, entry in enumerate(link_entries):
                    if len(episodes) >= max_episodes:
                        break
                    entry_path = Path(entry)
                    if entry_path.exists():
                        _load_shard_file(entry_path, f"link{i}", episodes, n_segments, max_steps, max_episodes)
                        continue
                    if entry.startswith(("http://", "https://")):
                        dl_path = Path(tmpdir) / f"remote_{i}.tfrecord"
                        try:
                            with urllib.request.urlopen(entry, timeout=30.0) as resp, dl_path.open("wb") as out:
                                out.write(resp.read())
                            _load_shard_file(dl_path, f"url{i}", episodes, n_segments, max_steps, max_episodes)
                        except Exception as exc:
                            print(f"[warn] skip link {entry}: {exc}")
        except Exception as exc:
            print(f"[warn] TFRecord decode fallback ({exc}); checking cache/synthetic.")

    if episodes:
        np.savez_compressed(
            cache_path,
            ids=np.array([e.episode_id for e in episodes]),
            splits=np.array([e.split for e in episodes]),
            sources=np.array([e.source_tag for e in episodes]),
            center_a=np.array([e.center_a for e in episodes]),
            x_in=np.stack([e.x_in for e in episodes]),
            z_in=np.stack([e.z_in for e in episodes]),
            r_in=np.stack([e.r_in for e in episodes]),
            g_in=np.stack([e.g_in for e in episodes]),
            b_in=np.stack([e.b_in for e in episodes]),
            vx=np.stack([e.vx for e in episodes]),
            vy=np.stack([e.vy for e in episodes]),
            vz=np.stack([e.vz for e in episodes]),
            target_next=np.stack([e.target_next for e in episodes]),
        )
        return episodes

    if cache_path.exists():
        data = np.load(cache_path)
        for i in range(len(data["ids"])):
            episodes.append(EpisodeWindow(
                episode_id=str(data["ids"][i]),
                split=str(data["splits"][i]),
                source_tag=str(data["sources"][i]) if "sources" in data else "local",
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
            ))
        return episodes

    rng = np.random.default_rng(123)
    anchors = [14.13, 14.45, 21.02, 21.30, 25.01, 30.42]
    for i, a0 in enumerate(anchors):
        t_len, n_s = max_steps, n_segments
        r_in = rng.uniform(0.2, 0.9, (t_len, n_s)).astype(np.float32)
        g_in = rng.uniform(0.2, 0.9, (t_len, n_s)).astype(np.float32)
        b_in = rng.uniform(0.2, 0.9, (t_len, n_s)).astype(np.float32)
        x_in = rng.uniform(0.1, 1.0, (t_len, n_s)).astype(np.float32)
        z_in = rng.uniform(0.1, 1.0, (t_len, n_s)).astype(np.float32)
        vx = rng.normal(0.01, 0.02, (t_len, n_s)).astype(np.float32)
        vy = rng.normal(0.01, 0.02, (t_len, n_s)).astype(np.float32)
        vz = rng.normal(0.01, 0.02, (t_len, n_s)).astype(np.float32)
        luma = 0.299 * r_in + 0.587 * g_in + 0.114 * b_in
        episodes.append(EpisodeWindow(
            episode_id=f"fallback_ep_{i:02d}",
            split="val" if i == len(anchors) - 1 else "train",
            source_tag="fallback",
            center_a=float(a0),
            x_in=x_in, z_in=z_in, r_in=r_in, g_in=g_in, b_in=b_in,
            vx=vx, vy=vy, vz=vz,
            target_next=np.vstack([luma[1:], luma[-1:]]),
        ))
    return episodes


# ---------------------------------------------------------------------------
# 4. Near-Neighbor & Non-Neighbor Pair Builder + Training
# ---------------------------------------------------------------------------
def build_neighbor_pairs(episodes: list[EpisodeWindow]) -> list[tuple[int, int, float]]:
    pairs: list[tuple[int, int, float]] = []
    m = len(episodes)
    for i in range(m):
        for j in range(i + 1, m):
            same_split = episodes[i].split == episodes[j].split
            same_source = episodes[i].source_tag == episodes[j].source_tag
            delta_a = abs(episodes[i].center_a - episodes[j].center_a)
            if same_split and same_source and delta_a < 2.0:
                pairs.append((i, j, 1.0))
            elif (not same_split) or (not same_source) or delta_a > 6.0:
                pairs.append((i, j, -1.0))
    return pairs


def compute_rgb_luminance_gate(psi_prev: np.ndarray, psi_curr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    d_i = np.linalg.norm(psi_curr - psi_prev, axis=-1)
    span = d_i.max() - d_i.min()
    if span < eps:
        return np.zeros_like(d_i)
    return (d_i - d_i.min()) / (span + eps)


def compute_soma_drive(
    w: np.ndarray,
    theta: np.ndarray,
    bias: float,
    ep: EpisodeWindow,
    t: int,
    lam: np.ndarray,
) -> float:
    n_seg = ep.x_in.shape[1]
    spatial = float(np.mean(w * ep.x_in[t] * ep.z_in[t]))
    rgb = float(np.mean((lam ** 3) * ep.r_in[t] * ep.g_in[t] * ep.b_in[t]))
    ang_vel = float(np.mean(theta) + np.mean(ep.vx[t] * ep.vy[t] * ep.vz[t]))
    return float(np.tanh(spatial + rgb + ang_vel + bias) * 2.0)


def train_neuron_and_addresses(
    episodes: list[EpisodeWindow],
    epochs: int = 25,
    lr_w: float = 1e-2,
    lr_a: float = 5e-2,
    v_th: float = 0.55,
    target_rate: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, float, list[float]]:
    n_seg = episodes[0].x_in.shape[1]
    rng = np.random.default_rng(42)
    w = rng.normal(0.05, 0.02, n_seg)
    theta = rng.normal(0.0, 0.01, n_seg)
    bias = -0.5
    addrs = np.array([ep.center_a for ep in episodes], dtype=np.float64)
    pairs = build_neighbor_pairs(episodes)

    losses: list[float] = []
    eps_fd = 1e-2

    for _ in range(epochs):
        total_loss = 0.0

        for i, j, y_pair in pairs:
            sim = phase_cosine_similarity(addrs[i], addrs[j])
            target_sim = 0.85 if y_pair > 0 else -0.15
            grad_sim = 2.0 * (sim - target_sim)

            d_sim_di = (
                phase_cosine_similarity(addrs[i] + eps_fd, addrs[j])
                - phase_cosine_similarity(addrs[i] - eps_fd, addrs[j])
            ) / (2.0 * eps_fd)
            d_sim_dj = (
                phase_cosine_similarity(addrs[i], addrs[j] + eps_fd)
                - phase_cosine_similarity(addrs[i], addrs[j] - eps_fd)
            ) / (2.0 * eps_fd)

            addrs[i] -= lr_a * grad_sim * d_sim_di
            addrs[j] -= lr_a * grad_sim * d_sim_dj
            total_loss += (sim - target_sim) ** 2

        grad_w = np.zeros_like(w)
        grad_bias = 0.0
        for idx, ep in enumerate(episodes):
            t_len = ep.x_in.shape[0]
            a_t = addrs[idx] + np.linspace(-3.5, 3.5, n_seg)
            psi_t = torus_retraction(embed_manifold_segment(a_t, RIEMANN_ZEROS))
            u_prev = 0.0
            spk_prev = 0
            rates = []

            for t in range(t_len):
                psi_prev = psi_t.copy()
                a_t, psi_t = riemannian_descent_step(a_t, psi_prev, RIEMANN_ZEROS)
                lam = compute_rgb_luminance_gate(psi_prev, psi_t)

                drive = compute_soma_drive(w, theta, bias, ep, t, lam)
                u_t = 0.65 * u_prev * (1.0 - spk_prev) + 0.35 * drive
                y_hat = 1.0 / (1.0 + np.exp(-np.clip(u_t, -20.0, 20.0)))
                spk_prev = 1 if u_t >= v_th else 0
                rates.append(y_hat)
                u_prev = u_t

                err = y_hat - float(np.mean(ep.target_next[t]))
                grad_w += 0.35 * err * (ep.x_in[t] * ep.z_in[t]) / t_len
                grad_bias += 0.35 * err / t_len

            rate_err = float(np.mean(rates)) - target_rate
            grad_bias += 0.2 * rate_err
            total_loss += 0.5 * (rate_err ** 2)

        w -= lr_w * np.clip(grad_w, -1.0, 1.0)
        bias -= lr_w * float(np.clip(grad_bias, -1.0, 1.0))
        losses.append(total_loss / max(1, len(episodes)))

    for ep, a_opt in zip(episodes, addrs):
        ep.center_a = float(a_opt)

    return w, theta, bias, losses


# ---------------------------------------------------------------------------
# 5. Infinite-Address Skill Memory & Rollout
# ---------------------------------------------------------------------------
class RiemannAddressMemory:
    def __init__(self, gammas: np.ndarray = RIEMANN_ZEROS):
        self.gammas = gammas
        self.records: list[tuple[str, float, np.ndarray, np.ndarray, float]] = []

    def write(self, label: str, a_addr: float, surface: np.ndarray, spike_rate: float):
        sig = np.asarray(phase_signature(a_addr, self.gammas)).reshape(-1)
        self.records.append((label, float(a_addr), sig, surface, float(spike_rate)))

    def query(self, a_query: float, top_k: int = 2):
        if not self.records:
            return []
        q = np.asarray(phase_signature(a_query, self.gammas)).reshape(-1)
        q_norm = np.linalg.norm(q) + 1e-12
        scored = []
        for rec in self.records:
            sig_1d = np.asarray(rec[2]).reshape(-1)
            sim = float(np.real(np.vdot(q, sig_1d)) / (q_norm * (np.linalg.norm(sig_1d) + 1e-12)))
            scored.append((sim, rec))
        scored.sort(reverse=True, key=lambda x: x[0])
        return scored[:top_k]

    def similarity_matrix(self) -> np.ndarray:
        if not self.records:
            return np.zeros((0, 0), dtype=np.float64)
        sigs = np.stack([np.asarray(r[2]).reshape(-1) for r in self.records], axis=0)
        norms = np.linalg.norm(sigs, axis=-1, keepdims=True) + 1e-12
        u = sigs / norms
        return np.real(u @ u.conj().T)


def rollout_episode(
    ep: EpisodeWindow,
    memory: RiemannAddressMemory,
    w: np.ndarray,
    theta: np.ndarray,
    bias: float,
    v_th: float = 0.55,
):
    t_len, n_seg = ep.x_in.shape
    a_t = ep.center_a + np.linspace(-3.5, 3.5, n_seg)
    psi_t = torus_retraction(embed_manifold_segment(a_t, RIEMANN_ZEROS))

    neighbors = memory.query(ep.center_a, top_k=1)
    prior_surface = neighbors[0][1][3] if neighbors else None

    surface, lambdas, u_hist, spikes = [], [], [], []
    u_prev = 0.0
    spk_prev = 0

    for t in range(t_len):
        psi_prev = psi_t.copy()
        a_t, psi_t = riemannian_descent_step(a_t, psi_prev, RIEMANN_ZEROS)
        if prior_surface is not None and t < len(prior_surface):
            psi_t = torus_retraction(0.82 * psi_t + 0.18 * prior_surface[t])

        lam = compute_rgb_luminance_gate(psi_prev, psi_t)
        drive = compute_soma_drive(w, theta, bias, ep, t, lam)
        u_t = 0.65 * u_prev * (1.0 - spk_prev) + 0.35 * drive
        spk = 1 if u_t >= v_th else 0

        surface.append(psi_t.copy())
        lambdas.append(lam)
        u_hist.append(u_t)
        spikes.append(spk)
        u_prev = u_t
        spk_prev = spk

    surf_arr = np.array(surface)
    lam_arr = np.array(lambdas)
    spk_arr = np.array(spikes)
    memory.write(ep.episode_id, ep.center_a, surf_arr, float(np.mean(spk_arr)))
    return surf_arr, lam_arr, np.array(u_hist), spk_arr


# ---------------------------------------------------------------------------
# 6. Visualization Dashboard
# ---------------------------------------------------------------------------
def plot_dashboard(memory: RiemannAddressMemory, surf, lam, u_hist, spikes, losses, v_th=0.55):
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2)

    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    phi_grid = np.linspace(0, 2 * np.pi, 36)
    th_grid = np.linspace(0, 2 * np.pi, 18)
    PHI, TH = np.meshgrid(phi_grid, th_grid)
    TX = (R_MAJOR + R_MINOR_BOUND * np.cos(TH)) * np.cos(PHI)
    TY = (R_MAJOR + R_MINOR_BOUND * np.cos(TH)) * np.sin(PHI)
    TZ = R_MINOR_BOUND * np.sin(TH)
    ax1.plot_wireframe(TX, TY, TZ, color="slategray", alpha=0.10, lw=0.4)

    cmap_bg = plt.cm.tab20(np.linspace(0, 1, max(1, len(memory.records))))
    for idx, (_, _, _, bg_surf, _) in enumerate(memory.records[:-1]):
        col = cmap_bg[idx % len(cmap_bg)]
        # Spine curve so every episode reads clearly in 3D
        spine = bg_surf.mean(axis=1)
        ax1.plot(spine[:, 0], spine[:, 1], spine[:, 2], color=col, lw=1.6, alpha=0.8)
        if idx % 3 == 0:
            ax1.plot_surface(
                bg_surf[:, :, 0], bg_surf[:, :, 1], bg_surf[:, :, 2],
                color=col, rstride=3, cstride=6, alpha=0.22, edgecolor="none"
            )

    face_colors = plt.cm.inferno(np.clip(lam[:-1, :-1], 0.0, 1.0))
    ax1.plot_surface(
        surf[:, :, 0], surf[:, :, 1], surf[:, :, 2],
        facecolors=face_colors, rstride=1, cstride=1, alpha=0.95, edgecolor="none"
    )
    ax1.set_title(f"Manifold Surfaces in Torus (n={len(memory.records)})")
    ax1.set_xlabel("X"); ax1.set_ylabel("Y"); ax1.set_zlabel("Z")
    ax1.view_init(elev=28, azim=35)

    ax2 = fig.add_subplot(gs[0, 1])
    addrs = np.array([r[1] for r in memory.records], dtype=np.float64)
    labels = [r[0] for r in memory.records]
    a_min, a_max = float(addrs.min() - 3.0), float(addrs.max() + 3.0)
    a_grid = np.linspace(a_min, a_max, 3000)
    ax2.plot(a_grid, coherence_curve(a_grid), color="purple", lw=1.2, label="Windowed F(a)")
    addr_vals = coherence_curve(addrs)
    ax2.scatter(addrs, addr_vals, color="crimson", zorder=5, label="Episodes")
    label_stride = max(1, len(labels) // 6)
    for i, (lbl, a_val, f_val) in enumerate(zip(labels, addrs, addr_vals)):
        if i % label_stride == 0 or f_val > 0.5:
            ax2.annotate(lbl, (a_val, f_val), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7)
    ax2.set_title("Riemann Address Space & Coherence Peaks")
    ax2.set_xlabel("Coordinate a"); ax2.set_ylabel("Normalized F(a)")
    ax2.grid(True, alpha=0.3); ax2.legend()

    ax3 = fig.add_subplot(gs[1, 0])
    sim_mat = memory.similarity_matrix()
    im = ax3.imshow(sim_mat, cmap="magma", vmin=-0.2, vmax=1.0)
    tick_stride = max(1, len(labels) // 12)
    tick_idx = list(range(0, len(labels), tick_stride))
    ax3.set_xticks(tick_idx)
    ax3.set_xticklabels([labels[i] for i in tick_idx], rotation=35, ha="right", fontsize=8)
    ax3.set_yticks(tick_idx)
    ax3.set_yticklabels([labels[i] for i in tick_idx], fontsize=8)
    ax3.set_title("Harmonic Neighbor Similarity")
    fig.colorbar(im, ax=ax3, label="Phase Cosine Sim")

    ax4 = fig.add_subplot(gs[1, 1])
    steps = np.arange(1, len(u_hist) + 1)
    ax4.plot(steps, u_hist, color="black", lw=1.8, label="Membrane u(t)")
    ax4.axhline(v_th, color="crimson", ls="--", label=f"Threshold v_th={v_th}")
    spike_t = steps[spikes == 1]
    if len(spike_t):
        ax4.stem(
            spike_t,
            np.ones_like(spike_t) * (max(float(np.max(u_hist)), v_th) + 0.12),
            linefmt="tab:orange", markerfmt="o", basefmt=" ", label="Spikes"
        )
    ax4.set_title(f"Soma Response (Final Loss: {losses[-1]:.4f})")
    ax4.set_xlabel("Timestep t"); ax4.set_ylabel("Potential u(t)")
    ax4.grid(True, alpha=0.3); ax4.legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    refresh = os.environ.get("TMEM_REFRESH_CACHE", "0") == "1"
    episodes = load_fridge_episodes(refresh_cache=refresh)
    print(f"Loaded {len(episodes)} episodes (sources: {sorted({e.source_tag for e in episodes})})")

    w, theta, bias, losses = train_neuron_and_addresses(episodes, epochs=25)

    mem = RiemannAddressMemory()
    last_out = None
    for ep in episodes:
        last_out = rollout_episode(ep, mem, w, theta, bias)

    surf, lam, u_hist, spikes = last_out
    plot_dashboard(mem, surf, lam, u_hist, spikes, losses)