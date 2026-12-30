"""Face-level 3D tori from the CSV surface clouds in ``datacreated/``.

Each CSV row is one *face* on a torus at timestep ``t``::

    t, x, y, z, R, G, B, N_x, N_y, N_z, d, ath

where ``d`` is camera distance and ``ath`` is the polar angle of the surface
normal (angle theta of the deconstructed z vector).  The two fields are
time-dependent signals; their frame-to-frame deltas form the floating-point
label series anchored on the faces of the action torus.  Because consecutive
frames have different numbers of faces, every frame is resampled onto one
common ``(phi, theta)`` face grid sized to the largest frame ("highest
possible"), so corresponding faces can be differenced and aligned across time.

When labels match, ``align_faces_and_merge`` aligns faces across time, derives
the secondary torus spin (from ``delta_ath``) and eversion (from ``delta_d``),
and merges the two manifolds with an explicit non-overlap clamp to generate a
new combined manifold surface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

DATA_DIR = Path(__file__).resolve().parent / "datacreated"
CACHE_DIR = Path(__file__).resolve().parent / ".face_cache"
CAMERA_POS = np.array([21.285, -1.097, -13.605], dtype=np.float64)
COLUMNS = ["t", "x", "y", "z", "R", "G", "B", "N_x", "N_y", "N_z", "d", "ath"]


def load_raw_csv(path: str | Path) -> pd.DataFrame:
    """Read a torus CSV, dropping repeated header rows and coercing numerics."""
    df = pd.read_csv(path)
    df = df[df["t"].astype(str) != "t"].reset_index(drop=True)
    return df.apply(pd.to_numeric, errors="raise")


@dataclass
class TorusPose:
    center: np.ndarray
    axis: np.ndarray
    u: np.ndarray
    v: np.ndarray
    R: float
    r: float

    def surface_point(self, phi: np.ndarray, theta: np.ndarray) -> np.ndarray:
        rad = self.R + self.r * np.cos(theta)
        return (
            self.center[None, :]
            + rad[..., None] * (np.cos(phi)[..., None] * self.u + np.sin(phi)[..., None] * self.v)
            + (self.r * np.sin(theta))[..., None] * self.axis
        )


def fit_torus_pose(points: np.ndarray, horizontal: bool, max_sample: int = 900) -> TorusPose:
    """Least-squares torus surface fit to a single frame's face positions."""
    c0 = points.mean(axis=0)
    _, evecs = np.linalg.eigh(np.cov((points - c0).T))
    a0 = evecs[:, 0]
    if (a0[2] < 0) == horizontal:
        a0 = -a0
    t0 = math.acos(float(np.clip(a0[2], -1.0, 1.0)))
    p0 = math.atan2(a0[1], a0[0])
    q0 = np.r_[c0, t0, p0, 16.0, 7.4]
    sub = points[np.linspace(0, len(points) - 1, min(max_sample, len(points)), dtype=int)]

    def unpack(q: np.ndarray) -> TorusPose:
        c = q[:3]
        tilt, az, R, r = float(q[3]), float(q[4]), float(q[5]), float(q[6])
        a = np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)])
        tmp = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(a, tmp)
        u /= np.linalg.norm(u)
        v = np.cross(a, u)
        return TorusPose(c, a, u, v, R, r)

    def residual(q: np.ndarray) -> np.ndarray:
        pose = unpack(q)
        Q = sub - pose.center
        axial = Q @ pose.axis
        rho = np.hypot(Q @ pose.u, Q @ pose.v)
        return np.sqrt((rho - pose.R) ** 2 + axial**2) - pose.r

    sol = least_squares(residual, q0, max_nfev=90)
    return unpack(sol.x)


def toroidal_coords(points: np.ndarray, pose: TorusPose) -> tuple[np.ndarray, np.ndarray]:
    """Return toroidal angle phi and tube angle theta for each face."""
    Q = points - pose.center
    axial = Q @ pose.axis
    rho = np.hypot(Q @ pose.u, Q @ pose.v)
    phi = np.arctan2(Q @ pose.v, Q @ pose.u)
    theta = np.arctan2(axial, rho - pose.R)
    return phi, theta


class TorusFaceSeries:
    """Canonical ``(phi, theta)`` face grid with time-delta scalar labels."""

    def __init__(
        self,
        csv_path: str | Path,
        name: str,
        horizontal: bool,
        n_phi: int | None = None,
        n_theta: int | None = None,
        cache: bool = True,
    ):
        self.name = name
        self.csv_path = Path(csv_path)
        self.horizontal = horizontal
        df = load_raw_csv(self.csv_path)
        self.times = np.sort(df["t"].unique()).astype(int)
        raw = {int(t): df[df["t"] == t].reset_index(drop=True) for t in self.times}

        if n_phi is None or n_theta is None:
            max_faces = max(len(f) for f in raw.values())
            n_phi = n_phi or 96
            n_theta = n_theta or int(math.ceil(max_faces / n_phi))
        self.n_phi, self.n_theta = int(n_phi), int(n_theta)
        self.n_faces = self.n_phi * self.n_theta

        phi_g = np.linspace(-math.pi, math.pi, self.n_phi, endpoint=False)
        theta_g = np.linspace(-math.pi, math.pi, self.n_theta, endpoint=False)
        self.grid_phi, self.grid_theta = np.meshgrid(phi_g, theta_g, indexing="ij")
        self.grid_phi = self.grid_phi.ravel()
        self.grid_theta = self.grid_theta.ravel()
        target = self._param_embedding(self.grid_phi, self.grid_theta, 16.0, 7.4)

        self.poses: list[TorusPose] = []
        self.d = np.zeros((len(self.times), self.n_faces), dtype=np.float64)
        self.ath = np.zeros((len(self.times), self.n_faces), dtype=np.float64)
        self.rgb = np.zeros((len(self.times), self.n_faces, 3), dtype=np.float64)
        self.points = np.zeros((len(self.times), self.n_faces, 3), dtype=np.float64)
        self.normals = np.zeros((len(self.times), self.n_faces, 3), dtype=np.float64)

        for i, t in enumerate(self.times):
            f = raw[int(t)]
            pts = f[["x", "y", "z"]].to_numpy(dtype=np.float64)
            pose = fit_torus_pose(pts, horizontal)
            self.poses.append(pose)
            phi, theta = toroidal_coords(pts, pose)
            src = self._param_embedding(phi, theta, pose.R, pose.r)
            dist, idx = cKDTree(src).query(target, k=3)
            w = 1.0 / np.maximum(dist, 1e-6) ** 2
            w /= w.sum(axis=1, keepdims=True)
            for attr, out in [
                (f["d"].to_numpy(dtype=np.float64), self.d[i]),
                (f["ath"].to_numpy(dtype=np.float64), self.ath[i]),
                (f[["R", "G", "B"]].to_numpy(dtype=np.float64), self.rgb[i]),
                (pts, self.points[i]),
                (f[["N_x", "N_y", "N_z"]].to_numpy(dtype=np.float64), self.normals[i]),
            ]:
                vals = attr[idx]
                out[:] = np.einsum("ij,ijk->ik", w, vals) if vals.ndim == 3 else np.sum(w * vals, axis=1)
            nrm = np.linalg.norm(self.normals[i], axis=1, keepdims=True)
            self.normals[i] /= np.maximum(nrm, 1e-9)
            # Snap positions to the fitted surface so merged manifolds stay clean.
            self.points[i] = pose.surface_point(self.grid_phi, self.grid_theta)

        # Frame-to-frame deltas on corresponding faces (first frame has zero delta).
        self.delta_d = np.zeros_like(self.d)
        self.delta_ath = np.zeros_like(self.ath)
        self.delta_d[1:] = self.d[1:] - self.d[:-1]
        self.delta_ath[1:] = wrap_degrees(self.ath[1:] - self.ath[:-1])
        scale_d = float(np.std(self.delta_d[1:])) + 1e-9
        scale_a = float(np.std(self.delta_ath[1:])) + 1e-9
        self.z_delta_d = self.delta_d / scale_d
        self.z_delta_ath = self.delta_ath / scale_a
        # Combined floating-point label series anchored on each face.
        self.combined_label = 0.5 * (self.z_delta_d + self.z_delta_ath)
        self.label_magnitude = np.hypot(self.z_delta_d, self.z_delta_ath)

        if cache:
            self._save_cache()

    @staticmethod
    def _param_embedding(phi: np.ndarray, theta: np.ndarray, R: float, r: float) -> np.ndarray:
        return np.stack([R * np.cos(phi), R * np.sin(phi), r * np.cos(theta), r * np.sin(theta)], axis=-1)

    def _cache_path(self) -> Path:
        CACHE_DIR.mkdir(exist_ok=True)
        key = f"{self.name}_{self.n_phi}x{self.n_theta}.npz"
        return CACHE_DIR / key

    def _save_cache(self) -> None:
        np.savez_compressed(
            self._cache_path(),
            times=self.times,
            n_phi=self.n_phi,
            n_theta=self.n_theta,
            d=self.d,
            ath=self.ath,
            rgb=self.rgb,
            delta_d=self.delta_d,
            delta_ath=self.delta_ath,
            combined_label=self.combined_label,
        )

    @classmethod
    def from_cache(cls, csv_path: str | Path, name: str, horizontal: bool) -> "TorusFaceSeries | None":
        CACHE_DIR.mkdir(exist_ok=True)
        # Find any cached grid for this name.
        matches = sorted(CACHE_DIR.glob(f"{name}_*.npz"))
        if not matches:
            return None
        with np.load(matches[-1]) as data:
            obj = cls.__new__(cls)
            obj.name = name
            obj.csv_path = Path(csv_path)
            obj.horizontal = horizontal
            obj.times = data["times"]
            obj.n_phi = int(data["n_phi"])
            obj.n_theta = int(data["n_theta"])
            obj.n_faces = obj.n_phi * obj.n_theta
            phi_g = np.linspace(-math.pi, math.pi, obj.n_phi, endpoint=False)
            theta_g = np.linspace(-math.pi, math.pi, obj.n_theta, endpoint=False)
            obj.grid_phi, obj.grid_theta = np.meshgrid(phi_g, theta_g, indexing="ij")
            obj.grid_phi = obj.grid_phi.ravel()
            obj.grid_theta = obj.grid_theta.ravel()
            obj.d = data["d"]
            obj.ath = data["ath"]
            obj.rgb = data["rgb"]
            obj.delta_d = data["delta_d"]
            obj.delta_ath = data["delta_ath"]
            obj.z_delta_d = obj.delta_d / (float(np.std(obj.delta_d[1:])) + 1e-9)
            obj.z_delta_ath = obj.delta_ath / (float(np.std(obj.delta_ath[1:])) + 1e-9)
            obj.combined_label = 0.5 * (obj.z_delta_d + obj.z_delta_ath)
            obj.label_magnitude = np.hypot(obj.z_delta_d, obj.z_delta_ath)
            raw = load_raw_csv(csv_path)
            obj.poses = [
                fit_torus_pose(raw[raw["t"] == t][["x", "y", "z"]].to_numpy(dtype=np.float64), horizontal)
                for t in obj.times
            ]
            obj.points = np.stack([p.surface_point(obj.grid_phi, obj.grid_theta) for p in obj.poses])
            obj.normals = np.zeros((len(obj.times), obj.n_faces, 3))
            return obj

    def frame_index(self, t: int) -> int:
        return int(np.searchsorted(self.times, t))

    def label_at(self, t: int, phi: float, theta: float) -> float:
        """Floating-point combined label on the nearest face at timestep ``t``."""
        i = self.frame_index(t)
        q = self._param_embedding(np.array([phi]), np.array([theta]), 16.0, 7.4)[0]
        all_t = self._param_embedding(self.grid_phi, self.grid_theta, 16.0, 7.4)
        j = int(np.argmin(np.sum((all_t - q) ** 2, axis=1)))
        return float(self.combined_label[i, j])


def wrap_degrees(delta: np.ndarray) -> np.ndarray:
    return (np.asarray(delta) + 180.0) % 360.0 - 180.0


@dataclass
class FaceAlignment:
    """Result of aligning action/language faces on a matching label."""

    action_idx: np.ndarray
    lang_idx: np.ndarray
    label_score: float
    spin_rad: float
    eversion: float
    move: np.ndarray
    merged_surface: np.ndarray
    min_gap: float


def align_faces_and_merge(
    action: TorusFaceSeries,
    language: TorusFaceSeries,
    t: int,
    label_anchor: float | None = None,
    top_k: int = 64,
    clearance: float = 0.25,
) -> FaceAlignment:
    """Align faces across time by their combined floating-point labels.

    ``spin_rad`` is driven by ``delta_ath`` and ``eversion`` by ``delta_d`` on
    matched faces; the secondary faces are translated/rotated/everted until the
    non-overlap ``clearance`` is satisfied, then merged into a new manifold.
    """
    ia = min(action.frame_index(t), len(action.times) - 1)
    il = min(language.frame_index(t), len(language.times) - 1)
    la = action.combined_label[ia]
    ll = language.label_magnitude[il]

    if label_anchor is None:
        label_anchor = float(np.percentile(action.label_magnitude[ia], 90))
    # Rank action faces by closeness to the anchored label value.
    a_order = np.argsort(np.abs(action.combined_label[ia] - label_anchor))[:top_k]
    # Match each selected action face to a language face with the closest
    # combined delta signature (nearest-neighbour in (delta_d, delta_ath)).
    a_sig = np.stack([action.z_delta_d[ia, a_order], action.z_delta_ath[ia, a_order]], axis=-1)
    l_sig = np.stack([language.z_delta_d[il], language.z_delta_ath[il]], axis=-1)
    tree = cKDTree(l_sig)
    _, l_order = tree.query(a_sig, k=1)
    # Pairwise label agreement on the matched face set.
    matched = np.hypot(a_sig[:, 0] - l_sig[l_order, 0], a_sig[:, 1] - l_sig[l_order, 1])
    label_score = float(np.exp(-np.mean(matched) / 2.0))

    # Spin and eversion derive from the matched face-label deltas.
    spin_rad = float(np.mean(wrap_degrees(action.delta_ath[ia, a_order])) * math.pi / 180.0)
    eversion = float(np.clip(np.mean(language.z_delta_d[il, l_order]) / 3.0, -0.6, 0.6))

    A = action.points[ia, a_order].copy()
    L = language.points[il, l_order].copy()
    # Apply spin (around action axis) + eversion (tube radial scale) to language faces.
    axis = action.poses[ia].axis
    L = _rotate_about_axis(L, language.poses[il].center, axis, spin_rad)
    c_l = L.mean(axis=0)
    L = c_l + (L - c_l) * (1.0 + eversion)

    # Non-overlap merge: translate language patch away from action faces until
    # surface separation >= clearance, clamping to preserve Hopf-link structure.
    move = np.zeros(3, dtype=np.float64)
    direction = language.poses[il].center - action.poses[ia].center
    direction /= np.linalg.norm(direction) + 1e-9
    for _ in range(24):
        gap = _min_pair_distance(A, L + move)
        if gap >= clearance:
            break
        move += direction * max(0.05, clearance - gap + 0.02)
    L = L + move

    # Combined manifold = union of aligned faces plus the interpolated bridge
    # between nearest action/language matched pairs (no overlap by construction).
    bridge = 0.5 * (A + L)
    merged = np.concatenate([A, L, bridge], axis=0)
    return FaceAlignment(
        action_idx=a_order,
        lang_idx=l_order,
        label_score=label_score,
        spin_rad=spin_rad,
        eversion=eversion,
        move=move,
        merged_surface=merged,
        min_gap=float(_min_pair_distance(A, L)),
    )


def _rotate_about_axis(pts: np.ndarray, origin: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    a = axis / (np.linalg.norm(axis) + 1e-12)
    x = pts - origin
    c, s = math.cos(angle), math.sin(angle)
    return origin + x * c + np.cross(a, x) * s + a * (np.dot(x, a) * (1.0 - c))[:, None]


def _min_pair_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1).min())


class FaceTorusBridge:
    """Bridge between ``DualTorusBrain`` label addresses and CSV face manifolds.

    A matched ``a_act`` address is mapped onto the action torus surface as a
    floating-point combined label from the time-delta series.  Matching that
    label aligns action/language faces across time; ``delta_ath`` drives the
    language torus spin, ``delta_d`` drives its eversion, and the two face
    manifolds merge without overlapping into a new combined manifold.
    """

    def __init__(self, action: TorusFaceSeries | None = None, language: TorusFaceSeries | None = None):
        if action is None or language is None:
            # Use one common grid sized to the largest frame of either torus.
            n_phi = 96
            counts = [
                int(pd.read_csv(p, usecols=["t"]).query("t != 't'").groupby("t").size().max())
                for p in (DATA_DIR / "actiontori.csv", DATA_DIR / "LLMtori.csv")
            ]
            n_theta = int(math.ceil(max(counts) / n_phi))
            action_path, lang_path = DATA_DIR / "actiontori.csv", DATA_DIR / "LLMtori.csv"
            action = TorusFaceSeries.from_cache(action_path, "action", True)
            if action is None or (action.n_phi, action.n_theta) != (n_phi, n_theta):
                action = TorusFaceSeries(action_path, "action", True, n_phi=n_phi, n_theta=n_theta)
            language = TorusFaceSeries.from_cache(lang_path, "LLM", False)
            if language is None or (language.n_phi, language.n_theta) != (n_phi, n_theta):
                language = TorusFaceSeries(lang_path, "LLM", False, n_phi=n_phi, n_theta=n_theta)
        self.action = action
        self.language = language
        assert action.n_faces == language.n_faces, "face grids must match"

    @staticmethod
    def action_address_to_anchor(a_act: float, lo: float = 0.0, hi: float = 60.0) -> float:
        """Map an action address to the 0..1 anchor band of the combined label series."""
        return float(np.clip((a_act - lo) / max(hi - lo, 1e-9), 0.0, 1.0))

    def label_driven_alignment(
        self,
        a_act: float,
        t: int = 18,
        top_k: int = 64,
        clearance: float = 0.25,
    ) -> FaceAlignment:
        """Align faces by a label anchored on the action torus at ``a_act``."""
        ia, _ = self.frame_for_t(t)
        band = self.action_address_to_anchor(a_act)
        anchor = float(np.percentile(self.action.combined_label[ia], 5.0 + 90.0 * band))
        return align_faces_and_merge(
            self.action, self.language, t, label_anchor=anchor, top_k=top_k, clearance=clearance
        )

    def frame_for_t(self, t: int) -> tuple[int, int]:
        ia = min(self.action.frame_index(t), len(self.action.times) - 1)
        il = min(self.language.frame_index(t), len(self.language.times) - 1)
        return ia, il
