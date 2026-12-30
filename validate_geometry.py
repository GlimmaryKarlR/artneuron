"""Milestone 4 validation: Hopf-link geometry, retraction invariants, and address sweep.

Checks the analytic and numerical claims in paper3.tex against tmem_dual.py:
  1. Hilbert embedding bound vs. action tube radius r_A.
  2. Solid-torus retraction invariants (boundedness, idempotence, radial projection,
     nonexpansiveness).
  3. Hopf-link clearance over the full (kappa, phi) box and the synchronized cycle,
     plus actual mesh surface separation and Gauss linking number.
  4. Interior shared ring position relative to both tubes.
  5. kappa(tau)/phi(tau) and numeric claims in paper3.tex vs. simulation output.
  6. Vectorized query_neighbors equivalence and speedup vs. the scalar sweep.
"""

from __future__ import annotations

import math
import re
import time
from pathlib import Path

import numpy as np

import tmem_dual as td
from paper3_figures import tube_clearance

PHI_0 = 0.45
N_SWEEP = 121
A_LANG_SPAN = 6.0


# ---------------------------------------------------------------------------
# Exact core-circle distance (1D reduction + golden-section refinement)
# ---------------------------------------------------------------------------
def core_distance_profile(psi: np.ndarray, rot_angle: float) -> np.ndarray:
    """Distance from each point of C_L(psi) to the action core circle C_A.

    For a point q with cylindrical radius rho and height z, the distance to the
    circle {(R_A cos a, R_A sin a, 0)} is sqrt((rho - R_A)^2 + z^2).
    """
    R_A, R_L = td.R_MAJOR, td.LANG_MAJOR_RADIUS
    c, s = np.cos(psi), np.sin(psi)
    rho = np.hypot(R_A + R_L * c, R_L * s * math.sin(rot_angle))
    z = R_L * s * math.cos(rot_angle)
    return np.hypot(rho - R_A, z)


def min_core_distance_exact(rot_angle: float, n_grid: int = 40001) -> float:
    psi = np.linspace(0.0, 2.0 * math.pi, n_grid, endpoint=False)
    d = core_distance_profile(psi, rot_angle)
    k = int(np.argmin(d))
    h = psi[1] - psi[0]
    lo, hi = psi[k] - h, psi[k] + h
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
    f1, f2 = core_distance_profile(np.array([x1]), rot_angle)[0], core_distance_profile(np.array([x2]), rot_angle)[0]
    for _ in range(80):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - gr * (hi - lo)
            f1 = core_distance_profile(np.array([x1]), rot_angle)[0]
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + gr * (hi - lo)
            f2 = core_distance_profile(np.array([x2]), rot_angle)[0]
    return float(min(d[k], f1, f2))


def min_core_distance_bruteforce(rot_angle: float, n: int = 1441) -> float:
    """Independent 2D check over both core circles."""
    p = np.linspace(0.0, 2.0 * math.pi, n)
    a = np.stack([td.R_MAJOR * np.cos(p), td.R_MAJOR * np.sin(p), np.zeros_like(p)], -1)
    q = np.linspace(0.0, 2.0 * math.pi, n)
    b = np.stack(
        [
            td.R_MAJOR + td.LANG_MAJOR_RADIUS * np.cos(q),
            -td.LANG_MAJOR_RADIUS * np.sin(q) * math.sin(rot_angle),
            td.LANG_MAJOR_RADIUS * np.sin(q) * math.cos(rot_angle),
        ],
        -1,
    )
    return float(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1).min())


def gauss_linking_number(rot_angle: float, n: int = 2000) -> float:
    """Gauss linking integral for C_A and C_L; +1 or -1 iff topologically linked."""
    p = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    a = np.stack([td.R_MAJOR * np.cos(p), td.R_MAJOR * np.sin(p), np.zeros_like(p)], -1)
    da = np.stack([-td.R_MAJOR * np.sin(p), td.R_MAJOR * np.cos(p), np.zeros_like(p)], -1)
    q = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    b = np.stack(
        [
            td.R_MAJOR + td.LANG_MAJOR_RADIUS * np.cos(q),
            -td.LANG_MAJOR_RADIUS * np.sin(q) * math.sin(rot_angle),
            td.LANG_MAJOR_RADIUS * np.sin(q) * math.cos(rot_angle),
        ],
        -1,
    )
    db = np.stack(
        [
            -td.LANG_MAJOR_RADIUS * np.sin(q),
            -td.LANG_MAJOR_RADIUS * np.cos(q) * math.sin(rot_angle),
            td.LANG_MAJOR_RADIUS * np.cos(q) * math.cos(rot_angle),
        ],
        -1,
    )
    dp = (2.0 * math.pi / n) ** 2
    total = 0.0
    step = 250  # chunk to bound memory (~250 x 2000 x 3)
    for i in range(0, n, step):
        r = a[i : i + step, None, :] - b[None, :, :]  # (s, n, 3)
        cross = np.cross(da[i : i + step, None, :], db[None, :, :])
        dist3 = np.linalg.norm(r, axis=-1) ** 3
        total += float(np.sum(np.einsum("ijk,ijk->ij", r, cross) / dist3))
    return total * dp / (4.0 * math.pi)


# ---------------------------------------------------------------------------
# Validation checks
# ---------------------------------------------------------------------------
def check_embedding_and_retraction() -> dict[str, float]:
    r_series = 0.35 / (1.0 - 0.4)
    a = np.linspace(-40.0, 40.0, 2001)
    psi = td.embed_manifold_segment(a)
    dev = np.hypot(np.hypot(psi[:, 0], psi[:, 1]) - td.R_MAJOR, psi[:, 2])
    bound = td.R_MINOR_BOUND
    assert dev.max() < r_series + 1e-9, (dev.max(), r_series)
    assert dev.max() < bound, "embedding escaped action tube before retraction"

    rng = np.random.default_rng(42)
    pts = np.stack(
        [
            td.R_MAJOR + rng.uniform(-2.0, 2.0, 3000),
            rng.uniform(-2.0, 2.0, 3000),
            rng.uniform(-2.0, 2.0, 3000),
        ],
        -1,
    )
    ret = td.torus_retraction(pts, td.R_MAJOR, td.R_MINOR_BOUND)
    dev_ret = np.hypot(np.hypot(ret[:, 0], ret[:, 1]) - td.R_MAJOR, ret[:, 2])
    dev_pts = np.hypot(np.hypot(pts[:, 0], pts[:, 1]) - td.R_MAJOR, pts[:, 2])
    assert dev_ret.max() <= td.R_MINOR_BOUND + 1e-9, dev_ret.max()
    assert np.allclose(td.torus_retraction(ret), ret, atol=1e-12), "retraction not idempotent"

    inside = dev_pts <= td.R_MINOR_BOUND
    assert np.allclose(ret[inside], pts[inside], atol=1e-12), "interior points were moved"

    # Radial projection in the (rho - R_A, z) half-plane: ratio of clamped coordinates is 1.
    d_rho_p, z_p = np.hypot(pts[:, 0], pts[:, 1]) - td.R_MAJOR, pts[:, 2]
    d_rho_r, z_r = np.hypot(ret[:, 0], ret[:, 1]) - td.R_MAJOR, ret[:, 2]
    clamped = dev_pts > td.R_MINOR_BOUND
    assert np.allclose(d_rho_r[clamped] / d_rho_p[clamped], z_r[clamped] / z_p[clamped], atol=1e-9)

    # Nonexpansiveness (projection onto a convex disk in the (rho, z) plane).
    shifted = pts + rng.normal(0.0, 0.1, pts.shape)
    assert np.linalg.norm(td.torus_retraction(shifted) - ret, axis=-1).max() <= (
        np.linalg.norm(shifted - pts, axis=-1).max() + 1e-9
    ), "retraction expanded distances"

    return {"embed_max_dev": float(dev.max()), "r_series": r_series, "retracted_max_dev": float(dev_ret.max())}


def check_hopf_link() -> dict[str, float]:
    # Exact 1D core distance vs. independent brute-force 2D computation.
    for rot in (0.0, 0.2, 0.45, -0.45):
        d1, d2 = min_core_distance_exact(rot), min_core_distance_bruteforce(rot)
        assert abs(d1 - d2) < 2e-5, (rot, d1, d2)  # grid discretization of brute-force check
    d0, d045 = min_core_distance_exact(0.0), min_core_distance_exact(PHI_0)
    assert abs(d0 - td.LANG_MAJOR_RADIUS) < 1e-9, d0

    def exact_clearance(kappa: float, rot_angle: float) -> float:
        r_tube = td.LINK_TUBE_RADIUS * (0.90 + 0.16 * kappa)
        r_maj = max(td.LANG_MAJOR_RADIUS, td.R_MINOR_BOUND + r_tube + td.LINK_CLEARANCE)
        return min_core_distance_exact(rot_angle, n_grid=4001) - td.R_MINOR_BOUND - r_tube

    # Figure-7 clearance (361-point brute force) agrees with the exact 1D reduction.
    assert abs(tube_clearance(1.0, PHI_0) - exact_clearance(1.0, PHI_0)) < 3e-4  # 361-point grid

    # Full independent (kappa, phi) box.
    kappas = np.linspace(0.0, 1.0, 41)
    rots = np.linspace(-PHI_0, PHI_0, 181)
    worst_gap, worst_at = 1e9, (0.0, 0.0)
    for k in kappas:
        for ang in rots:
            g = exact_clearance(float(k), float(ang))
            if g < worst_gap:
                worst_gap, worst_at = g, (float(k), float(ang))
    assert worst_gap > 0.0, worst_at
    assert abs(worst_at[0] - 1.0) < 1e-9 and abs(abs(worst_at[1]) - PHI_0) < 1e-9, worst_at

    # Synchronized kappa(tau), phi(tau) cycle.
    taus = np.linspace(0.0, 1.0, 181)
    sync_gaps = np.array([
        exact_clearance(0.5 * (1.0 - math.cos(2.0 * math.pi * t)), PHI_0 * math.sin(2.0 * math.pi * t))
        for t in taus
    ])
    assert sync_gaps.min() > 0.0
    # Worst gap with phi=0 occurs at kappa=1; the synchronized cycle attains it at tau=0.5.
    gap_at_zero_rot = exact_clearance(1.0, 0.0)
    assert abs(sync_gaps[np.argmin(np.abs(taus - 0.5))] - gap_at_zero_rot) < 1e-9

    # Actual mesh surface separation at a few cycle phases (not just core circles).
    phi = np.linspace(0.0, 2.0 * math.pi, 40, endpoint=False)
    theta = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    PHI, TH = np.meshgrid(phi, theta)
    act_surf = np.stack(
        [
            (td.R_MAJOR + td.R_MINOR_BOUND * np.cos(TH)) * np.cos(PHI),
            (td.R_MAJOR + td.R_MINOR_BOUND * np.cos(TH)) * np.sin(PHI),
            td.R_MINOR_BOUND * np.sin(TH),
        ],
        -1,
    ).reshape(-1, 3)
    surface_min = 1e9
    for t in np.linspace(0.0, 1.0, 25):
        k = 0.5 * (1.0 - math.cos(2.0 * math.pi * t))
        ang = PHI_0 * math.sin(2.0 * math.pi * t)
        LX, LY, LZ = td.linked_language_torus_mesh(breath_kappa=k, phase_rot=ang, n_phi=40, n_theta=16)
        lang_surf = np.stack([LX, LY, LZ], -1).reshape(-1, 3)
        d2 = np.sum((act_surf[:, None, :] - lang_surf[None, :, :]) ** 2, axis=-1)
        surface_min = min(surface_min, float(np.sqrt(d2.min())))
    assert surface_min > 0.0, surface_min

    # Gauss linking integral: topological Hopf link (|Lk| = 1).
    lk0, lk045 = gauss_linking_number(0.0), gauss_linking_number(PHI_0)
    assert abs(abs(lk0) - 1.0) < 1e-3 and abs(abs(lk045) - 1.0) < 1e-3, (lk0, lk045)

    return {
        "d_min_0": d0, "d_min_045": d045,
        "worst_gap": worst_gap, "sync_min_gap": float(sync_gaps.min()),
        "gap_zero_rot": gap_at_zero_rot, "surface_min_dist": surface_min,
        "linking_number": lk0,
    }


def check_shared_ring() -> dict[str, float]:
    ring = td.interior_shared_ring()
    center = np.array([td.R_MAJOR, 0.0, 0.0])
    rel = ring - center
    radii = np.linalg.norm(rel, axis=-1)
    r_shared = min(td.LANG_MAJOR_RADIUS, 0.52 * td.R_MAJOR)
    assert np.allclose(radii, r_shared, atol=1e-9), radii.min()

    # Constant distance r_shared from the action core circle (C_A closest point (R_A,0,0)).
    ca = np.stack([td.R_MAJOR * np.cos(np.linspace(0, 2 * math.pi, 721)),
                   td.R_MAJOR * np.sin(np.linspace(0, 2 * math.pi, 721)),
                   np.zeros(721)], -1)
    d_act = np.linalg.norm(ring[:, None, :] - ca[None, :, :], axis=-1).min()
    assert abs(d_act - r_shared) < 1e-3, d_act
    assert d_act > td.R_MINOR_BOUND, "shared ring entered T_act"

    # Offset from T_lang core circle stays inside r_L(kappa) for every rotation.
    r_tube_min = td.LINK_TUBE_RADIUS * 0.90
    for rot in np.linspace(-PHI_0, PHI_0, 19):
        tilted = td.interior_shared_ring(phase_rot=float(rot))
        rel_t = tilted - center
        # Core circle of T_lang at this rotation: distance to tilted xz-plane circle
        psi = np.linspace(0.0, 2.0 * math.pi, 721)
        core = np.stack(
            [
                td.R_MAJOR + td.LANG_MAJOR_RADIUS * np.cos(psi),
                -td.LANG_MAJOR_RADIUS * np.sin(psi) * math.sin(rot),
                td.LANG_MAJOR_RADIUS * np.sin(psi) * math.cos(rot),
            ],
            -1,
        )
        d_lang = np.linalg.norm(tilted[:, None, :] - core[None, :, :], axis=-1).min()
        assert d_lang < r_tube_min, (rot, d_lang, r_tube_min)
        d_act_rot = np.linalg.norm(tilted[:, None, :] - ca[None, :, :], axis=-1).min()
        assert d_act_rot > td.R_MINOR_BOUND
    assert not np.allclose(td.interior_shared_ring(r_shared=1.5), ring), "r_shared parameter ignored"
    return {"r_shared": r_shared, "offset_from_lang_core": td.LANG_MAJOR_RADIUS - r_shared, "d_to_act_core": d_act}


def check_paper_consistency(geo: dict[str, float], ring: dict[str, float]) -> dict[str, float]:
    tex = re.sub(r"\s+", " ", Path(__file__).resolve().with_name("paper3.tex").read_text())
    for snippet in [
        r"\kappa(\tau) &= \tfrac{1}{2}\big(1 + \sin(2\pi\tau - \tfrac{\pi}{2})\big)"
        r" = \tfrac{1}{2}\big(1 - \cos(2\pi\tau)\big),",
        r"\varphi(\tau) &= \varphi_0 \sin(2\pi\tau), \qquad \varphi_0 = 0.45~\text{rad}",
    ]:
        assert snippet in tex, f"paper3.tex missing expected equation: {snippet}"

    taus = np.linspace(0.0, 1.0, 181)
    paper_k = 0.5 * (1.0 + np.sin(2.0 * np.pi * taus - 0.5 * math.pi))
    code_k = 0.5 * (1.0 - np.cos(2.0 * np.pi * taus))
    assert np.max(np.abs(paper_k - code_k)) < 1e-12

    brain = td.build_demo_brain(embedding_backend="hash")
    sim = td.compute_coupled_states(brain, "pull the fridge door open", 25.01, 14.13, frames=181)
    assert np.max(np.abs(np.asarray(sim["breath_seq"]) - code_k)) < 1e-12
    assert np.max(np.abs(np.asarray(sim["rot_seq"]) - PHI_0 * np.sin(2.0 * np.pi * taus))) < 1e-12

    # Numeric claims quoted in paper3.tex.
    claims = {
        "d_min(2.35, 0.45) \\approx 2.096": (geo["d_min_045"], 2.096, 0.002),
        "min gap \\approx 0.057": (geo["worst_gap"], 0.057, 0.002),
        "synchronized ... \\approx 0.106": (geo["sync_min_gap"], 0.106, 0.002),
        "\\ge 0.31 at zero rotation": (geo["gap_zero_rot"], 0.31, 0.002),
        "r_{\\mathrm{shared}} = \\min(R_L, 0.52 R_A) = 2.08": (2.08, ring["r_shared"], 1e-9),
    }
    for phrase, (val, expected, tol) in claims.items():
        assert abs(val - expected) <= tol, (phrase, val, expected)
    return {"kappa_identity_max_err": float(np.max(np.abs(paper_k - code_k)))}


def scalar_query_neighbors(brain: td.DualTorusBrain, prompt: str, a_act: float, a_lang_init: float, top_k: int = 3):
    """Reference scalar sweep matching the pre-vectorization implementation."""
    emb_q = brain.embed_text(prompt)
    candidates = a_lang_init + np.linspace(-6.0, 6.0, N_SWEEP)
    best_a, best_val = float(a_lang_init), -1e9
    for cand in candidates:
        score = max(brain.alignment_score(a_act, float(cand), emb_q, r) for r in brain.records)
        if score > best_val:
            best_val, best_a = score, float(cand)
    scored = sorted(
        ((brain.alignment_score(a_act, best_a, emb_q, r), r) for r in brain.records),
        key=lambda x: x[0],
        reverse=True,
    )
    return best_a, scored[:top_k]


def check_vectorized_sweep() -> dict[str, float]:
    brain = td.build_demo_brain(embedding_backend="hash")
    for prompt, a_act in [("pull the fridge door open", 25.01), ("hold the wrist steady", 14.13)]:
        a_ref, ref = scalar_query_neighbors(brain, prompt, a_act, 14.13)
        a_vec, vec = brain.query_neighbors(prompt, a_act, 14.13)
        assert abs(a_ref - a_vec) < 1e-12, (a_ref, a_vec)
        assert len(ref) == len(vec)
        assert all(
            r[1].label == v[1].label and abs(r[0] - v[0]) < 1e-12
            for r, v in zip(ref, vec)
        ), "vectorized sweep differs from scalar reference"

    reps = 20
    t0 = time.perf_counter()
    for _ in range(reps):
        scalar_query_neighbors(brain, "pull the fridge door open", 25.01, 14.13)
    t_scalar = (time.perf_counter() - t0) / reps
    t0 = time.perf_counter()
    for _ in range(reps * 20):
        brain.query_neighbors("pull the fridge door open", 25.01, 14.13)
    t_vec = (time.perf_counter() - t0) / (reps * 20)
    assert t_vec < t_scalar
    return {"scalar_ms": t_scalar * 1e3, "vectorized_ms": t_vec * 1e3, "speedup": t_scalar / t_vec}


if __name__ == "__main__":
    emb = check_embedding_and_retraction()
    print(f"Embedding dev = {emb['embed_max_dev']:.4f} <= series bound {emb['r_series']:.4f}"
          f" < r_A = {td.R_MINOR_BOUND:.2f}; retraction max dev = {emb['retracted_max_dev']:.4f}")
    geo = check_hopf_link()
    print(f"Core distance d_min(0) = {geo['d_min_0']:.4f}, d_min(0.45) = {geo['d_min_045']:.4f}")
    print(f"Worst box gap = {geo['worst_gap']:.4f} | sync cycle gap = {geo['sync_min_gap']:.4f}"
          f" | zero-rot gap = {geo['gap_zero_rot']:.4f}")
    print(f"Mesh surface min distance = {geo['surface_min_dist']:.4f} | Gauss Lk = {geo['linking_number']:+.6f}")
    ring = check_shared_ring()
    print(f"Shared ring r = {ring['r_shared']:.2f} | offset from L core = {ring['offset_from_lang_core']:.2f}"
          f" | distance to A core = {ring['d_to_act_core']:.2f}")
    paper = check_paper_consistency(geo, ring)
    print(f"paper3.tex kappa/phi/numeric claims consistent (max err {paper['kappa_identity_max_err']:.1e})")
    perf = check_vectorized_sweep()
    print(f"query_neighbors: scalar {perf['scalar_ms']:.2f} ms -> vectorized {perf['vectorized_ms']:.3f} ms"
          f" ({perf['speedup']:.0f}x), identical results")
    print("ALL GEOMETRY & ADDRESS CHECKS PASSED")
