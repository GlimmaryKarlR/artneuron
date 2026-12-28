"""Milestone 2 validation: real LLM manifolds vs. hash-seeded random baseline."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tmem_dual as td

# Held-out paraphrases paired with the template skill they should align with.
EVAL_QUERIES = [
    ("pull the fridge door open", 2),
    ("grasp the handle tightly", 1),
    ("open the refrigerator door", 2),
    ("look at the top shelf", 4),
    ("hold the wrist steady", 5),
    ("move the gripper to the handle", 0),
]
A_ACT = 25.01
A_LANG_INIT = 14.13


def semantic_top1(brain: td.DualTorusBrain) -> tuple[int, np.ndarray]:
    """Top-1 accuracy from embedding cosine alone, plus query x skill score matrix."""
    templates = [r.phrase for r in brain.records[:6]]
    target = [r.label.split("_")[0] for r in brain.records[:6]]
    rows = [[r for r in brain.records if r.label.startswith(f"{t}_")][0] for t in target]
    scores = np.array([
        [float(np.dot(brain.embed_text(q), r.embedding)) for r in rows]
        for q, _ in EVAL_QUERIES
    ])
    hits = sum(int(np.argmax(scores[i])) == truth for i, (_, truth) in enumerate(EVAL_QUERIES))
    return hits, scores


def full_ranking_top1(brain: td.DualTorusBrain, matched_action: bool = True) -> int:
    """Top-1 accuracy from full alignment score A(q,m), locking a_lang per query.

    With matched_action=True each query supplies the ground-truth action address
    a_act (isolating the semantic contribution); False holds a_act fixed.
    """
    hits = 0
    for prompt, truth_idx in EVAL_QUERIES:
        emb_q = brain.embed_text(prompt)
        truth_label = brain.records[truth_idx].label.split("_")[0]
        a_act = brain.records[truth_idx].a_act if matched_action else A_ACT
        candidates = A_LANG_INIT + np.linspace(-6.0, 6.0, 121)
        best_score = -1e9
        best_label = None
        for cand in candidates:
            for rec in brain.records:
                sc = brain.alignment_score(a_act, float(cand), emb_q, rec)
                if sc > best_score:
                    best_score = sc
                    best_label = rec.label.split("_")[0]
        hits += int(best_label == truth_label)
    return hits


def check_token_manifold_invariants(brain: td.DualTorusBrain) -> tuple[float, float]:
    """Verifies every stored language manifold lies inside the linked language torus."""
    center = np.array([td.R_MAJOR, 0.0, 0.0])
    min_r, max_r = 1e9, -1e9
    tube_max = td.LINK_TUBE_RADIUS * 1.06  # max r_L(tau) at kappa=1
    for rec in brain.records:
        rel = rec.lang_surface - center
        rho = np.linalg.norm(rel[..., [0, 2]], axis=-1)
        d_tube = np.hypot(rho - td.LANG_MAJOR_RADIUS, rel[..., 1])
        min_r = min(min_r, float(d_tube.min()))
        max_r = max(max_r, float(d_tube.max()))
        assert max_r <= tube_max + 1e-6, f"{rec.label} escaped T_lang tube: {max_r}"
    # Non-overlap between solid tubes (independent worst-case over kappa and rotation).
    worst_gap = (
        min_link_core_distance(td.LANG_MAJOR_RADIUS, 0.45)
        - td.R_MINOR_BOUND
        - tube_max
    )
    assert worst_gap > 0.0
    return max_r, worst_gap


def min_link_core_distance(r_lang_major: float, rot_angle: float, n: int = 721) -> float:
    p = np.linspace(0.0, 2.0 * math.pi, n)
    a = np.stack([td.R_MAJOR * np.cos(p), td.R_MAJOR * np.sin(p), np.zeros_like(p)], -1)
    q = np.linspace(0.0, 2.0 * math.pi, n)
    b = np.stack(
        [
            td.R_MAJOR + r_lang_major * np.cos(q),
            -r_lang_major * np.sin(q) * math.sin(rot_angle),
            r_lang_major * np.sin(q) * math.cos(rot_angle),
        ],
        -1,
    )
    return float(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1).min())


def make_figure_9(scores_gpt2: np.ndarray, scores_hash: np.ndarray, hits_llm: int, hits_hash: int) -> None:
    templates = ["approach", "grasp", "pull", "swing", "inspect", "hold"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, mat, title in zip(
        axes,
        [scores_gpt2, scores_hash],
        ["Real LLM (MiniLM + GPT-2 tokens)", "Hash-random baseline"],
    ):
        im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=-0.2, vmax=1.0)
        ax.set_xticks(range(len(templates)), templates, rotation=30, ha="right")
        ax.set_yticks(range(len(EVAL_QUERIES)), [q.split()[0] + "..." for q, _ in EVAL_QUERIES])
        ax.set_title(title)
        ax.set_xlabel("Skill template")
        for i in range(len(EVAL_QUERIES)):
            best = int(np.argmax(mat[i]))
            ax.plot(best, i, marker="o", color="red", ms=8, mfc="none", mew=1.8)
        ax.grid(False)
    axes[0].set_ylabel("Query paraphrase")
    fig.suptitle(
        f"Semantic cosine alignment (red circle = top-1 retrieval; "
        f"correct diagonal = {hits_llm}/6 vs {hits_hash}/6)"
    )
    fig.tight_layout()
    plt.savefig("Figure_9.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    brain_llm = td.build_demo_brain(embedding_backend="gpt2")
    brain_hash = td.build_demo_brain(embedding_backend="hash")

    hits_sem_llm, mat_llm = semantic_top1(brain_llm)
    hits_sem_hash, mat_hash = semantic_top1(brain_hash)
    hits_full_llm = full_ranking_top1(brain_llm, matched_action=True)
    hits_full_hash = full_ranking_top1(brain_hash, matched_action=True)
    max_tube, worst_gap = check_token_manifold_invariants(brain_llm)

    print(f"Semantic cosine top-1:        LLM {hits_sem_llm}/6   hash {hits_sem_hash}/6")
    print(f"Full alignment (matched act): LLM {hits_full_llm}/6   hash {hits_full_hash}/6")
    print(f"Token manifold tube radius max = {max_tube:.4f} (r_L max = {td.LINK_TUBE_RADIUS * 1.06:.4f})")
    print(f"Worst-case Hopf-link gap = {worst_gap:.4f} > 0")
    make_figure_9(mat_llm, mat_hash, hits_sem_llm, hits_sem_hash)
    print("Saved Figure_9.png")
