"""Robotic runtime for the ArtNueron interlocking action+language toroidal brain.

Runs a live (or file) video feed through the dual-torus brain and emits structured
JSON lines describing the locked language address, nearest semantic neighbors, soma
state, and a speakable action phrase. Designed for headless robotic deployment.

Examples:
  python3 artneuron_robot.py demo
  python3 artneuron_robot.py run --source 0
  python3 artneuron_robot.py run --source fridge_clip.mp4 --prompt "open the fridge"
  python3 artneuron_robot.py export-brain --out ./brain_package
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

import tmem_dual as td


@dataclass
class RuntimeConfig:
    source: str = "0"                  # camera index, video path, or RTSP/HTTP URL
    prompt: str = "observe the scene and describe the action"
    a_act_init: float = 25.01          # initial action-torus address anchor
    a_lang_init: float = 14.13         # initial language-torus search anchor
    window: int = 24                   # temporal frames per action surface
    segments: int = 48                 # spatial grid segments (matches fridge cache)
    stride: int = 4                    # run inference every N frames
    fps_limit: float = 10.0            # max capture rate
    embedding_backend: str = "gpt2"    # "gpt2" or "hash" (offline fallback)
    brain_path: str | None = None      # optional saved brain .npz package
    emit_every: int = 1                # emit every N inference steps
    max_frames: int = 0                # 0 = unlimited
    show: bool = False                 # display preview window (requires GUI)
    self_learn: bool = False           # record aligned combined responses online
    self_learn_min_score: float = 0.55 # min label-match score to self-learn
    self_learn_cooldown: int = 24      # frames between online skill writes
    max_self_learned: int = 64         # cap online records to bound package size


@dataclass
class RuntimeDecision:
    timestamp: float
    frame_index: int
    prompt: str
    a_act: float
    locked_a_lang: float
    top_score: float
    neighbors: list[str]
    top_label: str
    top_phrase: str
    soma_u: float
    spike: int
    firing_rate: float
    secondary_move: list[float]
    secondary_rot_deg: float
    secondary_eversion: float
    alignment: float
    generative_response: str
    self_learned_label: str | None = None


def _pool_rgb_frame(frame_rgb: np.ndarray, n_segments: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool an RGB frame (H,W,3) into N spatial segments (row-major grid)."""
    h, w, _ = frame_rgb.shape
    rows = max(1, int(np.floor(np.sqrt(n_segments))))
    cols = max(1, int(np.ceil(n_segments / rows)))
    r_ch = frame_rgb[..., 0].astype(np.float32) / 255.0
    g_ch = frame_rgb[..., 1].astype(np.float32) / 255.0
    b_ch = frame_rgb[..., 2].astype(np.float32) / 255.0
    r_out = np.zeros(n_segments, dtype=np.float32)
    g_out = np.zeros(n_segments, dtype=np.float32)
    b_out = np.zeros(n_segments, dtype=np.float32)
    idx = 0
    for rr in range(rows):
        y0 = (rr * h) // rows
        y1 = ((rr + 1) * h) // rows
        if y1 <= y0:
            y1 = min(h, y0 + 1)
        for cc in range(cols):
            if idx >= n_segments:
                break
            x0 = (cc * w) // cols
            x1 = ((cc + 1) * w) // cols
            if x1 <= x0:
                x1 = min(w, x0 + 1)
            r_out[idx] = float(np.mean(r_ch[y0:y1, x0:x1]))
            g_out[idx] = float(np.mean(g_ch[y0:y1, x0:x1]))
            b_out[idx] = float(np.mean(b_ch[y0:y1, x0:x1]))
            idx += 1
    return r_out, g_out, b_out


def _frame_to_surface(
    r_win: np.ndarray,
    g_win: np.ndarray,
    b_win: np.ndarray,
    a_center: float,
    gammas: np.ndarray = td.RIEMANN_ZEROS,
) -> np.ndarray:
    """Build a (T,N,3) action-torus surface from a rolling RGB window."""
    t_len, n_seg = r_win.shape
    luma = 0.299 * r_win + 0.587 * g_win + 0.114 * b_win
    luma_z = luma - luma.mean(axis=0, keepdims=True)
    # Temporal velocity proxy from frame-to-frame luminance change per segment.
    vel = np.zeros_like(luma)
    vel[1:] = np.diff(luma, axis=0)
    vel_z = vel - vel.mean(axis=0, keepdims=True)
    a_t = (
        a_center
        + np.linspace(-2.5, 2.5, n_seg)[None, :]
        + 2.0 * luma_z
        + 1.5 * vel_z
    )
    psi = td.embed_manifold_segment(a_t.ravel(), gammas, td.R_MAJOR, r_scale=0.35)
    psi = td.torus_retraction(psi, td.R_MAJOR, td.R_MINOR_BOUND)
    return psi.reshape(t_len, n_seg, 3)


_LAST_RUNTIME: "DualTorusRuntime | None" = None


class DualTorusRuntime:
    """Stateful video-to-decision runtime."""

    def __init__(self, config: RuntimeConfig):
        global _LAST_RUNTIME
        _LAST_RUNTIME = self
        self.config = config
        self.brain = self._load_or_build_brain()
        self.a_act = float(config.a_act_init)
        self.a_lang = float(config.a_lang_init)
        self._r: deque[np.ndarray] = deque(maxlen=config.window)
        self._g: deque[np.ndarray] = deque(maxlen=config.window)
        self._b: deque[np.ndarray] = deque(maxlen=config.window)
        self._frame_index = 0
        self._step_index = 0
        self._last_learn_frame = -10**9

    def _load_or_build_brain(self) -> td.DualTorusBrain:
        if self.config.brain_path:
            return load_brain_package(self.config.brain_path, self.config.embedding_backend)
        # Default: demo skills + real fridge-grounded skills when cache is present.
        brain = td.build_demo_brain(embedding_backend=self.config.embedding_backend)
        try:
            from fridge_grounding import build_grounded_brain

            grounded, _, _, _ = build_grounded_brain(embedding_backend=self.config.embedding_backend)
            # Merge grounded records; keep demo records as fallback vocabulary.
            seen = {r.label for r in brain.records}
            for rec in grounded.records:
                if rec.label not in seen:
                    brain.records.append(rec)
                    seen.add(rec.label)
            print(
                f"[artneuron] brain ready: {len(brain.records)} skills "
                f"({len(grounded.records)} grounded + {len(brain.records)-len(grounded.records)} demo)",
                file=sys.stderr,
            )
        except Exception as e:
            print(f"[artneuron] grounded brain unavailable ({e}); using demo brain only", file=sys.stderr)
        return brain

    def push_frame(self, frame_rgb: np.ndarray) -> RuntimeDecision | None:
        """Ingest one RGB frame; returns a decision when the window is ready and stride matches."""
        r, g, b = _pool_rgb_frame(frame_rgb, self.config.segments)
        self._r.append(r)
        self._g.append(g)
        self._b.append(b)
        self._frame_index += 1

        if len(self._r) < self.config.window:
            return None
        if (self._frame_index % max(1, self.config.stride)) != 0:
            return None

        self._step_index += 1
        if (self._step_index % max(1, self.config.emit_every)) != 0:
            return None

        r_win = np.stack(list(self._r), axis=0)
        g_win = np.stack(list(self._g), axis=0)
        b_win = np.stack(list(self._b), axis=0)
        surface = _frame_to_surface(r_win, g_win, b_win, self.a_act)

        # Use the live surface as the action candidate by scoring against known action anchors.
        # a_act is nudged toward the nearest known skill anchor for stable addressing.
        if self.brain.records:
            act_scores = td.phase_cosine_matrix([self.a_act], [r.a_act for r in self.brain.records])[0]
            nearest = self.brain.records[int(np.argmax(act_scores))]
            # Slow adaptation keeps address stable but allows drift over time.
            self.a_act = 0.95 * self.a_act + 0.05 * nearest.a_act

        # Query neighbors from existing records; on match, align the secondary torus.
        locked_a_lang, neighbors = self.brain.query_neighbors(
            self.config.prompt, self.a_act, self.a_lang, top_k=3
        )
        self.a_lang = locked_a_lang

        if not neighbors:
            return None
        top_score, top_rec = neighbors[0]

        # Move/rotate/evert the secondary torus toward the matched action/neighbor
        # manifolds, with explicit non-overlap clamping on the live action surface.
        pose = td.alignment_pose_for_match(self.brain, self.config.prompt, self.a_act, locked_a_lang)
        link_center = np.asarray(pose["link_center"], dtype=np.float64)
        move = np.asarray(pose["safe_offset"], dtype=np.float64)
        target_phase = float(pose["target_phase"])
        cycle = (self._step_index % 24) / 24.0
        eversion = math.sin(math.pi * cycle)  # 0 -> 1 -> 0
        rot = target_phase * (0.3 + 0.7 * eversion) + 0.45 * math.sin(2.0 * math.pi * cycle)
        kappa = 0.5 * (1.0 - math.cos(2.0 * math.pi * cycle))

        t = surface.shape[0]
        blended_lang = td._resample_surface(np.asarray(pose["blended_lang"]), t, surface.shape[1])
        lang_rot = td.rotate_points_x(blended_lang - link_center, rot)
        lang_rot = td.rotate_points_y(lang_rot, eversion * math.pi * 0.35)
        for scale in (1.0, 0.5, 0.0):
            cand = lang_rot + link_center + move * scale
            if td._torus_clearance_margin(surface[:t], cand) >= 0.06:
                lang_moved = cand
                move = move * scale
                break
        coupled = td.torus_retraction(
            (1.0 - 0.35 * kappa) * surface[:t] + 0.35 * kappa * lang_moved,
            R=td.R_MAJOR,
            r_max=td.R_MINOR_BOUND,
        )
        combined = 0.5 * surface[:t] + 0.5 * coupled
        align_score = float(1.0 / (1.0 + np.linalg.norm(surface[:t].mean(axis=(0, 1)) - lang_moved.mean(axis=(0, 1)))))

        # Single-step soma (stateless per decision for streaming robustness).
        disp = np.linalg.norm(surface[:t] - coupled, axis=-1)
        lam = disp / (np.max(disp) + 1e-8)
        lam_cube = float(np.mean(lam ** 3))
        drive = float(np.tanh(0.8 * top_score + 1.2 * kappa * lam_cube + 0.6 * align_score - 0.45) * 1.6)
        u = drive  # streaming steady-state proxy (compute_coupled_states integrates u over time)
        spike = int(u >= 0.55)
        firing = float(np.mean(lam_cube))

        generative_response = top_rec.phrase
        learned_label = None
        n_self = sum(1 for r in self.brain.records if r.label.startswith("self_learned__"))
        if (
            self.config.self_learn
            and top_score >= self.config.self_learn_min_score
            and spike
            and (self._frame_index - self._last_learn_frame) >= self.config.self_learn_cooldown
            and n_self < self.config.max_self_learned
        ):
            phrase = generative_response
            if self.brain.encoder is not None and hasattr(self.brain.encoder, "generate"):
                try:
                    gen_prompt = f"Robot task: {self.config.prompt}. Matched action: {top_rec.phrase}. Robot response:"
                    raw = self.brain.encoder.generate(
                        gen_prompt, max_new_tokens=16, temperature=0.75, top_k=40,
                        seed=len(self.brain.records) + 100,
                    )
                    cleaned = " ".join(
                        ln.strip() for ln in raw.splitlines()
                        if ln.strip() and not ln.strip().lower().startswith(("robot task:", "task:", "matched action:", "robot response:"))
                    )
                    cleaned = cleaned.split(".")[0].strip(" -:,")[:160]
                    if len(cleaned) >= 8:
                        phrase = cleaned
                except Exception:
                    pass
            learned_label = f"self_learned__{top_rec.label}__{len(self.brain.records):02d}"
            self.brain.add_skill(
                label=learned_label,
                phrase=phrase,
                a_act=self.a_act,
                a_lang=locked_a_lang,
                action_surface=surface[:t],
                lang_surface=lang_moved,
                spike_rate=float(spike),
                combined_surface=np.asarray(combined, dtype=np.float64),
            )
            self._last_learn_frame = self._frame_index
            generative_response = phrase

        return RuntimeDecision(
            timestamp=time.time(),
            frame_index=self._frame_index,
            prompt=self.config.prompt,
            a_act=round(self.a_act, 6),
            locked_a_lang=round(locked_a_lang, 6),
            top_score=round(float(top_score), 6),
            neighbors=[f"{r.label} ({s:.3f})" for s, r in neighbors],
            top_label=top_rec.label,
            top_phrase=top_rec.phrase,
            soma_u=round(u, 6),
            spike=spike,
            firing_rate=round(firing, 6),
            secondary_move=[round(float(x), 6) for x in move.tolist()],
            secondary_rot_deg=round(math.degrees(rot), 3),
            secondary_eversion=round(eversion, 6),
            alignment=round(align_score, 6),
            generative_response=generative_response,
            self_learned_label=learned_label,
        )


def _open_capture(source: str):
    try:
        import cv2
    except Exception as e:
        raise RuntimeError(
            "OpenCV is required for video capture. Install with: pip install opencv-python"
        ) from e
    src: int | str = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    return cap, cv2


def iter_video_frames(config: RuntimeConfig) -> Iterator[np.ndarray]:
    cap, cv2 = _open_capture(config.source)
    min_dt = 1.0 / max(config.fps_limit, 0.1)
    last = 0.0
    count = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                return
            now = time.time()
            if now - last < min_dt:
                continue
            last = now
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            yield frame_rgb
            count += 1
            if config.max_frames and count >= config.max_frames:
                return
    finally:
        cap.release()


def run_video(config: RuntimeConfig) -> Iterator[RuntimeDecision]:
    runtime = DualTorusRuntime(config)
    cap = None
    cv2 = None
    try:
        for frame_rgb in iter_video_frames(config):
            decision = runtime.push_frame(frame_rgb)
            if decision is not None:
                yield decision
    finally:
        if cap is not None:
            cap.release()


def run_demo(config: RuntimeConfig, steps: int = 12) -> Iterator[RuntimeDecision]:
    """Synthetic smoke test: generates moving RGB frames with no camera."""
    config.window = min(config.window, 12)
    config.stride = 1
    runtime = DualTorusRuntime(config)
    rng = np.random.default_rng(0)
    for i in range(max(steps, config.window + 4)):
        # Synthetic scene: a brightening patch moves across the frame.
        frame = np.full((96, 128, 3), 40, dtype=np.uint8)
        x0 = (i * 5) % 100
        frame[20:70, x0 : x0 + 20, 0] = 180
        frame[20:70, x0 : x0 + 20, 1] = 120 + i * 2 % 80
        frame[20:70, x0 : x0 + 20, 2] = 90
        frame = np.clip(frame.astype(np.int16) + rng.integers(-5, 6, frame.shape), 0, 255).astype(np.uint8)
        decision = runtime.push_frame(frame)
        if decision is not None:
            yield decision


def save_brain_package(brain: td.DualTorusBrain, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, rec in enumerate(brain.records):
        name = f"skill_{i:03d}.npz"
        np.savez_compressed(
            out / name,
            label=rec.label,
            phrase=rec.phrase,
            a_act=rec.a_act,
            a_lang=rec.a_lang,
            embedding=rec.embedding,
            action_surface=rec.action_surface,
            lang_surface=rec.lang_surface,
            spike_rate=rec.spike_rate,
            **({"combined_surface": rec.combined_surface} if rec.combined_surface is not None else {}),
        )
        manifest.append({"file": name, "label": rec.label, "phrase": rec.phrase})
    (out / "manifest.json").write_text(json.dumps({"skills": manifest}, indent=2))
    return out


def load_brain_package(path: str | Path, embedding_backend: str = "gpt2") -> td.DualTorusBrain:
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text())
    brain = td.DualTorusBrain(embedding_backend=embedding_backend)
    for item in manifest["skills"]:
        with np.load(root / item["file"], allow_pickle=False) as data:
            emb = data["embedding"]
            brain.records.append(
                td.SkillRecord(
                    label=str(data["label"]),
                    phrase=str(data["phrase"]),
                    a_act=float(data["a_act"]),
                    a_lang=float(data["a_lang"]),
                    embedding=emb,
                    action_surface=data["action_surface"],
                    lang_surface=data["lang_surface"],
                    spike_rate=float(data["spike_rate"]),
                    combined_surface=data["combined_surface"] if "combined_surface" in data else None,
                )
            )
    # If stored embeddings don't match the active encoder dimension, re-embed phrases.
    if brain.records and len(brain.records[0].embedding) != brain.dim:
        print(
            f"[artneuron] re-embedding {len(brain.records)} skills "
            f"({len(brain.records[0].embedding)}d -> {brain.dim}d)",
            file=sys.stderr,
        )
        for rec in brain.records:
            rec.embedding = brain.embed_text(rec.phrase)
    return brain


def _normalize_response(text: str, prompt: str) -> str:
    """Trim a generated continuation into a short response/phrase."""
    t = text.replace(prompt, "", 1) if text.startswith(prompt) else text
    t = t.strip()
    # Drop prompt-echo lines common with small GPT-2 models.
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    drop_prefixes = ("task:", "task label:", "short robot action response:", "response:")
    lines = [ln for ln in lines if not ln.lower().startswith(drop_prefixes)]
    t = " ".join(lines)
    t = " ".join(t.strip().split())
    for sep in [". ", "?", "!", ";", "\n"]:
        if sep in t:
            t = t.split(sep)[0].strip()
            break
    # Remove repeated trailing words (small-model degeneration).
    words = t.split()
    if len(words) > 6:
        dedup = []
        for w in words:
            if len(dedup) >= 2 and dedup[-1].lower() == w.lower() and dedup[-2].lower() == w.lower():
                continue
            dedup.append(w)
        words = dedup
    return " ".join(words)[:160].strip(" -:,")


def learn_task_responses(
    brain: td.DualTorusBrain,
    label: str,
    task: str,
    n_candidates: int = 6,
    keep: int = 3,
    max_new_tokens: int = 24,
    temperature: float = 0.8,
    a_act: float | None = None,
    a_lang: float | None = None,
    generator: Any = None,
) -> list[dict[str, object]]:
    """Generate candidate responses with the local LLM, rank them, and write top ones to T_lang.

    This is the online "prompt -> skim -> categorize/record" loop: the LLM produces
    candidates, but the brain keeps only responses that align with the task/label and
    stores them as language-torus manifolds anchored to an action address.
    """
    if generator is None and brain.encoder is None:
        raise RuntimeError("learn_task_responses requires embedding_backend='gpt2' or a ClaspOS generator")

    # Anchor near an existing same-label record when available.
    same = [r for r in brain.records if r.label.split("__")[0] == label or r.label == label]
    base_a_act = float(a_act if a_act is not None else (same[0].a_act if same else td.RIEMANN_ZEROS[len(brain.records) % len(td.RIEMANN_ZEROS)]))
    base_a_lang = float(a_lang if a_lang is not None else (same[0].a_lang if same else base_a_act + 2.2))

    prompt = f"Robot task: {task}. Robot response:"
    # Collect candidates from every configured ClaspOS provider, or from the
    # local GPT-2 encoder. Provenance is preserved so generated output is never
    # recorded as fresh ground truth for the same teaching cycle.
    merged: list[dict[str, Any]] = []
    if generator is not None:
        merged = generator.generate_candidates(prompt, n_candidates, temperature)
    else:
        for i in range(max(1, n_candidates)):
            raw = brain.encoder.generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature, top_k=40, seed=100 + i)
            cleaned = _normalize_response(raw, prompt)
            if len(cleaned) >= 8:
                merged.append({"text": cleaned, "provider": "distilgpt2", "provenance": "local:distilgpt2"})

    candidates: list[str] = []
    for item in merged:
        cleaned = _normalize_response(str(item.get("text") or ""), prompt)
        if len(cleaned) < 8:
            continue
        if cleaned.lower() in {c.lower() for c in candidates}:
            continue
        # Skip echoes of the task/prompt.
        if cleaned.lower() in task.lower() or task.lower() in cleaned.lower() and len(cleaned) < len(task) + 8:
            continue
        candidates.append(cleaned)

    task_emb = brain.embed_text(task)
    label_emb = brain.embed_text(label.replace("_", " "))
    provenance_by_text = {
        _normalize_response(str(item.get("text") or ""), prompt): item
        for item in merged
    }
    ranked = []
    for cand in candidates:
        emb = brain.embed_text(cand)
        sem_task = float(np.dot(task_emb, emb) / ((np.linalg.norm(task_emb) * np.linalg.norm(emb)) + 1e-12))
        sem_label = float(np.dot(label_emb, emb) / ((np.linalg.norm(label_emb) * np.linalg.norm(emb)) + 1e-12))
        # Penalize near-duplicates of existing records.
        dup = max((float(np.dot(emb, r.embedding) / ((np.linalg.norm(emb) * np.linalg.norm(r.embedding)) + 1e-12)) for r in brain.records), default=0.0)
        score = 0.65 * sem_task + 0.25 * sem_label - 0.20 * max(0.0, dup - 0.92)
        src = provenance_by_text.get(cand, {})
        ranked.append({
            "response": cand,
            "score": round(score, 6),
            "semantic_task": round(sem_task, 6),
            "duplicate": round(dup, 6),
            "provider": str(src.get("provider") or "unknown"),
            "provenance": str(src.get("provenance") or "local:unknown"),
        })
    ranked.sort(key=lambda x: float(x["score"]), reverse=True)

    kept = []
    for i, item in enumerate(ranked[: max(1, keep)]):
        resp = str(item["response"])
        rec_label = f"{label}__learned_{len(brain.records):02d}"
        a_act_i = base_a_act + 0.05 * i
        a_lang_i = base_a_lang + 0.08 * i
        lang_surface = brain.token_manifold(resp, a_lang_i, t_len=24, n_seg=20)
        # Action surface starts as a stable anchor around the task address; real video can replace it later.
        grid_a = a_act_i + np.linspace(-2.5, 2.5, 20)
        base_act = td.embed_manifold_segment(grid_a, td.RIEMANN_ZEROS, td.R_MAJOR, r_scale=0.35)
        act_surface = np.stack([
            td.torus_retraction(base_act + 0.10 * np.sin(0.25 * t + np.linspace(0, np.pi, 20))[:, None],
                                R=td.R_MAJOR, r_max=td.R_MINOR_BOUND)
            for t in range(24)
        ], axis=0)
        brain.add_skill(
            label=rec_label,
            phrase=resp,
            a_act=a_act_i,
            a_lang=a_lang_i,
            action_surface=act_surface,
            lang_surface=lang_surface,
            spike_rate=0.0,
        )
        kept.append({**item, "label": rec_label, "a_act": round(a_act_i, 6), "a_lang": round(a_lang_i, 6)})
    return kept


def _emit_jsonl(decisions: Iterator[RuntimeDecision]) -> int:
    n = 0
    for d in decisions:
        line = json.dumps(asdict(d), ensure_ascii=False)
        try:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
        except BrokenPipeError:
            try:
                sys.stdout = open(os.devnull, "w")
            except Exception:
                pass
            return n
        n += 1
    return n


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="artneuron-robot", description="ArtNueron robotic video runtime")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--prompt", default=RuntimeConfig.prompt)
        sp.add_argument("--window", type=int, default=RuntimeConfig.window)
        sp.add_argument("--segments", type=int, default=RuntimeConfig.segments)
        sp.add_argument("--stride", type=int, default=RuntimeConfig.stride)
        sp.add_argument("--fps-limit", type=float, default=RuntimeConfig.fps_limit)
        sp.add_argument("--backend", choices=["gpt2", "hash", "clasp"], default=RuntimeConfig.embedding_backend)
        sp.add_argument("--clasp-url", default="http://127.0.0.1:3000", help="ClaspOS active gateway URL for --backend clasp")
        sp.add_argument("--brain", default=None, help="Path to exported brain package directory")
        sp.add_argument("--max-frames", type=int, default=0)
        sp.add_argument("--self-learn", action="store_true", help="Record aligned combined responses online")
        sp.add_argument("--self-learn-min-score", type=float, default=RuntimeConfig.self_learn_min_score)
        sp.add_argument("--self-learn-cooldown", type=int, default=RuntimeConfig.self_learn_cooldown)
        sp.add_argument("--brain-out", default=None, help="Save the (possibly self-learned) brain package here on exit")

    run = sub.add_parser("run", help="Run on a camera index / video file / stream URL")
    run.add_argument("--source", default="0")
    add_common(run)

    demo = sub.add_parser("demo", help="Run on synthetic frames (no camera needed)")
    demo.add_argument("--steps", type=int, default=16)
    add_common(demo)

    export = sub.add_parser("export-brain", help="Export a brain package for offline robot boot")
    export.add_argument("--out", required=True)
    export.add_argument("--backend", choices=["gpt2", "hash", "clasp"], default="gpt2")
    export.add_argument("--include-grounded", action="store_true", default=True)

    viz = sub.add_parser("viz-brain", help="Render stored skill manifolds placed on the two tori")
    viz.add_argument("--backend", choices=["gpt2", "hash", "clasp"], default="hash")
    viz.add_argument("--brain", default=None, help="Path to exported brain package directory")
    viz.add_argument("--out", default="brain_manifolds.png")
    viz.add_argument("--max-skills", type=int, default=24)
    viz.add_argument("--show", action="store_true")

    learn = sub.add_parser("learn", help="Prompt local LLM, rank responses, and record them on the language torus")
    learn.add_argument("--label", required=True, help="Task/action label anchor")
    learn.add_argument("--task", required=True, help="Task description / prompt to respond to")
    learn.add_argument("--n", type=int, default=6, help="Number of candidate responses to generate")
    learn.add_argument("--keep", type=int, default=3, help="Top responses to record")
    learn.add_argument("--backend", choices=["gpt2", "clasp"], default="gpt2")
    learn.add_argument("--clasp-url", default="http://127.0.0.1:3000", help="ClaspOS active gateway URL for --backend clasp")
    learn.add_argument("--brain", default=None, help="Existing brain package to extend")
    learn.add_argument("--out", required=True, help="Output brain package directory")
    learn.add_argument("--max-new-tokens", type=int, default=24)
    learn.add_argument("--temperature", type=float, default=0.8)
    learn.add_argument("--a-act", type=float, default=None)
    learn.add_argument("--a-lang", type=float, default=None)

    align = sub.add_parser("align", help="On label match, move/rotate/evert secondary torus and record a self-learned response")
    align.add_argument("--prompt", required=True, help="Task/prompt used to find matching label/manifolds")
    align.add_argument("--a-act", type=float, required=True, help="Action address on main toroid")
    align.add_argument("--a-lang", type=float, default=14.13, help="Initial language address")
    align.add_argument("--backend", choices=["gpt2", "hash", "clasp"], default="hash")
    align.add_argument("--brain", default=None, help="Existing brain package to extend")
    align.add_argument("--out", required=True, help="Output brain package directory")
    align.add_argument("--frames", type=int, default=48)
    align.add_argument("--face-tori", action="store_true", help="Derive spin/eversion from CSV face-label time deltas")
    align.add_argument("--t", type=int, default=18, help="CSV timestep for face-label alignment")
    align.add_argument("--viz", action="store_true", help="Render the alignment GIF (automatic with --face-tori)")
    align.add_argument("--no-viz", action="store_true", help="Skip rendering even with --face-tori")
    align.add_argument("--gif", default="face_tori_alignment.gif", help="Output GIF path for align --viz")
    align.add_argument("--stride", type=int, default=3, help="Face subsampling stride for align --viz")
    align.add_argument("--fps", type=int, default=6, help="GIF frame rate for align --viz")

    faces = sub.add_parser("viz-faces", help="Render the 3D CSV face tori with label-driven spin/eversion and merge")
    faces.add_argument("--a-act", type=float, default=25.01, help="Action address anchored on the action torus surface")
    faces.add_argument("--t", type=int, default=None, help="Single CSV timestep to render (default: all 32)")
    faces.add_argument("--out", default="face_tori_alignment.gif")
    faces.add_argument("--stride", type=int, default=2, help="Face subsampling stride (higher = faster)")
    faces.add_argument("--fps", type=int, default=6)
    faces.add_argument("--backend", choices=["gpt2", "hash", "clasp"], default="hash")
    faces.add_argument("--prompt", default="pull the fridge door open")
    faces.add_argument("--show", action="store_true")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "export-brain":
        brain = td.build_demo_brain(embedding_backend=args.backend)
        if args.include_grounded:
            try:
                from fridge_grounding import build_grounded_brain

                grounded, _, _, _ = build_grounded_brain(embedding_backend=args.backend)
                brain.records.extend(grounded.records)
            except Exception as e:
                print(f"[artneuron] grounded skills not included: {e}", file=sys.stderr)
        out = save_brain_package(brain, args.out)
        print(f"Exported {len(brain.records)} skills to {out}")
        return 0

    if args.cmd == "viz-brain":
        brain = load_brain_package(args.brain, embedding_backend=args.backend) if args.brain else td.build_demo_brain(embedding_backend=args.backend)
        if not args.brain:
            try:
                from fridge_grounding import build_grounded_brain
                grounded, _, _, _ = build_grounded_brain(embedding_backend=args.backend)
                seen = {r.label for r in brain.records}
                brain.records.extend([r for r in grounded.records if r.label not in seen])
            except Exception as e:
                print(f"[artneuron] grounded skills not included: {e}", file=sys.stderr)
        td.visualize_skill_manifolds(brain, save_path=args.out, show_window=args.show, max_skills=args.max_skills)
        return 0

    if args.cmd == "learn":
        generator = None
        embed_backend = args.backend
        if args.backend == "clasp":
            from clasp_generator import ClaspGenerator
            generator = ClaspGenerator(args.clasp_url)
            # Hash embeddings keep manifold construction fast and fully local;
            # responses come from ClaspOS's configured models.
            embed_backend = "hash"
        brain = load_brain_package(args.brain, embedding_backend=embed_backend) if args.brain else td.build_demo_brain(embedding_backend=embed_backend)
        kept = learn_task_responses(
            brain,
            label=args.label,
            task=args.task,
            n_candidates=args.n,
            keep=args.keep,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            a_act=args.a_act,
            a_lang=args.a_lang,
            generator=generator,
        )
        out = save_brain_package(brain, args.out)
        print(json.dumps({"saved_to": str(out), "kept": kept, "total_skills": len(brain.records)}, indent=2))
        return 0

    if args.cmd == "viz-faces":
        import torus_faces as tf
        import viz_tori

        bridge = tf.FaceTorusBridge()
        times = bridge.action.times.tolist()
        frame_indices = [min(range(len(times)), key=lambda i: abs(times[i] - args.t))] if args.t is not None else None
        response = ""
        if args.backend == "gpt2":
            try:
                brain = td.build_demo_brain(embedding_backend="gpt2")
                _, nbs = brain.query_neighbors(args.prompt, args.a_act, 14.13, top_k=1)
                if nbs:
                    gen = f"Robot task: {args.prompt}. Matched action: {nbs[0][1].phrase}. Robot response:"
                    response = _normalize_response(brain.encoder.generate(gen, max_new_tokens=14, temperature=0.75, top_k=40, seed=7), gen)
            except Exception as e:
                print(f"[artneuron] response generation skipped: {e}", file=sys.stderr)
        images = viz_tori.animate_face_alignment(
            bridge,
            a_act=args.a_act,
            frame_indices=frame_indices,
            save_path=None if args.t is not None else args.out,
            fps=args.fps,
            stride=args.stride,
            response=response,
        )
        if args.t is not None:
            images[0].save(args.out)
            print(f"Saved {args.out}", flush=True)
        if args.show:
            import matplotlib

            if matplotlib.get_backend().lower() != "agg":
                viz_tori.show_frames(images, fps=args.fps)
            else:
                images[0].show()
        return 0

    if args.cmd == "align":
        brain = load_brain_package(args.brain, embedding_backend=args.backend) if args.brain else td.build_demo_brain(embedding_backend=args.backend)
        face_bridge = None
        if args.face_tori:
            import torus_faces as tf

            face_bridge = tf.FaceTorusBridge()
        result = td.self_learn_aligned_response(
            brain,
            prompt=args.prompt,
            a_act=args.a_act,
            a_lang_init=args.a_lang,
            frames=args.frames,
            face_bridge=face_bridge,
            t=args.t,
        )
        out = save_brain_package(brain, args.out)
        # Don't dump the manifold array in JSON.
        summary = {k: v for k, v in result.items() if k != "combined_manifold"}
        summary["saved_to"] = str(out)
        summary["total_skills"] = len(brain.records)
        if face_bridge is not None and (args.viz or not args.no_viz):
            import viz_tori

            viz_tori.animate_face_alignment(
                face_bridge,
                a_act=args.a_act,
                save_path=args.gif,
                fps=args.fps,
                stride=args.stride,
                response=result.get("phrase", ""),
            )
            summary["gif"] = str(args.gif)
        elif args.viz:
            td.animate_dual_tori(brain, prompt=args.prompt, a_act=args.a_act, save_gif=args.gif, show_window=False)
            summary["gif"] = str(args.gif)
        print(json.dumps(summary, indent=2))
        return 0

    config = RuntimeConfig(
        source=getattr(args, "source", "0"),
        prompt=args.prompt,
        window=args.window,
        segments=args.segments,
        stride=args.stride,
        fps_limit=args.fps_limit,
        embedding_backend=args.backend,
        brain_path=args.brain,
        max_frames=args.max_frames,
        self_learn=args.self_learn,
        self_learn_min_score=args.self_learn_min_score,
        self_learn_cooldown=args.self_learn_cooldown,
    )

    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
    if args.cmd == "demo":
        n = _emit_jsonl(run_demo(config, steps=args.steps))
    else:
        n = _emit_jsonl(run_video(config))
    if args.brain_out and _LAST_RUNTIME is not None:
        out = save_brain_package(_LAST_RUNTIME.brain, args.brain_out)
        print(f"[artneuron] saved brain ({len(_LAST_RUNTIME.brain.records)} skills) to {out}", file=sys.stderr)
    print(f"[artneuron] emitted {n} decisions", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
