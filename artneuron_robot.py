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


class DualTorusRuntime:
    """Stateful video-to-decision runtime."""

    def __init__(self, config: RuntimeConfig):
        self.config = config
        self.brain = self._load_or_build_brain()
        self.a_act = float(config.a_act_init)
        self.a_lang = float(config.a_lang_init)
        self._r: deque[np.ndarray] = deque(maxlen=config.window)
        self._g: deque[np.ndarray] = deque(maxlen=config.window)
        self._b: deque[np.ndarray] = deque(maxlen=config.window)
        self._frame_index = 0
        self._step_index = 0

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

        # Build a transient record so compute_coupled_states can blend against it.
        # We temporarily swap in the live action surface as a "live" record.
        live_label = "live_observation"
        live_phrase = self.config.prompt
        live_a_lang = self.a_lang
        if self.brain.encoder is not None:
            live_lang = self.brain.token_manifold(live_phrase, live_a_lang, self.config.window, self.config.segments)
        else:
            ang = np.linspace(0.0, 2.0 * np.pi, self.config.segments)
            live_lang = np.stack([
                np.stack([
                    td.R_MAJOR + 1.65 * np.cos(ang),
                    0.12 * np.cos(0.2 * t + ang),
                    1.65 * np.sin(ang),
                ], axis=-1) for t in range(self.config.window)
            ], axis=0)

        live_rec = td.SkillRecord(
            label=live_label,
            phrase=live_phrase,
            a_act=self.a_act,
            a_lang=live_a_lang,
            embedding=self.brain.embed_text(live_phrase),
            action_surface=surface,
            lang_surface=live_lang,
            spike_rate=0.0,
        )
        # Query neighbors from existing records, then run coupling with live+neighbors.
        locked_a_lang, neighbors = self.brain.query_neighbors(
            self.config.prompt, self.a_act, self.a_lang, top_k=3
        )
        self.a_lang = locked_a_lang

        if not neighbors:
            return None
        top_score, top_rec = neighbors[0]

        # Compute a lightweight soma response from the live surface against the top neighbor.
        neighbor_surface = top_rec.action_surface
        t = min(surface.shape[0], neighbor_surface.shape[0])
        disp = np.linalg.norm(surface[:t] - neighbor_surface[:t], axis=-1)
        lam = disp / (np.max(disp) + 1e-8)
        lam_cube = float(np.mean(lam ** 3))
        kappa = float(np.clip(top_score, 0.0, 1.0))
        drive = float(np.tanh(0.8 * top_score + 1.2 * kappa * lam_cube - 0.35) * 1.6)
        # Single-step soma (stateless per decision for streaming robustness).
        u = 0.35 * drive
        spike = int(u >= 0.55)
        firing = float(np.mean(lam_cube))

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
        sp.add_argument("--backend", choices=["gpt2", "hash"], default=RuntimeConfig.embedding_backend)
        sp.add_argument("--brain", default=None, help="Path to exported brain package directory")
        sp.add_argument("--max-frames", type=int, default=0)

    run = sub.add_parser("run", help="Run on a camera index / video file / stream URL")
    run.add_argument("--source", default="0")
    add_common(run)

    demo = sub.add_parser("demo", help="Run on synthetic frames (no camera needed)")
    demo.add_argument("--steps", type=int, default=16)
    add_common(demo)

    export = sub.add_parser("export-brain", help="Export a brain package for offline robot boot")
    export.add_argument("--out", required=True)
    export.add_argument("--backend", choices=["gpt2", "hash"], default="gpt2")
    export.add_argument("--include-grounded", action="store_true", default=True)

    viz = sub.add_parser("viz-brain", help="Render stored skill manifolds placed on the two tori")
    viz.add_argument("--backend", choices=["gpt2", "hash"], default="hash")
    viz.add_argument("--brain", default=None, help="Path to exported brain package directory")
    viz.add_argument("--out", default="brain_manifolds.png")
    viz.add_argument("--max-skills", type=int, default=24)
    viz.add_argument("--show", action="store_true")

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
    )

    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
    if args.cmd == "demo":
        n = _emit_jsonl(run_demo(config, steps=args.steps))
    else:
        n = _emit_jsonl(run_video(config))
    print(f"[artneuron] emitted {n} decisions", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
