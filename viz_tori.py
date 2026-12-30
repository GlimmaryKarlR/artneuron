"""Fast 3D visualization for ArtNueron's interlocking tori.

Renders ghosted solid tori with visible wireframes, moving/rotating/everting
language torus, matched manifold spines, and a signal/response panel using a
lightweight NumPy + Pillow painter's-algorithm projector (much faster than
mplot3d surface redraws for animations).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import tmem_dual as td

FONT_CANDIDATES = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/SFNS.ttf",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


class Camera:
    """Orthographic-with-mild-perspective projector with depth for painter sorting."""

    def __init__(
        self,
        width: int,
        height: int,
        center: tuple[float, float, float] = (0.4, 0.0, 0.0),
        dist: float = 24.0,
    ):
        self.w, self.h = width, height
        self.center = np.array(center, dtype=np.float64)
        self.dist = dist
        self.scale = 1.0

    def calibrate(self, az_deg: float = 35.0, el_deg: float = 24.0, radius: float = 5.8) -> None:
        az, el = math.radians(az_deg), math.radians(el_deg)
        d, r, u = self._basis(az, el)
        ang = np.linspace(0.0, 2.0 * math.pi, 96)
        ref = np.stack(
            [
                self.center[0] + radius * np.cos(ang),
                self.center[1] + radius * np.sin(ang),
                np.zeros_like(ang),
            ],
            axis=-1,
        )
        ref = np.vstack([ref, ref + np.array([0.0, 0.0, 2.5]), ref - np.array([0.0, 0.0, 2.5])])
        rel = ref - self.center
        sx, sy = rel @ r, rel @ u
        panel_w, panel_h = self.w * 0.68, self.h * 0.92
        self.scale = min(panel_w * 0.46 / (np.max(np.abs(sx)) + 1e-9), panel_h * 0.44 / (np.max(np.abs(sy)) + 1e-9))

    @staticmethod
    def _basis(az: float, el: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ca, sa = math.cos(az), math.sin(az)
        ce, se = math.cos(el), math.sin(el)
        d = np.array([ce * ca, ce * sa, se])
        r = np.array([-sa, ca, 0.0])
        u = np.array([-se * ca, -se * sa, ce])
        return d, r, u

    def project(self, pts: np.ndarray, az_deg: float, el_deg: float) -> tuple[np.ndarray, np.ndarray]:
        """Return screen (x, y) pixels and depth (larger = closer to camera)."""
        d, r, u = self._basis(math.radians(az_deg), math.radians(el_deg))
        rel = np.asarray(pts, dtype=np.float64) - self.center
        depth = rel @ d
        persp = self.dist / np.maximum(self.dist - depth, 2.0)
        sx = self.w * 0.34 + self.scale * (rel @ r) * persp
        sy = self.h * 0.52 - self.scale * (rel @ u) * persp
        return np.stack([sx, sy], axis=-1), depth


def _shade(base: tuple[int, int, int], normal: np.ndarray, light: np.ndarray) -> tuple[int, int, int]:
    lambert = 0.55 + 0.45 * abs(float(np.dot(normal, light)))
    return tuple(int(min(255, c * lambert)) for c in base)


def _mesh_primitives(
    mesh: tuple[np.ndarray, np.ndarray, np.ndarray],
    camera: Camera,
    az_deg: float,
    el_deg: float,
    base_rgb: tuple[int, int, int],
    alpha_solid: float = 0.16,
    alpha_wire: float = 0.55,
    wire_stride: int = 2,
    light: np.ndarray | None = None,
) -> list[tuple[float, str, object]]:
    """Depth-sorted translucent quads + wireframe segments for a toroidal mesh."""
    if light is None:
        light = np.array([-0.35, -0.55, 0.76])
        light /= np.linalg.norm(light)
    X, Y, Z = mesh
    pts = np.stack([X, Y, Z], axis=-1)[:-1, :-1]  # drop duplicate 2pi seam
    m, n, _ = pts.shape
    screen, depth = camera.project(pts.reshape(-1, 3), az_deg, el_deg)
    screen = screen.reshape(m, n, 2)
    depth = depth.reshape(m, n)
    prims: list[tuple[float, str, object]] = []

    for i in range(m):
        i2 = (i + 1) % m
        for j in range(n):
            j2 = (j + 1) % n
            corners = np.array([pts[i, j], pts[i, j2], pts[i2, j2], pts[i2, j]])
            normal = np.cross(corners[1] - corners[0], corners[3] - corners[0])
            norm = np.linalg.norm(normal)
            if norm > 1e-12:
                normal /= norm
            poly = [tuple(screen[i, j]), tuple(screen[i, j2]), tuple(screen[i2, j2]), tuple(screen[i2, j])]
            z = 0.25 * (depth[i, j] + depth[i, j2] + depth[i2, j2] + depth[i2, j])
            prims.append((float(z), "quad", (poly, _shade(base_rgb, normal, light), int(alpha_solid * 255))))

    wire_rgb = tuple(int(c * 0.72) for c in base_rgb)
    for i in range(0, m, wire_stride):
        for j in range(n):
            j2 = (j + 1) % n
            z = 0.5 * (depth[i, j] + depth[i, j2]) + 0.05
            prims.append((float(z), "line", ([tuple(screen[i, j]), tuple(screen[i, j2])], wire_rgb, int(alpha_wire * 255), 1)))
    for j in range(0, n, wire_stride):
        for i in range(m):
            i2 = (i + 1) % m
            z = 0.5 * (depth[i, j] + depth[i2, j]) + 0.05
            prims.append((float(z), "line", ([tuple(screen[i, j]), tuple(screen[i2, j])], wire_rgb, int(alpha_wire * 255), 1)))
    return prims


def _draw_prims(draw: ImageDraw.ImageDraw, prims: list[tuple[float, str, object]]) -> None:
    for _, kind, data in sorted(prims, key=lambda p: p[0], reverse=True):
        if kind == "quad":
            poly, rgb, alpha = data
            draw.polygon(poly, fill=(*rgb, alpha))
        else:
            line, rgb, alpha, width = data
            draw.line(line, fill=(*rgb, alpha), width=width)


def _draw_polyline(
    draw: ImageDraw.ImageDraw,
    pts: np.ndarray,
    camera: Camera,
    az_deg: float,
    el_deg: float,
    rgb: tuple[int, int, int],
    width: int = 2,
    alpha: int = 230,
    dashed: bool = False,
) -> None:
    screen, depth = camera.project(pts.reshape(-1, 3), az_deg, el_deg)
    segs = []
    for i in range(len(screen) - 1):
        if dashed and (i // 3) % 2 == 1:
            continue
        segs.append((0.5 * (depth[i] + depth[i + 1]) + 0.2, [tuple(screen[i]), tuple(screen[i + 1])]))
    for _, line in sorted(segs, key=lambda s: s[0], reverse=True):
        draw.line(line, fill=(*rgb, alpha), width=width)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int, max_lines: int = 3) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if draw.textlength(cand, font=font) <= max_width or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
            if len(lines) >= max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    return lines


def render_alignment_frame(
    sim: dict,
    f: int,
    width: int = 640,
    height: int = 300,
    top_label: str = "",
    response: str = "",
) -> Image.Image:
    """Render one frame of label-match move/rotate/evert alignment."""
    img = Image.new("RGB", (width, height), (247, 249, 252))
    draw = ImageDraw.Draw(img, "RGBA")
    cam = Camera(width, height)
    cam.calibrate()
    az = 35.0 + 0.8 * f
    el = 24.0

    kappa = float(np.asarray(sim["breath_seq"])[f])
    rot = float(np.asarray(sim["rot_seq"])[f])
    move = np.asarray(sim.get("move_seq", np.zeros((1, 3))), dtype=np.float64)[f]
    align_seq = sim.get("align_seq")
    align = float(np.asarray(align_seq)[f]) if align_seq is not None else 0.0
    u_seq = np.asarray(sim["u_seq"])
    spk_seq = np.asarray(sim["spk_seq"])
    frames = len(u_seq)
    blended_act = np.asarray(sim["blended_act"])
    coupled_seq = np.asarray(sim["coupled_seq"])
    lang_moved_seq = sim.get("lang_moved_seq")
    combined = sim.get("combined_manifold")
    t_idx = f % blended_act.shape[0]

    AX, AY, AZ = td.action_torus_mesh(n_phi=34, n_theta=16)
    LX, LY, LZ = td.linked_language_torus_mesh(breath_kappa=kappa, phase_rot=rot, n_phi=28, n_theta=14)
    # Match the eversion twist applied to the language spine in align_secondary_torus_to_label.
    eversion = math.sin(math.pi * f / max(1, frames - 1))
    twist = eversion * math.pi * 0.35
    Lpts = td.rotate_points_y(np.stack([LX, LY, LZ], axis=-1).reshape(-1, 3), twist).reshape(LX.shape + (3,))
    LX, LY, LZ = Lpts[..., 0] + move[0], Lpts[..., 1] + move[1], Lpts[..., 2] + move[2]

    prims = _mesh_primitives((AX, AY, AZ), cam, az, el, (70, 130, 180), alpha_solid=0.13, alpha_wire=0.32, wire_stride=2)
    prims += _mesh_primitives((LX, LY, LZ), cam, az, el, (224, 126, 48), alpha_solid=0.17, alpha_wire=0.55, wire_stride=2)
    _draw_prims(draw, prims)

    shared = td.interior_shared_ring()
    _draw_polyline(draw, shared, cam, az, el, (200, 40, 60), width=1, alpha=190, dashed=True)
    _draw_polyline(draw, blended_act[t_idx], cam, az, el, (20, 120, 230), width=3)
    if lang_moved_seq is not None:
        _draw_polyline(draw, np.asarray(lang_moved_seq)[f], cam, az, el, (235, 170, 20), width=3)
    else:
        _draw_polyline(draw, np.asarray(sim["blended_lang"])[t_idx], cam, az, el, (235, 170, 20), width=3)
    _draw_polyline(draw, coupled_seq[f], cam, az, el, (195, 30, 60), width=3)
    if combined is not None:
        _draw_polyline(draw, np.asarray(combined)[f], cam, az, el, (40, 175, 80), width=2, alpha=220)

    # Signal & readout panel
    px0 = int(width * 0.69)
    draw.line([(px0 - 6, 8), (px0 - 6, height - 8)], fill=(200, 210, 225, 255), width=1)
    f_title = _font(12)
    f_small = _font(9)
    f_tiny = _font(8)
    draw.text((px0, 8), "Label-match alignment", fill=(30, 40, 55, 255), font=f_title)
    draw.text((px0, 26), top_label[:38] if top_label else "matched action", fill=(80, 90, 110, 255), font=f_small)
    y = 44
    for label, val, rgb in [
        ("move", f"{np.linalg.norm(move):.2f}", (60, 90, 140)),
        ("rotate", f"{math.degrees(rot):+.0f} deg", (200, 110, 30)),
        ("eversion", f"{kappa:.2f}", (220, 100, 30)),
        ("alignment", f"{align:.2f}", (40, 155, 70)),
    ]:
        draw.text((px0, y), label, fill=(*rgb, 255), font=f_small)
        draw.text((px0 + 78, y), val, fill=(30, 40, 55, 255), font=f_small)
        y += 14

    # Mini time-series
    gx0, gy0 = px0, y + 8
    gw, gh = width - px0 - 12, 66
    draw.rectangle([gx0, gy0, gx0 + gw, gy0 + gh], outline=(210, 218, 230, 255), width=1)
    xs = np.arange(f + 1)
    def _plot(vals, rgb, lo=-1.6, hi=1.8, lw=1):
        pts = np.stack(
            [
                gx0 + gw * xs / max(1, frames - 1),
                gy0 + gh * (1.0 - (np.clip(vals, lo, hi) - lo) / (hi - lo)),
            ],
            axis=-1,
        )
        if len(pts) > 1:
            draw.line([tuple(p) for p in pts], fill=(*rgb, 255), width=lw)

    _plot(np.asarray(sim["breath_seq"])[: f + 1], (225, 130, 40), lo=0.0, hi=1.8)
    if align_seq is not None:
        _plot(np.asarray(align_seq)[: f + 1], (40, 165, 75), lo=0.0, hi=1.8)
    _plot(u_seq[: f + 1], (35, 35, 40), lo=-1.6, hi=1.8)
    thresh_y = gy0 + gh * (1.0 - (0.55 + 1.6) / 3.4)
    draw.line([(gx0, thresh_y), (gx0 + gw, thresh_y)], fill=(200, 40, 60, 160), width=1)
    for s in np.where(spk_seq[: f + 1] == 1)[0]:
        cx = gx0 + gw * s / max(1, frames - 1)
        cy = gy0 + gh * (1.0 - (np.clip(u_seq[s], -1.6, 1.8) + 1.6) / 3.4)
        draw.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(30, 180, 70, 255))

    y = gy0 + gh + 8
    for label, rgb in [
        ("Action", (20, 120, 230)),
        ("Language (moved/rotated/everted)", (235, 170, 20)),
        ("Coupled transfer", (195, 30, 60)),
        ("Combined generative", (40, 175, 80)),
    ]:
        draw.rectangle([px0, y + 2, px0 + 8, y + 10], fill=(*rgb, 255))
        draw.text((px0 + 14, y), label, fill=(55, 65, 80, 255), font=f_tiny)
        y += 13

    if response:
        y += 4
        draw.text((px0, y), "Generative response:", fill=(30, 40, 55, 255), font=f_small)
        y += 13
        for ln in _wrap_text(draw, response, f_tiny, width - px0 - 10, max_lines=3):
            draw.text((px0, y), ln, fill=(70, 80, 95, 255), font=f_tiny)
            y += 11

    # Header over 3D panel
    draw.text((10, 8), "Interlocking tori | secondary move + rotate + eversion", fill=(30, 40, 55, 255), font=f_title)
    return img


def save_gif(images: list[Image.Image], path: str | Path, fps: int = 12) -> None:
    """Save a compact quantized GIF."""
    pal = [im.convert("P", palette=Image.Palette.ADAPTIVE, colors=64) for im in images]
    pal[0].save(
        path,
        save_all=True,
        append_images=pal[1:],
        duration=int(1000 / max(1, fps)),
        loop=0,
        optimize=True,
    )


def show_frames(images: list[Image.Image], fps: int = 12) -> None:
    """Display pre-rendered frames with fast 2D matplotlib playback."""
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation

    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=100)
    ax.axis("off")
    im = ax.imshow(images[0])
    fig.tight_layout(pad=0)

    def update(i: int):
        im.set_data(images[i])
        return (im,)

    ani = animation.FuncAnimation(fig, update, frames=len(images), interval=1000 / max(1, fps), blit=True)
    plt.show()
    plt.close(fig)


def render_static_manifolds(
    brain: td.DualTorusBrain,
    max_skills: int = 24,
    width: int = 960,
    height: int = 480,
) -> Image.Image:
    """Static placement figure for stored action/language manifolds on the two tori."""
    img = Image.new("RGB", (width, height), (247, 249, 252))
    draw = ImageDraw.Draw(img, "RGBA")
    cam = Camera(width, height, center=(0.4, 0.0, 0.0), dist=26.0)
    cam.calibrate(az_deg=38.0, el_deg=24.0)
    az, el = 38.0, 24.0

    AX, AY, AZ = td.action_torus_mesh(n_phi=44, n_theta=20)
    LX, LY, LZ = td.linked_language_torus_mesh(n_phi=36, n_theta=16)
    prims = _mesh_primitives((AX, AY, AZ), cam, az, el, (70, 130, 180), alpha_solid=0.09, alpha_wire=0.24, wire_stride=2)
    prims += _mesh_primitives((LX, LY, LZ), cam, az, el, (224, 126, 48), alpha_solid=0.12, alpha_wire=0.32, wire_stride=2)
    _draw_prims(draw, prims)
    _draw_polyline(draw, td.interior_shared_ring(), cam, az, el, (200, 40, 60), width=2, alpha=200, dashed=True)

    cmap = plt_cmap = _tab20()
    records = brain.records[:max_skills]
    for i, rec in enumerate(records):
        color = cmap[i % len(cmap)]
        act = np.asarray(rec.action_surface).mean(axis=0)
        lang = np.asarray(rec.lang_surface).mean(axis=0)
        _draw_polyline(draw, act, cam, az, el, color, width=2, alpha=220)
        _draw_polyline(draw, lang, cam, az, el, color, width=1, alpha=140, dashed=True)
        p, _ = cam.project(lang[[0]], az, el)
        x, y = p[0]
        draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(*color, 220))

    f_title, f_small = _font(13), _font(10)
    draw.text((12, 10), f"Skill manifolds on interlocking tori (n={len(records)})", fill=(30, 40, 55, 255), font=f_title)
    draw.text((12, 28), "solid = action, dotted + dot = language | crimson dashed = shared link neck", fill=(80, 90, 110, 255), font=f_small)
    px0 = int(width * 0.72)
    draw.line([(px0 - 8, 8), (px0 - 8, height - 8)], fill=(200, 210, 225, 255), width=1)
    draw.text((px0, 10), "Stored skills", fill=(30, 40, 55, 255), font=f_title)
    for i, rec in enumerate(records):
        color = cmap[i % len(cmap)]
        y = 34 + i * 17
        if y > height - 10:
            break
        draw.rectangle([px0, y + 3, px0 + 8, y + 11], fill=(*color, 255))
        draw.text((px0 + 14, y), rec.label[:30], fill=(55, 65, 80, 255), font=f_small)
    return img


def render_face_frame(
    bridge,
    f: int,
    alignment=None,
    width: int = 720,
    height: int = 340,
    response: str = "",
    stride: int = 2,
) -> Image.Image:
    """Render one 3D frame from the CSV face clouds with label-driven alignment.

    Uses the camera recovered from ``d`` in the CSVs (21.285, -1.097, -13.605),
    the recorded RGB shading and surface normals, and highlights the faces whose
    combined time-delta labels match plus the non-overlapping merged manifold.
    """
    import torus_faces as tf

    action, language = bridge.action, bridge.language
    ia, il = bridge.frame_for_t(int(action.times[f]))
    img = Image.new("RGB", (width, height), (247, 249, 252))
    draw = ImageDraw.Draw(img, "RGBA")
    cam = tf.CAMERA_POS
    target = np.array([0.0, 0.0, 5.5])
    forward = target - cam
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    panel_cx, panel_cy = width * 0.31, height * 0.52
    focal = min(width * 0.31, height * 0.42)

    def project(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rel = np.asarray(pts, dtype=np.float64) - cam
        depth = rel @ forward
        persp = focal / np.maximum(depth, 1.0)
        return np.stack([panel_cx + persp * (rel @ right), panel_cy - persp * (rel @ up)], axis=-1), depth

    # Face primitives from the two CSV tori (depth-sorted painter's algorithm).
    prims: list[tuple[float, str, object]] = []
    sel_a = set(alignment.action_idx.tolist()) if alignment is not None else set()
    sel_l = set(alignment.lang_idx.tolist()) if alignment is not None else set()
    light = np.array([-0.35, -0.55, 0.76])
    light /= np.linalg.norm(light)

    for tag, series, idx, sel in [
        ("action", action, ia, sel_a),
        ("LLM", language, il, sel_l),
    ]:
        pts = series.points[idx].reshape(series.n_phi, series.n_theta, 3)[::stride, ::stride]
        rgb = series.rgb[idx].reshape(series.n_phi, series.n_theta, 3)[::stride, ::stride]
        sel_mask = np.zeros((series.n_phi, series.n_theta), dtype=bool)
        if sel:
            sel_mask.ravel()[list(sel)] = True
        sel_mask = sel_mask[::stride, ::stride]
        sc, dep = project(pts.reshape(-1, 3))
        sc, dep = sc.reshape(pts.shape[:2] + (2,)), dep.reshape(pts.shape[:2])
        m, n = pts.shape[:2]
        for i in range(m):
            i2 = (i + 1) % m
            for j in range(n):
                j2 = (j + 1) % n
                corners = np.array([pts[i, j], pts[i, j2], pts[i2, j2], pts[i2, j]])
                normal = np.cross(corners[1] - corners[0], corners[3] - corners[0])
                nn = np.linalg.norm(normal)
                if nn > 1e-12:
                    normal /= nn
                shade = 0.62 + 0.38 * abs(float(np.dot(normal, light)))
                base = tuple(int(min(255, c * shade)) for c in rgb[i, j])
                poly = [tuple(sc[i, j]), tuple(sc[i, j2]), tuple(sc[i2, j2]), tuple(sc[i2, j])]
                z = 0.25 * (dep[i, j] + dep[i, j2] + dep[i2, j2] + dep[i2, j])
                if sel_mask[i, j]:
                    outline = (30, 230, 255, 220) if tag == "action" else (255, 215, 40, 235)
                    prims.append((float(z) + 0.05, "poly", (poly, base, 150, outline)))
                else:
                    prims.append((float(z), "poly", (poly, base, 96, None)))
    _draw_face_prims(draw, prims)

    if alignment is not None:
        merged = np.asarray(alignment.merged_surface, dtype=np.float64)
        ms, md = project(merged)
        for (x, y), z in sorted(zip(ms, md), key=lambda p: p[1], reverse=True):
            draw.ellipse([x - 1.8, y - 1.8, x + 1.8, y + 1.8], fill=(30, 205, 85, 220))

    # Readout panel
    px0 = int(width * 0.66)
    draw.line([(px0 - 6, 8), (px0 - 6, height - 8)], fill=(200, 210, 225, 255), width=1)
    f_title, f_small, f_tiny = _font(12), _font(9), _font(8)
    draw.text((px0, 8), "CSV face tori | label-driven merge", fill=(30, 40, 55, 255), font=f_title)
    draw.text((px0, 26), f"timestep t = {int(action.times[f])}", fill=(80, 90, 110, 255), font=f_small)
    y = 44
    rows = [("delta d", f"{np.mean(action.delta_d[ia]):+.2f}", (60, 90, 140)),
            ("delta ath", f"{np.mean(action.delta_ath[ia]):+.2f} deg", (200, 110, 30))]
    if alignment is not None:
        rows += [
            ("spin (ath)", f"{np.degrees(alignment.spin_rad):+.1f} deg", (220, 130, 30)),
            ("eversion (d)", f"{alignment.eversion:+.2f}", (220, 80, 40)),
            ("label score", f"{alignment.label_score:.3f}", (40, 155, 70)),
            ("min gap", f"{alignment.min_gap:.3f}", (40, 120, 170)),
        ]
    for label, val, rgb in rows:
        draw.text((px0, y), label, fill=(*rgb, 255), font=f_small)
        draw.text((px0 + 88, y), val, fill=(30, 40, 55, 255), font=f_small)
        y += 14

    # Time series of the combined face label at a representative face.
    gx0, gy0 = px0, y + 8
    gw, gh = width - px0 - 12, 68
    draw.rectangle([gx0, gy0, gx0 + gw, gy0 + gh], outline=(210, 218, 230, 255), width=1)
    j = int(np.argmax(np.abs(action.combined_label[ia])))
    ts = np.arange(f + 1)
    for series, rgb in [(action, (20, 120, 230)), (language, (230, 130, 30))]:
        vals = series.combined_label[: f + 1, j]
        pts = np.stack([
            gx0 + gw * ts / max(1, len(action.times) - 1),
            gy0 + gh * (0.5 - 0.42 * np.clip(vals, -1.2, 1.2)),
        ], axis=-1)
        if len(pts) > 1:
            draw.line([tuple(p) for p in pts], fill=(*rgb, 255), width=1)
    draw.line([(gx0, gy0 + gh * 0.5), (gx0 + gw, gy0 + gh * 0.5)], fill=(180, 190, 205, 200), width=1)
    draw.text((gx0 + 3, gy0 + 2), "combined face-label time series", fill=(90, 100, 120, 255), font=f_tiny)

    y = gy0 + gh + 8
    for label, rgb in [
        ("Action CSV faces", (20, 120, 230)),
        ("Language CSV faces", (230, 130, 30)),
        ("Matched faces (cyan/gold)", (30, 200, 230)),
        ("Merged new manifold", (30, 205, 85)),
    ]:
        draw.rectangle([px0, y + 2, px0 + 8, y + 10], fill=(*rgb, 255))
        draw.text((px0 + 14, y), label, fill=(55, 65, 80, 255), font=f_tiny)
        y += 13
    if response:
        y += 4
        for ln in _wrap_text(draw, f"Response: {response}", f_tiny, width - px0 - 10, max_lines=3):
            draw.text((px0, y), ln, fill=(70, 80, 95, 255), font=f_tiny)
            y += 11
    draw.text((10, 8), f"3D tori from CSV | a_act -> surface label | non-overlap merge", fill=(30, 40, 55, 255), font=f_title)
    return img


def _angle_diff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2 * math.pi) - math.pi


def _draw_face_prims(draw: ImageDraw.ImageDraw, prims: list[tuple[float, str, object]]) -> None:
    for _, _, data in sorted(prims, key=lambda p: p[0], reverse=True):
        poly, rgb, alpha, outline = data
        draw.polygon(poly, fill=(*rgb, alpha))
        if outline is not None:
            draw.line(poly + [poly[0]], fill=outline, width=1)


def animate_face_alignment(
    bridge,
    a_act: float = 25.01,
    frame_indices: list[int] | None = None,
    save_path: str | Path | None = "face_tori_alignment.gif",
    fps: int = 6,
    width: int = 720,
    height: int = 340,
    stride: int = 2,
    response: str = "",
) -> list[Image.Image]:
    """Render the CSV 3D face tori with label-driven spin/eversion and merge."""
    times = bridge.action.times.tolist()
    if frame_indices is None:
        frame_indices = list(range(len(times)))
    images = []
    for f in frame_indices:
        al = bridge.label_driven_alignment(a_act, t=int(times[f]))
        images.append(render_face_frame(bridge, f, al, width=width, height=height, response=response, stride=stride))
    if save_path:
        save_gif(images, save_path, fps=fps)
        print(f"Saved animation to {save_path}", flush=True)
    return images


def _tab20() -> list[tuple[int, int, int]]:
    return [
        (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
        (140, 86, 75), (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207),
        (174, 199, 232), (255, 187, 120), (152, 223, 138), (255, 152, 150), (197, 176, 213),
        (196, 156, 148), (247, 182, 210), (199, 199, 199), (219, 219, 141), (255, 237, 111),
    ]
