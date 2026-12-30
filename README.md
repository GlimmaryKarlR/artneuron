# ArtNueron — Interlocking Action + Language Toroidal Brain

An interlocking pair of solid tori linking a neuromorphic sensorimotor world model
(`T_act`) with open-source LLM token/semantic manifolds (`T_lang`) through a
Hopf link and a label bridge. Built and validated on Python 3.11 / PyTorch 2.2.2.

## Quick start (git clone)

```bash
git clone https://github.com/GlimmaryKarlR/artneuron.git
cd artneuron
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.2.2            # or the CPU wheel for your platform
pip install -e ".[dev]"             # installs the artneuron-robot console script + data
make test                           # validate_geometry.py + offline demo
artneuron-robot demo --backend hash --steps 20
```

Everything needed for `hash` mode is in the repo (cached episodes, embeddings, and CSV
face tori), so no downloads or raw TFRecord shards are required. Use `--backend gpt2`
to fetch the open-source `distilgpt2` / `all-MiniLM-L6-v2` weights on first run.
`make help` lists all shortcuts; `pip install .` also ships the cached data with the
installed console script so it works from any working directory. See `LICENSE` and
`CITATION.cff` for reuse and citation terms.

## Papers

| File | Contents |
| --- | --- |
| `paper3.tex` | "Artificial Being" — full architecture, geometry, LLM manifolds, real-episode grounding |
| `paper4.tex` | "Mathematical Summary and Validation" — consolidated math, theorems, and results |
| `paper2.tex`, `riemannian_hilbert_manifold_neuromorphic_activation.tex` | Single-torus background and activation notes |
| `ROADMAP.md` | Vision, geometry derivation, milestone checklist, tooling notes |
| `conversation.txt` | Original design dialogue |

## Code

| File | Role |
| --- | --- |
| `tmem_dual.py` | `DualTorusBrain`, linked torus geometry, GPT-2 token manifolds, vectorized address locking, coupled soma, label-match alignment |
| `artneuron_robot.py` | Runtime CLI: `run`, `demo`, `export-brain`, `viz-brain`, `viz-faces`, `learn`, `align`; brain package save/load |
| `viz_tori.py` | Fast NumPy + Pillow ghosted-solid/wireframe renderer, plus 3D CSV face-tori renderer |
| `torus_faces.py` | Face-level CSV tori loader, time-delta combined labels, face alignment across timesteps, non-overlap manifold merge |
| `llm_manifolds.py` | `distilgpt2` BPE `wte` token vectors (768-d) and `all-MiniLM-L6-v2` phrase embeddings (384-d) via direct `safetensors` loads, cached to disk |
| `fridge_grounding.py` | Real 24-episode RGB/velocity action surfaces, kinematic proxy labels, leave-one-out single vs. dual evaluation |
| `validate_geometry.py` | Hopf-link clearance, exact core distance, Gauss linking number, retraction invariants, paper/code consistency, address-sweep benchmark |
| `validate_llm_manifolds.py` | Held-out semantic retrieval vs. hash baseline (`Figure_9.png`) |
| `paper3_figures.py` | Reproduces `Figure_7.png`, `Figure_8.png` and demo statistics |
| `tmem.py`, `tmem1.py`, `an.py`, `anviz.py` | Single-torus loader, contrastive address training, reference activation/viz |

## Key results

- **Hopf-link geometry:** $(R_A,r_A)=(4.0,1.35)$, $R_L=2.35$, $r_L(\tau)\in[0.585,0.689]$,
  $|\varphi|\le0.45$ rad. Minimum tube clearance $0.0567$ over all independent
  $(\kappa,\varphi)$ and $0.1060$ along the synchronized cycle; Gauss linking number $|Lk|=1$.
- **Real LLM manifolds:** semantic cosine top-1 **5/6** vs. **2/6** for the hash baseline;
  full phase+semantic alignment with matched action **6/6** vs. **5/6**.
- **Real fridge episodes (24, cached):** next-luminance MSE **0.0408 → 0.0375** ($-8.1\%$);
  same-descriptor top-1 neighbor **0/24 → 24/24**.
- **Vectorized retrieval:** 121-point $a_{\mathrm{lang}}$ sweep from ~1 s to ~3 ms per query
  with identical rankings.

## Reproduce

```bash
python3 validate_geometry.py
python3 validate_llm_manifolds.py
python3 paper3_figures.py
python3 fridge_grounding.py
```

Cached episode windows (`fridge_episodes_cache.npz`), embeddings
(`gpt2_phrase_embeddings_cache.npz`, `minilm_phrase_embeddings_cache.npz`), and
training parameters (`fridge_single_torus_train_cache.npz`) are included so all scripts run
without downloading the ~371 MB raw TFRecord shards. The pretrained `distilgpt2` and
`sentence-transformers/all-MiniLM-L6-v2` weights are fetched from Hugging Face on first use
and cached under `~/.cache/huggingface/hub`. Because `transformers 5.12` requires
PyTorch ≥ 2.4, `llm_manifolds.py` loads `safetensors` weights directly with faithful PyTorch
forward passes; no environment upgrade is needed.

## Visualization

Three renderers share the fast NumPy + Pillow projector in `viz_tori.py` (no `mplot3d`
redraws). Each command writes an image or GIF to disk and prints its path.

| Command | What it renders | Output |
| --- | --- | --- |
| `python3 -c "import tmem_dual as td; b=td.build_demo_brain(embedding_backend='hash'); td.animate_dual_tori(b, frames=48, save_gif='dual_tori_motion.gif', show_window=True)"` | Ghosted solid tori + wireframe, move/rotate/evert alignment, signal panel | `dual_tori_motion.gif` (~1 MB, ~15 s) |
| `python3 artneuron_robot.py viz-brain --backend hash --out brain_manifolds.png --show` | Stored skill manifolds placed on the two tori | `brain_manifolds.png` (~7 s) |
| `python3 artneuron_robot.py viz-faces --a-act 25.01 --out face_tori_alignment.gif` | 3D CSV face tori, matched faces, label-driven spin/eversion, merged manifold | `face_tori_alignment.gif` (~1.1 MB, ~48 s) |

`viz-faces` options: `--t 18` renders a single timestep as a PNG instead of a GIF,
`--stride 3` subsamples faces (higher = faster), `--fps 6`, `--backend gpt2` adds the
generated response phrase to the panel, `--show` opens the render. It needs
`datacreated/actiontori.csv` and `datacreated/LLMtori.csv`; the derived face grid is cached
in `.face_cache/` for fast reload.

## Robotic install / live video feed

The `artneuron_robot.py` runtime reads a camera/video stream, pools RGB frames into a
rolling action-torus surface, locks the language torus with the real LLM embeddings, and
emits JSONL decisions (top label/phrase, locked address, neighbors, soma/spike state, plus
the secondary torus move/rotation/eversion, alignment score, and combined generative response).
When a label matches on the action toroid, the secondary torus moves, rotates, and everts to
align with the matched manifolds/neighbors without overlapping them; the combined action +
language manifold is recorded back as a self-learned skill for the task.

```bash
# install (on the robot)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-robot.txt

# smoke test (no camera, synthetic frames)
python3 artneuron_robot.py demo --backend hash --steps 20

# export a portable skill brain (boot without rebuilding)
python3 artneuron_robot.py export-brain --out ./brain_package --backend gpt2

# run on a live camera / video / RTSP stream
python3 artneuron_robot.py run --source 0 --prompt "observe the scene and describe the action"
python3 artneuron_robot.py run --source /path/to/video.mp4 --backend gpt2
python3 artneuron_robot.py run --source rtsp://camera.local/stream --brain ./brain_package

# online self-learning: on matched label + soma spike, write aligned combined manifold
python3 artneuron_robot.py run --source 0 --backend gpt2 --self-learn --brain-out ./brain_package

# one-shot label-match alignment + generative response recording (prints JSON)
python3 artneuron_robot.py align --prompt "pull the fridge door open" --a-act 25.01 --backend gpt2 --out ./brain_package

# one-shot alignment using the 3D CSV face labels; also renders face_tori_alignment.gif
python3 artneuron_robot.py align --prompt "pull the fridge door open" --a-act 25.01 --backend gpt2 --face-tori --out ./brain_package
```

`align` prints a JSON summary and saves the brain package to `--out`. When `--face-tori`
is set, it **also writes `face_tori_alignment.gif` automatically** (override with
`--gif PATH`, skip with `--no-viz`, adjust detail/speed with `--stride` and `--fps`,
choose the CSV timestep with `--t`). Without `--face-tori`, pass `--viz` to also render
the analytic-tori GIF. With `gpt2`, expect ~1.5–2 min for the combined align + render;
`--backend hash` is faster and fully offline.

Each JSONL line contains the fields a robot controller can consume:
`timestamp, frame_index, prompt, a_act, locked_a_lang, top_score, neighbors, top_label,
top_phrase, soma_u, spike, firing_rate, secondary_move, secondary_rot_deg,
secondary_eversion, alignment, generative_response, self_learned_label`.

### 3D CSV face tori and label-driven alignment

`datacreated/actiontori.csv` and `datacreated/LLMtori.csv` record surface
*faces* across 32 timesteps (`t=2..33`), each with position, normal, RGB,
camera distance `d`, and normal polar angle `ath` (angle theta of the
deconstructed z vector). `torus_faces.py` fits the torus pose per frame
(action torus: horizontal, $R\approx15.8$, $r\approx7.42$; language torus:
vertical, orbiting at radius $\approx15$ with horizontal axis), resamples every
frame onto one common $(\varphi,\theta)$ face grid sized to the largest frame
(so face counts varying from 3813 to 7921 are accommodated), and computes the
time-delta signals $\Delta d$ and $\Delta\theta$ on corresponding faces. Their
combined z-scored series
$\ell(t,\varphi,\theta)=\tfrac12(z(\Delta d)+z(\Delta\theta))$ is the
floating-point label anchored on the action torus surface.

On a label match (`--face-tori`), matching $\ell$ aligns action and language
faces across time: $\Delta\theta$ drives the secondary torus spin, $\Delta d$
drives its eversion, and a clearance-clamped translation keeps the two
manifolds non-overlapping before merging them into a new combined manifold
that is blended into the self-learned `combined_surface` skill record.

Deployment artifacts:
- `pyproject.toml`, `setup.py`, `MANIFEST.in` — installable package (`pip install -e .` or
  `pip install .`, console script `artneuron-robot`); `setup.py` copies the cached `.npz`,
  `.tex`, `.md`, and `datacreated/*.csv` assets next to the installed modules so the
  console script works from any directory. `transformers` is pinned `<5` for compatibility
  with PyTorch 2.2.2.
- `Makefile` — shortcuts (`make install`, `make demo`, `make validate`, `make viz`,
  `make faces`, `make test`).
- `Dockerfile` — containerized runtime (`docker run --rm --device=/dev/video0 artneuron-robot`).
- `artneuron-robot.service` — example `systemd` unit for boot-time operation.
- `.github/workflows/ci.yml` — clone → CPU install → geometry validation → offline demo.
- `LICENSE`, `CITATION.cff` — reciprocity terms and citation metadata.

Use `--backend hash` for fully offline/no-model-download operation; use `--backend gpt2`
(default) to load the real distilgpt2/MiniLM manifolds.

## Licensing and Reciprocity Note
Consistent with the prior architecture notes, this work is intended for reciprocal open-source use by individuals, researchers, and organizations that support public commons infrastructure or contribute upstream; commercial extraction outside those terms would require a separate bilateral agreement.
