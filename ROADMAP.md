# ArtNueron Roadmap — Interlocking Action + Language Toroidal Brain

Working directory: `/Users/karlroesch/Desktop/karl/VSworking/ArtNueron`
Source of intent: `conversation.txt` (Dec 28, 2026)

## Vision

Expand the single neuromorphic action torus into an **interlocking pair of tori** that links
physical skill manifolds (from real-world fridge-opening video) with token/semantic manifolds
from an open-source LLM:

- $\mathcal{T}_{\mathrm{act}}$ indexes action episodes as manifold surfaces in $(R_A, r_A)$.
- $\mathcal{T}_{\mathrm{lang}}$ is rotated 90° and offset so the two tori **link like chain links**
  (Hopf link), rather than concentric overlapping rings. Interior rings share a coupling neck
  position and tube width.
- Labels bridge unlabeled video and LLM tokens: when a label aligns with an action, the language
  torus oscillates and rotates about the link axis to bring matching token manifolds into
  alignment, so the system can retrieve both **what to do** and **what to say** without
  overwriting the action world model.

## Current Assets

| Asset | Role | Status |
| --- | --- | --- |
| `an.py`, `anviz.py` | Original Riemann-zero Hilbert embedding, λ³ RGB gate, leak-and-fire soma | Working reference |
| `riemannian_hilbert_manifold_neuromorphic_activation.tex` | Activation function working notes | Draft |
| `tmem.py`, `tmem1.py` | RLDS/TFRecord fridge loader, contrastive address training, dashboard | Working; `tmem1.py` most complete |
| `1.0.0/*.tfrecord-*`, `fridge_episodes_cache.npz` | Open X-Embodiment `utokyo_pr2_opening_fridge_dataset` + cached windows | Data ready |
| `paper2.tex`, `Figure_1.png`–`Figure_6.png` | Single-torus world model paper and figures | Draft |
| `tmem_dual.py` | Dual interlocking tori: `DualTorusBrain`, `token_manifold`, label-match alignment, `compute_coupled_states` | Linked geometry fixed; GPT-2/MiniLM default, hash baseline optional |
| `viz_tori.py` | Fast NumPy + Pillow ghosted-solid/wireframe renderer for tori, alignment animation, and skill manifold placement | Complete (Dec 29) |
| `torus_faces.py` | 3D CSV face tori (`datacreated/*.csv`), time-delta combined labels, face alignment, non-overlap manifold merge | Complete (Dec 29) |
| `llm_manifolds.py`, `validate_llm_manifolds.py` | Real GPT-2 token + MiniLM semantic encoders, cached forward passes, retrieval validation | Complete (Milestone 2) |
| `paper3_figures.py`, `fridge_grounding.py` | Reproducible `Figure_7`–`Figure_10` and real-episode grounding/evaluation | Complete (Milestones 1 & 3) |
| `validate_geometry.py` | Hopf-link clearance, linking number, retraction invariants, paper/code consistency, sweep benchmark | Complete (Milestone 4) |
| `dual_tori_motion.gif` (parent dir) | Rendered dual-torus animation | Generated Dec 27 (pre-fix geometry) |
| `paper3.tex` | "Artificial Being" — dual-torus paper | Expanded with geometry, LLM manifolds, grounded results |
| `paper4.tex` | "Mathematical Summary and Validation" — consolidated math and changes | Complete companion paper, references `Figure_7`, `Figure_9`, `Figure_10` |

## Milestones

### 1. Build out `paper3.tex` (complete — Dec 28)

- [x] Reconcile stated geometry with `conversation.txt` and `tmem_dual.py`; derive the
      non-overlapping Hopf-link condition and fix the constants ($R_L = 2.35$, $r_L(\tau) \in
      [0.585, 0.689]$, $\ge 0.057$ worst-case clearance over all $\kappa$ and rotations,
      $\approx 0.106$ along the synchronized $\kappa(\tau),\varphi(\tau)$ cycle).
- [x] Expand `paper3.tex` into a complete paper: geometry theorem, phase-signature addressing,
      label-anchored token manifolds, κ(τ)/Q(τ) eversion, coupled soma readout, retrieval table,
      concrete demo results, limitations, and the reciprocity note.
- [x] Generate reproducible `Figure_7.png` (linked geometry + coupled transfer) and
      `Figure_8.png` (retrieval alignment + soma/spike trace) via `paper3_figures.py`, and
      reference them from `paper3.tex`.
- [x] Structural LaTeX check (brace/environment balance, refs, figure paths). PDF compilation
      requires a TeX distribution; none installed on PATH.
- [x] Made `DualTorusBrain.text_to_embedding` deterministic (SHA-256 seed) so reported demo
      results are reproducible across processes.

### 2. Real LLM token & semantic manifolds (complete — Dec 28)

- [x] Replace `DualTorusBrain.text_to_embedding` hash-seeded random vectors with real
      open-source LLM representations in `llm_manifolds.py`: pretrained `distilgpt2` BPE
      tokenizer + learned `wte` token vectors (768-d) and pretrained
      `sentence-transformers/all-MiniLM-L6-v2` phrase embeddings (384-d), both cached to disk.
      Legacy hash backend retained via `embedding_backend="hash"` for baseline comparisons.
- [x] Build token/phrase manifolds $\Psi_{\mathrm{lang}}(\ell)$ from real GPT-2 token
      embeddings via `DualTorusBrain.token_manifold`, replacing the generic ring template;
      neighbor surfaces are phase-rotated to the locked $a_{\mathrm{lang}}$ before blending.
- [x] Validate in `validate_llm_manifolds.py`: semantic cosine top-1 improves 2/6 → 5/6 over
      the hash baseline; full phase+semantic alignment with matched action addresses 5/6 → 6/6;
      all token manifolds stay inside the linked tube (max radius 0.541 ≤ 0.689) and the
      Hopf-link gap stays ≥ 0.057. Result documented in `paper3.tex` with `Figure_9.png`.

### 3. Ground the action torus in real fridge episodes (complete — Dec 28)

- [x] `fridge_grounding.py` loads the 24 cached `EpisodeWindow`s from
      `fridge_episodes_cache.npz` (no TFRecord re-decoding) and builds real
      `SkillRecord.action_surface` (24, 48, 3) from per-segment RGB luminance contrast and
      state velocity, embedded and retracted into $r_A = 1.35$.
- [x] Derived four kinematic proxy labels from measured episode statistics (mean $y$-velocity,
      $z$--$x$ balance, brightness trend, peak contrast) to anchor the LLM phrase bridge;
      explicitly noted as proxies rather than human annotations.
- [x] Leave-one-out comparison vs `tmem1.py` single-torus transfer on all 24 episodes:
      next-luminance MSE 0.0408 → 0.0375 (−8.1%), same-descriptor top-1 neighbor 0/24 → 24/24.
      `Figure_10.png`, Table 2, and Section 5 of `paper3.tex` document the result; trained
      single-torus parameters cached in `fridge_single_torus_train_cache.npz`.

### 4. Math & geometry validation (complete — Dec 28)

- [x] `validate_geometry.py` verifies the Hilbert embedding bound ($\le 0.5833 < r_A = 1.35$),
      retraction invariants (bounded, idempotent, fixes interior, radial projection, 1-Lipschitz),
      and Hopf-link clearance over a $41 \times 181$ $(\kappa,\varphi)$ grid (min gap $0.0567$)
      plus the synchronized $\kappa(\tau),\varphi(\tau)$ cycle (min gap $0.1060$, mesh-surface
      min distance $0.1396$, Gauss linking integral $|Lk| = 1$).
- [x] Verified $\kappa(\tau) = \tfrac12(1+\sin(2\pi\tau-\tfrac\pi2)) = \tfrac12(1-\cos 2\pi\tau)$
      and $\varphi(\tau)=0.45\sin 2\pi\tau$ equivalence between `paper3.tex` and
      `tmem_dual.py`, all quoted numeric geometry claims, and `interior_shared_ring` (radius
      $2.08$, offset $0.27$ inside $\mathcal{T}_{\mathrm{lang}}$, $\ge 2.08$ outside
      $\mathcal{T}_{\mathrm{act}}$); removed the unused `r_shared` parameter behavior.
- [x] Vectorized the 121-point `a_lang` sweep in `DualTorusBrain.query_neighbors` using
      `phase_cosine_matrix` ($\sim$1 s $\to$ $\sim$3 ms, ~200–440× speedup) with numerically
      identical retrieval; verified against a scalar reference sweep. All four reproducible
      scripts pass end-to-end.

### 5. Online LLM response learning on the language torus (in progress — Dec 28)

Rationale: instead of baking many static model weights into the robot, use existing
action/label anchors and prompt an LLM at run/teaching time; skim/rank responses relative to
the task and write the selected responses onto $\mathcal{T}_{\mathrm{lang}}$ as new
manifolds. The deployed brain grows as a small skill package (`.npz`), while the generator
can be swapped.

- [x] Add local `distilgpt2` text generation in `llm_manifolds.py` (tied-weights logits over
      the existing safetensors load; no extra model dependency).
- [x] Add `artneuron_robot.py learn` loop: prompt -> generate N candidates -> embed/score
      against task+label (and duplicate penalty) -> keep top K -> write as
      `SkillRecord` language manifolds anchored to action/label addresses -> export brain package.
- [x] Label-match secondary-torus alignment (`alignment_pose_for_match`,
      `align_secondary_torus_to_label`): on a match found on $\mathcal{T}_{\mathrm{act}}$,
      the secondary torus **moves** (translates toward the matched action/neighbor centroid),
      **rotates** (phase-aligns to the locked label phase plus synchronized sweep), and
      **everts** (breathing $\kappa(\tau)$ + eversion twist pulse), with explicit
      non-overlap clamping against action and neighbor manifolds. The combined
      action+language coupled manifold creates a `combined_surface` generative response,
      recorded as a new `SkillRecord` for task self-learning (`self_learn_aligned_response`,
      `artneuron_robot.py align`).
- [x] Feed live video observations into the learn loop (`--self-learn` on `run`/`demo`):
      nearest label match triggers alignment + combined-manifold response, and on a soma
      spike writes a new self-learned skill with `combined_surface` to the brain package
      (`--brain-out`), with score threshold, cooldown, and record cap.
- [x] Speed up `distilgpt2` generation with an exact KV cache (`_forward_chunk`) so online
      candidate generation is fast enough for the runtime loop.
- [ ] Add pluggable generators (Ollama/local HTTP/OpenAI-compatible endpoint) behind the same
      `generate()` interface.
- [ ] Add response-quality filters and consolidation (dedupe by cosine, decay/merge stale
      records, human confirmation gate for robotic actions).
- [x] CSV 3D face-tori design (`torus_faces.py`, `viz-faces`, `align --face-tori`):
      per-frame torus fit to `datacreated/actiontori.csv` and `LLMtori.csv`,
      common $(\varphi,\theta)$ face grid at max frame resolution, time-delta
      combined scalar label $\tfrac12(z(\Delta d)+z(\Delta\theta))$ on the action
      surface, label-driven spin ($\Delta\theta$) and eversion ($\Delta d$),
      and non-overlapping manifold merge into `combined_surface`.
- [ ] Evaluate: does online response recording improve task-phrase retrieval and operator-rated
      response usefulness over the static demo labels?

## Geometry Notes (established Dec 28)

Original Hilbert bound: $\sum_{k\ge 2} 1.5\cdot 0.4^{k-1} = 2.5$, so embedding points are
strictly inside a solid torus $(R=4.0, r=2.5)$. The dual-torus code uses a tighter effective
action tube $r_A = 1.35$ (with `r_scale = 0.35`, actual embedding spread $\le 0.583$) to make
room for a linked language torus.

For $\mathcal{T}_{\mathrm{act}}$ centered at $(0,0,0)$ in the XY plane with core radius $R_A$,
and $\mathcal{T}_{\mathrm{lang}}$ centered at $(R_A,0,0)$ in the XZ plane with core radius $R_L$,
the minimum distance between core circles is exactly $R_L$ when the rotation angle is zero.
Disjoint (Hopf-linked) solid tubes therefore require $R_L > r_A + r_L(\tau)$; rotating
$\mathcal{T}_{\mathrm{lang}}$ about X by $\varphi(\tau)$ reduces the core distance to
$d_{\min}(R_L, \varphi)$, so the sufficient condition over the full cycle is
$d_{\min}(R_L, \varphi_{\max}) > r_A + r_L(\tau)$.

With $R_A = 4.0$, $r_A = 1.35$, $r_L(\tau) \in [0.585, 0.689]$, $R_L = 2.35$, and
$|\varphi| \le 0.45$ rad, the worst-case core distance is $\approx 2.108$, giving a guaranteed
tube clearance of $\ge 0.06$ (and $\ge 0.31$ at zero rotation). The old `tmem_dual.py` cap
`min(2.15, max(0.95, R_A - r_A - r_tube - 0.25))` produced $R_L \approx 1.64$–$1.75$,
which violated the non-overlap condition by $0.25$–$0.48$ — the source of the wall clipping
noted in `conversation.txt`.

## Tooling Note

- No `pdflatex`/`xelatex`/`tectonic` is installed on this machine. LaTeX source can be authored
  and structurally checked here; compiling to PDF requires installing a TeX distribution (e.g.
  BasicTeX / MacTeX) or using an online/remote compiler.
- Python 3.11 with PyTorch 2.2.2 works, but `transformers 5.12` refuses to instantiate model
  classes with torch < 2.4. `llm_manifolds.py` therefore uses `AutoTokenizer` plus direct
  `safetensors` weights and faithful PyTorch forward passes for GPT-2 and MiniLM, with no
  environment changes required. Upgrading torch to ≥ 2.4 would allow standard `AutoModel`.
