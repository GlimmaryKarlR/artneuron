# ArtNueron — Interlocking Action + Language Toroidal Brain

An interlocking pair of solid tori linking a neuromorphic sensorimotor world model
(`T_act`) with open-source LLM token/semantic manifolds (`T_lang`) through a
Hopf link and a label bridge. Built and validated on Python 3.11 / PyTorch 2.2.2.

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
| `tmem_dual.py` | `DualTorusBrain`, linked torus geometry, GPT-2 token manifolds, vectorized address locking, coupled soma, animation |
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

## Licensing and Reciprocity Note
Consistent with the prior architecture notes, this work is intended for reciprocal open-source use by individuals, researchers, and organizations that support public commons infrastructure or contribute upstream; commercial extraction outside those terms would require a separate bilateral agreement.
