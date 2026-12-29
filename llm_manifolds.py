"""Real open-source LLM token and phrase manifolds for the language torus.

Loads pretrained ``distilgpt2`` weights directly from safetensors (no transformers model
class required, since this environment's torch 2.2.2 predates transformers 5.x's requirement),
and exposes:
  * exact GPT-2 BPE token IDs and learned ``wte`` token vectors,
  * contextual phrase embeddings via a minimal faithful GPT-2 forward pass,
  * a disk cache so repeated experiments do not re-run the transformer.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

logging.getLogger("transformers").setLevel(logging.ERROR)
from transformers import AutoTokenizer  # noqa: E402

MODEL_ID = "distilgpt2"
SEMANTIC_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
CACHE_PATH = Path(__file__).with_name("gpt2_phrase_embeddings_cache.npz")
SEMANTIC_CACHE_PATH = Path(__file__).with_name("minilm_phrase_embeddings_cache.npz")


def _layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, eps)


def _gelu_new(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


class GPT2ManifoldEncoder:
    """Token + contextual phrase encoder backed by pretrained distilgpt2 weights."""

    def __init__(self, model_id: str = MODEL_ID, cache_path: Path | None = CACHE_PATH):
        self.model_id = model_id
        self.cache_path = cache_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        weight_path = hf_hub_download(model_id, "model.safetensors")
        self.weights = load_file(weight_path)
        self.n_layer = 6
        self.n_head = 12
        self.n_embd = 768
        self.head_dim = self.n_embd // self.n_head
        self.wte = self.weights["transformer.wte.weight"]  # (50257, 768)
        self.wpe = self.weights["transformer.wpe.weight"]  # (1024, 768)
        self._cache: dict[str, np.ndarray] = self._load_cache()

    def _load_cache(self) -> dict[str, np.ndarray]:
        if self.cache_path is not None and self.cache_path.exists():
            with np.load(self.cache_path) as data:
                return {k: data[k] for k in data.files}
        return {}

    def _save_cache(self) -> None:
        if self.cache_path is not None and self._cache:
            np.savez_compressed(self.cache_path, **self._cache)

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def token_ids(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def token_strings(self, text: str) -> list[str]:
        return self.tokenizer.convert_ids_to_tokens(self.token_ids(text))

    def token_vectors(self, text: str) -> np.ndarray:
        """Learned GPT-2 input-embedding vectors for each BPE token in `text`."""
        ids = self.token_ids(text)
        if not ids:
            return np.zeros((0, self.n_embd), dtype=np.float64)
        return self.wte[torch.tensor(ids, dtype=torch.long)].numpy().astype(np.float64)

    def contextual_hidden_states(self, text: str) -> np.ndarray:
        """Exact distilgpt2 final hidden states (T, 768) for the tokenized phrase."""
        ids = self.token_ids(text)
        if not ids:
            return np.zeros((0, self.n_embd), dtype=np.float64)
        tok = torch.tensor([ids], dtype=torch.long)
        pos = torch.arange(len(ids), dtype=torch.long).unsqueeze(0)
        h = self.wte[tok] + self.wpe[pos]
        mask = torch.tril(torch.ones(len(ids), len(ids), dtype=torch.bool))
        w = self.weights

        for layer in range(self.n_layer):
            p = f"transformer.h.{layer}"
            ln1 = _layer_norm(h, w[f"{p}.ln_1.weight"], w[f"{p}.ln_1.bias"])
            # distilgpt2 stores Conv1D weights in (in, out) layout, so no transpose.
            qkv = ln1 @ w[f"{p}.attn.c_attn.weight"] + w[f"{p}.attn.c_attn.bias"]
            q, k, v = qkv.split(self.n_embd, dim=-1)
            q = q.view(1, -1, self.n_head, self.head_dim).transpose(1, 2)
            k = k.view(1, -1, self.n_head, self.head_dim).transpose(1, 2)
            v = v.view(1, -1, self.n_head, self.head_dim).transpose(1, 2)
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~mask, float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            out = (attn @ v).transpose(1, 2).contiguous().view(1, -1, self.n_embd)
            h = h + (out @ w[f"{p}.attn.c_proj.weight"] + w[f"{p}.attn.c_proj.bias"])
            ln2 = _layer_norm(h, w[f"{p}.ln_2.weight"], w[f"{p}.ln_2.bias"])
            ff = _gelu_new(ln2 @ w[f"{p}.mlp.c_fc.weight"] + w[f"{p}.mlp.c_fc.bias"])
            h = h + (ff @ w[f"{p}.mlp.c_proj.weight"] + w[f"{p}.mlp.c_proj.bias"])
        return _layer_norm(h[0], w["transformer.ln_f.weight"], w["transformer.ln_f.bias"]).numpy().astype(np.float64)

    def phrase_embedding(self, text: str) -> np.ndarray:
        """Mean-pooled, unit-normalized contextual phrase embedding (768,)."""
        key = self._key(text)
        if key not in self._cache:
            states = self.contextual_hidden_states(text)
            if len(states) == 0:
                vec = np.zeros(self.n_embd, dtype=np.float64)
            else:
                vec = states.mean(axis=0)
                vec /= np.linalg.norm(vec) + 1e-12
            self._cache[key] = vec.astype(np.float64)
            self._save_cache()
        return self._cache[key].copy()

    def _forward_chunk(
        self,
        ids: list[int],
        pos_start: int,
        past: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Exact causal forward for a token chunk with optional KV cache.

        Returns logits for the last token (tied wte lm_head) and updated per-layer K/V.
        """
        tok = torch.tensor([ids], dtype=torch.long)
        pos = torch.arange(pos_start, pos_start + len(ids), dtype=torch.long).unsqueeze(0)
        h = self.wte[tok] + self.wpe[pos]
        w = self.weights
        t_now = len(ids)
        new_past: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in range(self.n_layer):
            p = f"transformer.h.{layer}"
            ln1 = _layer_norm(h, w[f"{p}.ln_1.weight"], w[f"{p}.ln_1.bias"])
            qkv = ln1 @ w[f"{p}.attn.c_attn.weight"] + w[f"{p}.attn.c_attn.bias"]
            q, k, v = qkv.split(self.n_embd, dim=-1)
            q = q.view(1, -1, self.n_head, self.head_dim).transpose(1, 2)
            k = k.view(1, -1, self.n_head, self.head_dim).transpose(1, 2)
            v = v.view(1, -1, self.n_head, self.head_dim).transpose(1, 2)
            if past is not None:
                pk, pv = past[layer]
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
            new_past.append((k, v))
            ar = torch.arange(pos_start, pos_start + t_now).unsqueeze(1)
            ac = torch.arange(k.shape[2]).unsqueeze(0)
            mask = ac <= ar
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~mask, float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            out = (attn @ v).transpose(1, 2).contiguous().view(1, -1, self.n_embd)
            h = h + (out @ w[f"{p}.attn.c_proj.weight"] + w[f"{p}.attn.c_proj.bias"])
            ln2 = _layer_norm(h, w[f"{p}.ln_2.weight"], w[f"{p}.ln_2.bias"])
            ff = _gelu_new(ln2 @ w[f"{p}.mlp.c_fc.weight"] + w[f"{p}.mlp.c_fc.bias"])
            h = h + (ff @ w[f"{p}.mlp.c_proj.weight"] + w[f"{p}.mlp.c_proj.bias"])
        h = _layer_norm(h[0, -1], w["transformer.ln_f.weight"], w["transformer.ln_f.bias"])
        return h @ self.wte.T, new_past  # tied lm_head

    def _logits_last(self, ids: list[int]) -> torch.Tensor:
        """Logits for the next token given a prefix (uses tied wte as lm_head)."""
        if not ids:
            ids = [self.tokenizer.bos_token_id or 0]
        return self._forward_chunk(ids[-1024:], 0)[0]

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 24,
        temperature: float = 0.8,
        top_k: int = 40,
        seed: int | None = None,
    ) -> str:
        """Small local generator (distilgpt2) with KV-cached incremental decoding."""
        rng = torch.Generator()
        if seed is not None:
            rng.manual_seed(int(seed))
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if not ids:
            ids = [self.tokenizer.bos_token_id or 50256]
        eos = self.tokenizer.eos_token_id
        logits, past = self._forward_chunk(ids[-1024:], 0)
        for _ in range(max_new_tokens):
            scaled = logits / max(temperature, 1e-5)
            if top_k and top_k < scaled.shape[-1]:
                vals, idxs = torch.topk(scaled, top_k)
                probs = torch.softmax(vals, dim=-1)
                pick = idxs[torch.multinomial(probs, 1, generator=rng)]
            else:
                probs = torch.softmax(scaled, dim=-1)
                pick = torch.multinomial(probs, 1, generator=rng)
            token_id = int(pick.item())
            ids.append(token_id)
            if eos is not None and token_id == eos:
                break
            if len(ids) >= 1024:
                ids = ids[-1024:]
                logits, past = self._forward_chunk(ids, 0)
            else:
                logits, past = self._forward_chunk([token_id], len(ids) - 1, past)
        return self.tokenizer.decode(ids, skip_special_tokens=True)


class MiniLMPhraseEncoder:
    """Semantic phrase embeddings from pretrained all-MiniLM-L6-v2 (BERT, 384-d)."""

    def __init__(self, model_id: str = SEMANTIC_MODEL_ID, cache_path: Path | None = SEMANTIC_CACHE_PATH):
        self.model_id = model_id
        self.cache_path = cache_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.weights = load_file(hf_hub_download(model_id, "model.safetensors"))
        self.n_layer = 6
        self.n_head = 12
        self.head_dim = 384 // 12
        self.dim = 384
        self._cache: dict[str, np.ndarray] = self._load_cache()

    def _load_cache(self) -> dict[str, np.ndarray]:
        if self.cache_path is not None and self.cache_path.exists():
            with np.load(self.cache_path) as data:
                return {k: data[k] for k in data.files}
        return {}

    def _save_cache(self) -> None:
        if self.cache_path is not None and self._cache:
            np.savez_compressed(self.cache_path, **self._cache)

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def encode(self, text: str) -> np.ndarray:
        """Mean-pooled, unit-normalized 384-d semantic phrase embedding."""
        key = self._key(text)
        if key in self._cache:
            return self._cache[key].copy()
        ids = self.tokenizer.encode(text, add_special_tokens=True)
        w = self.weights
        tok = torch.tensor([ids], dtype=torch.long)
        pos = torch.arange(len(ids), dtype=torch.long).unsqueeze(0)
        h = w["embeddings.word_embeddings.weight"][tok]
        h = h + w["embeddings.position_embeddings.weight"][pos]
        h = h + w["embeddings.token_type_embeddings.weight"][torch.zeros_like(tok)]
        h = _layer_norm(h, w["embeddings.LayerNorm.weight"], w["embeddings.LayerNorm.bias"], eps=1e-12)

        for layer in range(self.n_layer):
            p = f"encoder.layer.{layer}"
            q = h @ w[f"{p}.attention.self.query.weight"].T + w[f"{p}.attention.self.query.bias"]
            k = h @ w[f"{p}.attention.self.key.weight"].T + w[f"{p}.attention.self.key.bias"]
            v = h @ w[f"{p}.attention.self.value.weight"].T + w[f"{p}.attention.self.value.bias"]
            q = q.view(1, -1, self.n_head, self.head_dim).transpose(1, 2)
            k = k.view(1, -1, self.n_head, self.head_dim).transpose(1, 2)
            v = v.view(1, -1, self.n_head, self.head_dim).transpose(1, 2)
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
            attn = torch.softmax(scores, dim=-1)
            out = (attn @ v).transpose(1, 2).contiguous().view(1, -1, self.dim)
            out = out @ w[f"{p}.attention.output.dense.weight"].T + w[f"{p}.attention.output.dense.bias"]
            h = _layer_norm(h + out, w[f"{p}.attention.output.LayerNorm.weight"],
                            w[f"{p}.attention.output.LayerNorm.bias"], eps=1e-12)
            ff = torch.nn.functional.gelu(
                h @ w[f"{p}.intermediate.dense.weight"].T + w[f"{p}.intermediate.dense.bias"]
            )
            ff = ff @ w[f"{p}.output.dense.weight"].T + w[f"{p}.output.dense.bias"]
            h = _layer_norm(h + ff, w[f"{p}.output.LayerNorm.weight"],
                            w[f"{p}.output.LayerNorm.bias"], eps=1e-12)
        vec = h[0].mean(axis=0).numpy().astype(np.float64)
        vec /= np.linalg.norm(vec) + 1e-12
        self._cache[key] = vec
        self._save_cache()
        return vec.copy()


class OpenSourceLanguageEncoder:
    """Fuses GPT-2 token manifolds (768-d) with MiniLM semantic phrase vectors (384-d)."""

    def __init__(self):
        self.token_encoder = GPT2ManifoldEncoder()
        self.semantic_encoder = MiniLMPhraseEncoder()
        self.token_dim = self.token_encoder.n_embd
        self.dim = self.semantic_encoder.dim

    def token_ids(self, text: str) -> list[int]:
        return self.token_encoder.token_ids(text)

    def token_strings(self, text: str) -> list[str]:
        return self.token_encoder.token_strings(text)

    def token_vectors(self, text: str) -> np.ndarray:
        """Real learned GPT-2 input embeddings for each BPE token: (m, 768)."""
        return self.token_encoder.token_vectors(text)

    def token_semantic_weights(self, text: str) -> np.ndarray:
        """Cosine similarity of each GPT-2 token vector to the phrase's token-mean vector."""
        vecs = self.token_vectors(text)
        if len(vecs) == 0:
            return np.zeros(0, dtype=np.float64)
        anchor = vecs.mean(axis=0)
        denom = np.linalg.norm(vecs, axis=-1) * np.linalg.norm(anchor) + 1e-12
        return (vecs @ anchor) / denom

    def phrase_embedding(self, text: str) -> np.ndarray:
        """Unit-normalized 384-d semantic phrase vector."""
        return self.semantic_encoder.encode(text)

    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text with the local distilgpt2 model."""
        return self.token_encoder.generate(prompt, **kwargs)


if __name__ == "__main__":
    enc = OpenSourceLanguageEncoder()
    phrase = "pull the fridge door open"
    print("GPT-2 tokens:", enc.token_strings(phrase))
    print("GPT-2 token IDs:", enc.token_ids(phrase))
    print("token vector shape:", enc.token_vectors(phrase).shape)
    e = enc.phrase_embedding(phrase)
    print("MiniLM semantic embedding:", e.shape, "norm:", float(np.linalg.norm(e)))
