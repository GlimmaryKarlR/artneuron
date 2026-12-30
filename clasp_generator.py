"""ClaspOS gateway generator backend for ArtNueron.

Instead of a baked-in local model, this generator asks the local ClaspOS active
gateway for responses from ALL configured models/providers and merges them into
the learn loop. Every candidate carries provenance so ArtNueron's own generated
output is never mistaken for new ground truth (no feedback loop of bad data).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

DEFAULT_CLASP_URL = "http://127.0.0.1:3000"


class ClaspGeneratorError(RuntimeError):
    pass


class ClaspGenerator:
    """Pluggable `generate()` backend backed by ClaspOS's active gateway."""

    def __init__(self, base_url: str = DEFAULT_CLASP_URL, timeout: float = 90.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate_candidates(
        self, prompt: str, n_candidates: int = 6, temperature: float = 0.8
    ) -> list[dict[str, Any]]:
        body = json.dumps(
            {"prompt": prompt, "n": max(1, int(n_candidates)), "temperature": float(temperature)}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/artneuron/responses",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            raise ClaspGeneratorError(
                f"ClaspOS gateway unreachable at {self.base_url}/api/artneuron/responses: {exc}"
            ) from exc
        if not data.get("success"):
            raise ClaspGeneratorError(f"ClaspOS gateway error: {data.get('error', 'unknown')}")
        out: list[dict[str, Any]] = []
        for item in data.get("responses", []):
            text = str(item.get("text") or "").strip()
            if len(text) < 8:
                continue
            out.append(
                {
                    "text": text,
                    "provider": str(item.get("provider") or "clasp"),
                    "model": str(item.get("model") or ""),
                    "provenance": f"clasp:{item.get('provider') or 'gateway'}",
                }
            )
        return out

    def generate(self, prompt: str, **kwargs: Any) -> str:
        """Single-response compatibility shim behind the same generate() interface."""
        candidates = self.generate_candidates(
            prompt,
            n_candidates=int(kwargs.get("n_candidates", 1)),
            temperature=float(kwargs.get("temperature", 0.8)),
        )
        if not candidates:
            raise ClaspGeneratorError("ClaspOS returned no usable responses")
        return candidates[0]["text"]
