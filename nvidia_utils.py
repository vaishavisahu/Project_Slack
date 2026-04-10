from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests

from env_utils import require_env


NVIDIA_CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_EMBED_URL = "https://integrate.api.nvidia.com/v1/embeddings"


@dataclass(frozen=True)
class NvidiaModels:
    chat_model: str = "nvidia/nemotron-3-nano-30b-a3b"
    embed_model: str = "nvidia/nv-embed-v1"  # 4096-dim


class NvidiaClient:
    def __init__(self, api_key: Optional[str] = None, models: Optional[NvidiaModels] = None):
        self.api_key = api_key or require_env("NVIDIA_API_KEY")
        self.models = models or NvidiaModels()

    @property
    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        NVIDIA embeddings endpoint supports batching by passing a list to `input`.
        Returns one embedding per input text (each embedding is a 4096-float list).
        """
        r = requests.post(
            NVIDIA_EMBED_URL,
            headers=self._headers,
            json={"model": self.models.embed_model, "input": texts},
            timeout=120,
        )
        r.raise_for_status()
        data = r.json()
        # data["data"] is a list of {index, embedding, ...}
        items = sorted(data["data"], key=lambda x: x.get("index", 0))
        return [it["embedding"] for it in items]

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 500) -> str:
        payload: Dict[str, Any] = {
            "model": self.models.chat_model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        r = requests.post(NVIDIA_CHAT_URL, headers=self._headers, json=payload, timeout=180)
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"]


