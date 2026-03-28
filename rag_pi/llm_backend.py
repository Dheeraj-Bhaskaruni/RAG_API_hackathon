"""
LLM backend abstraction — auto-detects the best available backend.

Priority:
  1. hailo-ollama (Hailo-10H accelerator, Ollama API on port 8000)
  2. Ollama (CPU/GPU, port 11434)
  3. Any OpenAI-compatible server (vLLM, etc.)
  4. llama-cpp-python (CPU, direct GGUF)

Each backend exposes a single interface:
    complete(messages, max_tokens, temperature) -> str
"""

import logging
import os
from pathlib import Path
from typing import Optional

log = logging.getLogger("rag_pi")


# ---------------------------------------------------------------------------
# Backend: Ollama API (covers hailo-ollama + regular ollama)
# ---------------------------------------------------------------------------

class OllamaBackend:
    """Talk to hailo-ollama or regular ollama via /api/chat endpoint."""

    def __init__(self, base_url: str, model: str = "qwen2.5-instruct:1.5b"):
        import httpx
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = httpx.Client(timeout=120.0)
        log.info(f"Ollama backend: {self.base_url} model={self.model}")

    def complete(self, messages: list[dict], max_tokens: int = 512,
                 temperature: float = 0.3) -> str:
        try:
            resp = self._client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "num_predict": max_tokens,
                        "temperature": temperature,
                    },
                },
            )
            resp.raise_for_status()
            data = resp.json()
            t = data["message"]["content"].strip()
            # Strip thinking tags
            if "</think>" in t:
                t = t.split("</think>")[-1].strip()
            elif t.startswith("<think>"):
                t = t[len("<think>"):].strip()
            return t
        except Exception as e:
            return f"[Ollama backend error: {e}]"

    @staticmethod
    def probe(base_url: str) -> bool:
        """Check if an Ollama-compatible server is responding."""
        try:
            import httpx
            r = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=3.0)
            if r.status_code == 200:
                return True
            # hailo-ollama may not have /api/tags, try root
            r = httpx.get(base_url.rstrip("/"), timeout=3.0)
            return r.status_code == 200
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Backend: OpenAI-compatible server (vLLM, text-generation-inference, etc.)
# ---------------------------------------------------------------------------

class OpenAIBackend:
    """Talk to any OpenAI-compatible local server."""

    def __init__(self, base_url: str, model: str = "default",
                 api_key: str = "not-needed"):
        import httpx
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self._client = httpx.Client(timeout=120.0)
        log.info(f"OpenAI-compat backend: {self.base_url} model={self.model}")

    def complete(self, messages: list[dict], max_tokens: int = 512,
                 temperature: float = 0.3) -> str:
        try:
            resp = self._client.post(
                f"{self.base_url}/v1/chat/completions",
                json={
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "stream": False,
                },
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            return f"[OpenAI backend error: {e}]"

    @staticmethod
    def probe(base_url: str) -> bool:
        try:
            import httpx
            r = httpx.get(f"{base_url.rstrip('/')}/v1/models", timeout=3.0)
            return r.status_code == 200
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Backend: llama-cpp-python (CPU direct)
# ---------------------------------------------------------------------------

class LlamaCppBackend:
    """Run GGUF model directly on CPU via llama-cpp-python."""

    def __init__(self, model_path: str, n_ctx: int = 2048):
        from llama_cpp import Llama
        log.info(f"Loading llama.cpp (CPU): {Path(model_path).name} ctx={n_ctx}")
        self._llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=max(1, (os.cpu_count() or 4) - 1),
            n_gpu_layers=0,  # CPU only on Pi
            use_mmap=True,
            verbose=False,
        )

    def complete(self, messages: list[dict], max_tokens: int = 512,
                 temperature: float = 0.3) -> str:
        try:
            r = self._llm.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.9,
                stop=["<|im_end|>", "<|endoftext|>"],
            )
            t = r["choices"][0]["message"]["content"].strip()
            if "</think>" in t:
                t = t.split("</think>")[-1].strip()
            elif t.startswith("<think>"):
                t = t[len("<think>"):].strip()
            return t
        except Exception as e:
            return f"[LLM error: {e}]"


# ---------------------------------------------------------------------------
# Auto-detect best backend
# ---------------------------------------------------------------------------

MODELS = {
    "qwen3-1.7b": {
        "repo": "Qwen/Qwen3-1.7B-GGUF",
        "file": "Qwen3-1.7B-Q8_0.gguf",
        "ram": "~1.8 GB", "ctx": 2048,
        "desc": "Qwen3 1.7B Q8 — best for Pi 5 8GB",
    },
    "qwen2.5-3b": {
        "repo": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "file": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "ram": "~2.0 GB", "ctx": 2048,
        "desc": "Qwen 2.5 3B Q4 — more capable, needs more RAM",
    },
    "qwen3-1.7b-q4": {
        "repo": "Qwen/Qwen3-1.7B-GGUF",
        "file": "Qwen3-1.7B-Q4_K_M.gguf",
        "ram": "~1.2 GB", "ctx": 2048,
        "desc": "Qwen3 1.7B Q4 — smallest, fastest",
    },
}


def _download_model(model_key: str, model_dir: Path) -> Path:
    info = MODELS[model_key]
    path = model_dir / info["file"]
    if not path.exists():
        log.info(f"Downloading {info['file']}...")
        from huggingface_hub import hf_hub_download
        hf_hub_download(
            repo_id=info["repo"], filename=info["file"],
            local_dir=str(model_dir),
        )
    return path


def create_backend(
    model_key: str = "qwen3-1.7b",
    model_dir: Path = Path("./rag_data/models"),
    server_url: Optional[str] = None,
    server_model: Optional[str] = None,
):
    """
    Auto-detect and create the best available LLM backend.

    Priority:
      1. Explicit server_url (if provided and responding)
      2. hailo-ollama at localhost:8000 (Hailo-10H accelerator)
      3. Ollama at localhost:11434 (CPU)
      4. llama-cpp-python CPU fallback (downloads GGUF)

    Returns: (backend_instance, backend_name)
    """
    model_dir.mkdir(parents=True, exist_ok=True)

    # 1. Explicit server URL — try Ollama API first, then OpenAI
    if server_url:
        if OllamaBackend.probe(server_url):
            return OllamaBackend(server_url, model=server_model or "qwen2.5-instruct:1.5b"), "custom-ollama"
        if OpenAIBackend.probe(server_url):
            return OpenAIBackend(server_url, model=server_model or "default"), "custom-openai"
        log.warning(f"Server at {server_url} not responding, trying fallbacks...")

    # 2. hailo-ollama (default port 8000, Ollama API format)
    hailo_url = os.environ.get("HAILO_GENAI_URL", "http://localhost:8000")
    if OllamaBackend.probe(hailo_url):
        log.info("hailo-ollama detected! (Hailo-10H accelerator)")
        return OllamaBackend(hailo_url, model=server_model or "qwen2.5-instruct:1.5b"), "hailo"

    # 3. Regular Ollama (default port 11434)
    ollama_url = "http://localhost:11434"
    if OllamaBackend.probe(ollama_url):
        log.info("Ollama server detected!")
        return OllamaBackend(ollama_url, model=server_model or "qwen2.5:3b"), "ollama"

    # 4. llama-cpp-python CPU fallback
    log.info("No AI server detected, using llama.cpp CPU backend")
    info = MODELS[model_key]
    path = _download_model(model_key, model_dir)
    return LlamaCppBackend(str(path), n_ctx=info.get("ctx", 2048)), "llama.cpp"
