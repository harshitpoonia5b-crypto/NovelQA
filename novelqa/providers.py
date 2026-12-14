"""OpenAI-compatible AI providers: paid ones, free tiers, and free models that run on your own PC.

Free tiers have low rate limits (requests per minute, and often a daily cap); the preset rpm keeps requests
under the usual limit, and the tool stops cleanly with a message when a daily cap is reached (answers so far
are cached, so the next run continues where it stopped). Model names change often: use "List models".
Content rules: hosted providers (OpenAI, Gemini, Groq ...) all have content policies; for 19+ novels a local
model (Ollama or LM Studio) or a provider that allows such content is the safer choice.
"""
from __future__ import annotations

from urllib.parse import urlparse

PROVIDERS = {
    "openai": {"label": "OpenAI", "base_url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY",
               "signup": "https://platform.openai.com/api-keys"},
    "nanogpt": {"label": "NanoGPT", "base_url": "https://api.nano-gpt.com/api/v1", "key_env": "NANOGPT_API_KEY",
                "signup": "https://nano-gpt.com/api"},
    "openrouter": {"label": "OpenRouter (free models end in :free)", "base_url": "https://openrouter.ai/api/v1",
                   "key_env": "OPENROUTER_API_KEY", "signup": "https://openrouter.ai/keys", "free": True,
                   "rpm": 16, "model_filter": ":free"},
    "gemini": {"label": "Google Gemini (free tier)",
               "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
               "key_env": "GEMINI_API_KEY", "signup": "https://aistudio.google.com/apikey", "free": True, "rpm": 8},
    "groq": {"label": "Groq (free tier)", "base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
             "signup": "https://console.groq.com/keys", "free": True, "rpm": 25},
    "cerebras": {"label": "Cerebras (free tier)", "base_url": "https://api.cerebras.ai/v1",
                 "key_env": "CEREBRAS_API_KEY", "signup": "https://cloud.cerebras.ai", "free": True, "rpm": 25},
    "mistral": {"label": "Mistral (free Experiment plan)", "base_url": "https://api.mistral.ai/v1",
                "key_env": "MISTRAL_API_KEY", "signup": "https://console.mistral.ai/api-keys", "free": True,
                "rpm": 50},
    "ollama": {"label": "Ollama (free, runs on your PC)", "base_url": "http://localhost:11434/v1", "key_env": "",
               "signup": "https://ollama.com/download", "free": True, "local": True},
    "lmstudio": {"label": "LM Studio (free, runs on your PC)", "base_url": "http://localhost:1234/v1",
                 "key_env": "", "signup": "https://lmstudio.ai", "free": True, "local": True},
}


def is_local(base_url: str) -> bool:
    host = (urlparse(base_url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local")


def preset_for(base_url: str) -> dict:
    """The provider preset whose address matches base_url ({} for unknown endpoints)."""
    url = base_url.rstrip("/").lower()
    for p in PROVIDERS.values():
        if url == p["base_url"].lower():
            return p
    return {"local": True} if is_local(base_url) else {}


def needs_key(provider: str, base_url: str = "") -> bool:
    if provider in PROVIDERS:
        return not PROVIDERS[provider].get("local")
    return not is_local(base_url)
