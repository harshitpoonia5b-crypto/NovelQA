"""Saved API keys ("key profiles"): for example OpenAI for normal novels and NanoGPT for 19+ novels.

Each profile has a name, a provider (openai, nanogpt or custom), the key, and optionally its own base URL and
default model. The window's key manager edits them; the command line uses one with --ai-key-profile NAME.
Which profile each novel uses is remembered too, so picking a novel picks its key.

Stored in data/keys.json next to the program (see paths.py). On Windows every key is encrypted for the
current Windows user (DPAPI): the file is useless on another account or computer. Elsewhere keys are stored
as plain text, so keep the file private.
"""
from __future__ import annotations

import base64
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from .providers import PROVIDERS, needs_key

PROVIDER_CHOICES = tuple(PROVIDERS) + ("custom",)


def default_path() -> Path:
    from .paths import data_dir
    return data_dir() / "keys.json"


# ---- Windows DPAPI (encrypts for the current Windows user; nothing to remember or type)

def encryption_available() -> bool:
    return sys.platform.startswith("win")


def _dpapi(data: bytes, protect: bool) -> bytes:
    import ctypes
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    crypt32, kernel32 = ctypes.windll.crypt32, ctypes.windll.kernel32
    func = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    func.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p,
                     wintypes.DWORD, ctypes.POINTER(Blob)]
    func.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    buf = ctypes.create_string_buffer(data, len(data))
    blob_in = Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    blob_out = Blob()
    if not func(ctypes.byref(blob_in), None, None, None, None, 0x1, ctypes.byref(blob_out)):   # UI_FORBIDDEN
        raise OSError("Windows could not " + ("encrypt" if protect else "decrypt") + " the key")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(ctypes.cast(blob_out.pbData, ctypes.c_void_p))


def _seal(key: str) -> dict:
    if encryption_available():
        try:
            return {"key_dpapi": base64.b64encode(_dpapi(key.encode("utf-8"), True)).decode("ascii")}
        except (OSError, AttributeError, ValueError):
            pass
    return {"key": key}


def _unseal(stored: dict) -> str:
    if stored.get("key_dpapi"):
        try:
            return _dpapi(base64.b64decode(stored["key_dpapi"]), False).decode("utf-8")
        except (OSError, AttributeError, ValueError):
            return ""                    # other Windows user or computer: the key has to be entered again
    return str(stored.get("key", ""))


# ---- profiles

@dataclass
class KeyProfile:
    name: str
    provider: str = "openai"     # openai | nanogpt | custom
    key: str = ""
    base_url: str = ""           # blank = the provider's usual address (required for custom)
    model: str = ""              # default model for this key (blank = keep the model chosen in the window)
    note: str = ""               # e.g. "19+ novels"

    def needs_key(self) -> bool:
        return needs_key(self.provider, self.endpoint())

    def endpoint(self) -> str:
        if self.base_url.strip():
            return self.base_url.strip()
        return PROVIDERS.get(self.provider, PROVIDERS["openai"])["base_url"]

    def label(self) -> str:
        return f"{self.provider}{' · ' + self.model if self.model else ''}{' · ' + self.note if self.note else ''}"


class KeyStore:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else default_path()
        self.profiles: dict[str, KeyProfile] = {}
        self.novels: dict[str, str] = {}          # novel name -> profile name
        self.unreadable: list[str] = []          # profiles whose key could not be decrypted here
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        for item in data.get("profiles", []) if isinstance(data, dict) else []:
            if not isinstance(item, dict) or not str(item.get("name", "")).strip():
                continue
            key = _unseal(item)
            if item.get("key_dpapi") and not key:
                self.unreadable.append(item["name"])
            p = KeyProfile(name=str(item["name"]).strip(), provider=str(item.get("provider", "openai")), key=key,
                           base_url=str(item.get("base_url", "")), model=str(item.get("model", "")),
                           note=str(item.get("note", "")))
            if p.provider not in PROVIDER_CHOICES:
                p.provider = "custom" if p.base_url else "openai"
            self.profiles[p.name] = p
        if isinstance(data, dict) and isinstance(data.get("novels"), dict):
            self.novels = {str(k): str(v) for k, v in data["novels"].items() if str(v) in self.profiles}

    def names(self) -> list[str]:
        return list(self.profiles)

    def get(self, name: str) -> KeyProfile | None:
        return self.profiles.get((name or "").strip())

    def put(self, profile: KeyProfile, old_name: str | None = None) -> None:
        """Add (old_name None) or update a profile; renaming keeps its novels."""
        profile.name = profile.name.strip()
        if not profile.name:
            raise ValueError("Give the key a name.")
        if old_name is None and profile.name in self.profiles:
            raise ValueError(f"There is already a key called “{profile.name}”.")
        if profile.provider not in PROVIDER_CHOICES:
            raise ValueError(f"Unknown provider: {profile.provider}")
        if profile.provider == "custom" and not profile.base_url.strip():
            raise ValueError("A custom provider needs its base URL (for example https://example.com/v1).")
        if old_name and old_name != profile.name:
            if profile.name in self.profiles:
                raise ValueError(f"There is already a key called “{profile.name}”.")
            items = [(profile.name if n == old_name else n, p) for n, p in self.profiles.items()]
            self.profiles = {n: (profile if n == profile.name else p) for n, p in items}
            self.novels = {nv: (profile.name if pn == old_name else pn) for nv, pn in self.novels.items()}
        else:
            self.profiles[profile.name] = profile

    def delete(self, name: str) -> None:
        self.profiles.pop(name, None)
        self.novels = {nv: pn for nv, pn in self.novels.items() if pn != name}

    def profile_for_novel(self, novel: str) -> str | None:
        name = self.novels.get((novel or "").strip())
        return name if name in self.profiles else None

    def remember(self, novel: str, profile: str) -> None:
        if novel.strip() and profile in self.profiles:
            self.novels[novel.strip()] = profile

    def save(self) -> Path:
        out = []
        for p in self.profiles.values():
            item = {k: v for k, v in asdict(p).items() if k != "key" and v}
            item.update(name=p.name, provider=p.provider)
            item.update(_seal(p.key))
            out.append(item)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"version": 1, "profiles": out, "novels": self.novels}, ensure_ascii=False,
                                        indent=1), encoding="utf-8")
        return self.path
