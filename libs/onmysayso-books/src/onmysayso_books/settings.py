"""The ``books`` section of the settings: where the owner's books and reading places are, and who may hear them."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from onmysayso_client.settings import Endpoint, endpoint

from onmysayso_books.place import PlaceConfigError, validate_server_url

_KEYS = frozenset({"url", "user", "password_env", "owner", "other_adults", "calibre", "tts", "voice", "opds", "koreader"})
_LOGIN_KEYS = ("url", "user", "password_env")


@dataclass(frozen=True)
class Login:
    url: str
    user: str = ""
    password: str = field(default="", repr=False)


@dataclass(frozen=True)
class BooksConfig:
    """The owner's books (off when omitted). The sources are a Booklore account (``url``), an OPDS catalog (``opds``), a Calibre
    library folder (``calibre``) and the folder of ``media.ebooks``, each used when it is set. ``koreader`` is the KOReader sync
    login whose reading place goes before every source's own."""

    url: str = ""
    user: str = ""
    password: str = field(default="", repr=False)
    owner: str = ""  # whose account it is: the person of a device or attested account. Only they are answered from it
    other_adults: bool = False  # true: every identified grown-up is answered from it
    calibre: Path | None = None
    tts: Endpoint | None = None  # the Wyoming voice server that reads; absent: the one of ``media.ebooks``
    voice: str | None = None
    opds: Login | None = None
    koreader: Login | None = None


def _login(raw: Any, name: str, environ: Mapping[str, str], *, may_be_open: bool = False) -> Login:
    if not isinstance(raw, dict) or set(raw) - set(_LOGIN_KEYS):
        raise ValueError(f"{name} must be an object with url, user and password_env")
    try:
        url = validate_server_url(str(raw.get("url") or "").strip())
    except PlaceConfigError as exc:
        raise ValueError(f"{name}.url invalid: {exc}") from exc
    user = str(raw.get("user") or "").strip()
    env = raw.get("password_env")
    if may_be_open and not user and env is None:
        return Login(url)
    if not user:
        raise ValueError(f"{name}.user must be a non-empty string")
    if not isinstance(env, str) or not env.strip():
        raise ValueError(f"{name}.password_env must be an environment variable name")
    password = environ.get(env.strip(), "").strip()
    if not password:
        raise ValueError(f"{name}.password_env: environment variable {env.strip()!r} is unset or empty")
    return Login(url, user, password)


def parse_books(raw: Any, *, environ: Mapping[str, str], known: set[str], here: Any, places: Mapping[str, Any]) -> BooksConfig | None:
    """``here`` and ``places``: the home's speaker settings and each other place, any of which may name an ebook folder."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("books must be an object")
    if extra := set(raw) - _KEYS:
        raise ValueError(f"unknown books config key(s): {sorted(extra)}")
    booklore = None
    if any(raw.get(k) is not None for k in _LOGIN_KEYS):
        booklore = _login({k: raw[k] for k in _LOGIN_KEYS if k in raw}, "books", environ)
    opds = _login(raw["opds"], "books.opds", environ, may_be_open=True) if raw.get("opds") is not None else None
    koreader = _login(raw["koreader"], "books.koreader", environ) if raw.get("koreader") is not None else None
    calibre = raw.get("calibre")
    if calibre is not None and not (isinstance(calibre, str) and calibre.strip()):
        raise ValueError("books.calibre must be the folder of a Calibre library")
    if booklore is None and opds is None and calibre is None and not any(
            getattr(s, "ebooks", None) is not None for s in (here, *(getattr(p, "media", None) for p in places.values()))):
        raise ValueError("books needs a source: url, user and password_env (Booklore), opds, calibre, or media.ebooks")
    tts = None
    if raw.get("tts") is not None:
        errors: list[str] = []
        tts = endpoint(raw, "tts", errors)
        if errors:
            raise ValueError(f"books: {errors[0]}")
    voice = raw.get("voice")
    if voice is not None and not (isinstance(voice, str) and voice.strip()):
        raise ValueError("books.voice must be the name of a voice")
    owner = raw.get("owner", "")
    if not isinstance(owner, str) or ("owner" in raw and owner not in known):
        raise ValueError("books.owner must be the person of a device or attested account")
    if not isinstance(other := raw.get("other_adults", False), bool):
        raise ValueError("books.other_adults must be boolean")
    main = booklore or Login("")
    return BooksConfig(url=main.url, user=main.user, password=main.password, owner=owner, other_adults=other,
                       calibre=Path(calibre).expanduser() if calibre is not None else None, tts=tts, voice=voice,
                       opds=opds, koreader=koreader)
