"""Router factories shared by the PTT demo and the HA voice shim: the hosted Jev router (head refit from the dev
split, dev answers cached on disk) and the local OpenAI-compatible router chain with its fallbacks."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from librarian_providers.local import studio_key, tcp_reachable

log = logging.getLogger(__name__)
STATE_DIR = Path.home() / "onmysayso-data" / "runs" / "ptt"


def make_hosted_router(state_dir: Path | None = None):
    """Jev 1.14 + softmax head via OpenCode Go /systemone (unmetered, billing_source guarded).

    The head is refit deterministically from the dev split; dev answers are cached on disk after the first run
    so later starts make no dev calls.
    """
    from librarian_router.intents import load
    from librarian_router.hosted import DecisionsRouter, GoDecisionsRouter
    r = GoDecisionsRouter("jev-1.14", "head")
    dev = [x for x in load() if x["split"] == "dev"]
    state_dir = state_dir or STATE_DIR
    cache = state_dir / "jev_dev_answers.json"
    if cache.exists():
        for t, (ans, ms, usd) in json.loads(cache.read_text()).items():
            DecisionsRouter.cache[(r.model, t)] = (ans, ms, usd)
    r.fit([x["text"] for x in dev], [x["skill"] for x in dev])
    state_dir.mkdir(parents=True, exist_ok=True)
    texts = {x["text"] for x in dev}  # dev answers only, so live turns are never served from cache
    cache.write_text(json.dumps({t: v for (m, t), v in DecisionsRouter.cache.items()
                                 if m == r.model and t in texts}))
    return r


def make_local_router(model: str = "llama3.2:3b", base: str | None = None, fallback_model: str | None = None,
                      backup: tuple[str, str] | None = None):
    """Ollama SmallLLMRouter, or (with ``base``) an OpenAI-compatible router, then the ``(base, model)`` backup
    (the second model server) when reachable, then the Ollama fallback."""
    from librarian_router.route import OpenAISmallLLMRouter, SmallLLMRouter
    if not base:
        return SmallLLMRouter(model)
    chain = SmallLLMRouter(fallback_model) if fallback_model else None
    for b_base, b_model in ([backup] if backup and backup[0] else []) + [(base, model)]:
        r = OpenAISmallLLMRouter(b_model, b_base.rstrip("/") + "/v1", api_key=studio_key())
        chain = r if chain is None else FallbackRouter(r, chain, reachable=lambda u=b_base: tcp_reachable(u))
    return chain


class FallbackRouter:
    """Primary router (the model server) with an automatic fallback (Ollama on this computer) when unreachable or failing."""

    def __init__(self, primary, fallback, reachable=lambda: True) -> None:
        self.primary, self.fallback, self.reachable = primary, fallback, reachable
        self.name = f"{primary.name}|{fallback.name}"

    def route(self, text: str):
        if self.reachable():
            try:
                return self.primary.route(text)
            except Exception as e:  # noqa: BLE001 - fallback stage, error logged
                log.warning("router %s failed, using %s: %s", self.primary.name, self.fallback.name, e)
        else:
            log.warning("router %s unreachable, using %s", self.primary.name, self.fallback.name)
        return self.fallback.route(text)
