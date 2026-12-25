"""Honcho adapter for ``PeopleMemory`` (Honcho API v3, the self-hosted server's ``/v3`` routes).

Everything Honcho-specific stays in this module: the workspace, the peer each person maps to, the assistant's own peer
and how conversations become sessions. Mapping (``[memory.honcho]``):

* ``url``, ``workspace``; ``assistant_peer`` (default ``librarian``) speaks the replies.
* ``[memory.honcho.peers]`` person = peer id. A person with no entry uses their person id as the peer id, unless that
  id is a mapped peer or the assistant's (``owner``, ``librarian``): that is refused, never merged into someone else.
* ``context_max_conclusions`` (default 6, ranked by relevance to the utterance) and ``context_max_chars`` (default 500) bound the context text.
* The bearer key, if the server wants one, comes from ``SHIM_HONCHO_API_KEY`` in the environment and is never logged.

A conversation is one Honcho session, ``librarian-<conversation>``, holding every peer that spoke in it (a room with two
people is one session with both). The person is observed (``observe_me``); the assistant peer is not.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Collection, Mapping
from typing import Any

from librarian_memory.people import PersonId

log = logging.getLogger("librarian_memory")
_ID = re.compile(r"[^A-Za-z0-9_-]+")


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[^\W_]+", text.lower()) if len(w) > 2}


class HonchoError(RuntimeError):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _opener() -> urllib.request.OpenerDirector:
    """No ProxyHandler and no redirects: the bearer key goes only to the configured URL."""
    o = urllib.request.OpenerDirector()
    for h in (_NoRedirect(), urllib.request.HTTPHandler(), urllib.request.HTTPSHandler(),
              urllib.request.HTTPDefaultErrorHandler(), urllib.request.HTTPErrorProcessor()):
        o.add_handler(h)
    return o


def session_id(conversation: str) -> str:
    """A Honcho session id (``^[A-Za-z0-9_-]+$``, at most 512) for one conversation."""
    return ("librarian-" + (_ID.sub("-", conversation).strip("-") or "default"))[:512]


class HonchoClient:
    def __init__(self, url: str, workspace: str, *, timeout_s: float = 2.0, key: str | None = None) -> None:
        if not url.startswith(("http://", "https://")) or not workspace:
            raise ValueError("Honcho needs an http(s) url and a workspace")
        self.base = f"{url.rstrip('/')}/v3/workspaces/{urllib.parse.quote(workspace, safe='')}"
        self.timeout_s, self._key, self._open = timeout_s, key, _opener()

    def call(self, method: str, path: str, body: Any = None, query: Mapping[str, Any] | None = None) -> Any:
        url = self.base + path + (("?" + urllib.parse.urlencode({k: v for k, v in query.items() if v is not None}))
                                  if query else "")
        h = {"Content-Type": "application/json"}
        if self._key:
            h["Authorization"] = f"Bearer {self._key}"
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url, data, h, method=method)
        try:
            with self._open.open(req, timeout=self.timeout_s) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            raise HonchoError(f"Honcho {method} {path.split('?')[0]}: HTTP {e.code}") from None
        return json.loads(raw) if raw else None


def _peer_path(peer: str) -> str:
    return "/peers/" + urllib.parse.quote(peer, safe="")


class HonchoPeopleMemory:
    name = "honcho"

    def __init__(self, client: HonchoClient, *, peers: Mapping[str, str] | None = None, assistant_peer: str = "librarian",
                 max_conclusions: int = 6, max_chars: int = 500) -> None:
        self.client, self.assistant_peer = client, assistant_peer
        self.peers = dict(peers or {})
        self.max_conclusions, self.max_chars = max_conclusions, max_chars
        self._ready_peers: set[str] = set()
        self._sessions: dict[str, set[str]] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], env: Mapping[str, str] | None = None) -> HonchoPeopleMemory:
        h = (cfg.get("memory") or {}).get("honcho") or {}
        e = os.environ if env is None else env
        url = e.get("SHIM_HONCHO_URL") or h.get("url") or ""
        workspace = e.get("SHIM_HONCHO_WORKSPACE") or h.get("workspace") or ""
        client = HonchoClient(url, workspace, timeout_s=float(h.get("timeout_s", 2.0)),
                              key=e.get("SHIM_HONCHO_API_KEY") or None)
        peers = h.get("peers") or {}
        if not all(isinstance(k, str) and isinstance(v, str) and v for k, v in peers.items()):
            raise ValueError("[memory.honcho.peers] maps person names to non-empty peer ids")
        return cls(client, peers=peers, assistant_peer=str(h.get("assistant_peer", "librarian")),
                   max_conclusions=int(h.get("context_max_conclusions", 6)),
                   max_chars=int(h.get("context_max_chars", 500)))

    def peer(self, person: PersonId) -> str:
        key = person.strip().lower()
        if key in self.peers:
            return self.peers[key]
        derived = _ID.sub("-", key)
        if not derived or derived in self.peers.values() or derived == self.assistant_peer:
            raise ValueError("a person with no peer mapping would collide with another peer id")
        return derived

    # ------------------------------------------------------------------ reads
    def context(self, person: PersonId, utterance: str) -> str:
        # Ranked by relevance to the words and kept short: Honcho's derived conclusions can be wrong, so fewer is safer.
        q = {"max_conclusions": self.max_conclusions}
        if utterance.strip():
            q |= {"search_query": utterance[:300], "search_top_k": self.max_conclusions, "include_most_frequent": "false"}
        out = self.client.call("GET", _peer_path(self.peer(person)) + "/context", query=q) or {}
        text = str(out.get("representation") or "").strip()
        if not text and "search_query" in q:  # nothing relevant to these words: the person's short general context
            out = self.client.call("GET", _peer_path(self.peer(person)) + "/context",
                                   query={"max_conclusions": self.max_conclusions}) or {}
            text = str(out.get("representation") or "").strip()
        card = out.get("peer_card")
        if isinstance(card, list) and card:
            text = "\n".join(str(c) for c in card) + ("\n" + text if text else "")
        return text[: self.max_chars]

    def search(self, person: PersonId, query: str, limit: int = 5) -> list[str]:
        """The person's own conclusions (remembered facts and what Honcho derived), then their messages."""
        peer = self.peer(person)
        facts = self.client.call("POST", "/conclusions/query", {"query": query, "top_k": limit,
                                                                 "filters": {"observer": peer, "observed": peer}}) or []
        said = [m for m in self.client.call("POST", _peer_path(peer) + "/search", {"query": query, "limit": limit}) or []
                if isinstance(m, dict) and not (m.get("metadata") or {}).get("forgotten")]
        out = [str(m.get("content") or "") for m in [*facts, *said] if isinstance(m, dict) and m.get("content")]
        return list(dict.fromkeys(out))[:limit]

    # ------------------------------------------------------------------ writes
    def _ensure_peer(self, peer: str) -> None:
        if peer in self._ready_peers:
            return
        self.client.call("POST", "/peers", {"id": peer})
        with self._lock:
            self._ready_peers.add(peer)

    def _ensure_session(self, sid: str, peer: str) -> None:
        with self._lock:
            known = self._sessions.get(sid)
        if known is not None and peer in known:
            return
        for p in (peer, self.assistant_peer):
            self._ensure_peer(p)
        cfg = {peer: {"observe_me": True}, self.assistant_peer: {"observe_me": False}}
        if known is None:
            self.client.call("POST", "/sessions", {"id": sid, "metadata": {"source": "librarian"}, "peers": cfg})
        else:  # a second person joined the conversation: same session, one more peer
            self.client.call("POST", f"/sessions/{sid}/peers", {peer: cfg[peer]})
        with self._lock:
            self._sessions.setdefault(sid, set()).add(peer)

    def write_turn(self, session: str, person: PersonId, text: str, reply: str) -> None:
        sid, peer = session_id(session), self.peer(person)
        self._ensure_session(sid, peer)
        msgs = [{"peer_id": peer, "content": text[:25000], "metadata": {"source": "librarian"}}]
        if reply.strip():
            msgs.append({"peer_id": self.assistant_peer, "content": reply[:25000], "metadata": {"source": "librarian"}})
        self.client.call("POST", f"/sessions/{sid}/messages", {"messages": msgs})

    def remember(self, person: PersonId, fact: str, session: str) -> None:
        peer = self.peer(person)
        self._ensure_peer(peer)
        self.client.call("POST", "/conclusions",
                         {"conclusions": [{"content": fact, "observer_id": peer, "observed_id": peer}]})

    def forget(self, person: PersonId, query: str) -> int:
        """Delete the person's conclusions that contain every word of ``query``, and mark their matching messages
        forgotten (Honcho cannot delete a message; ``search`` skips marked ones). Returns how many were removed."""
        words = _words(query)
        return self._forget(person, [query], lambda content: words <= _words(content)) if words else 0

    def forget_texts(self, person: PersonId, texts: Collection[str]) -> int:
        """The same for what says exactly one of these."""
        exact = {t.strip() for t in texts} - {""}
        return self._forget(person, sorted(exact), lambda content: content.strip() in exact) if exact else 0

    def _forget(self, person: PersonId, queries: list[str], match: Callable[[str], bool]) -> int:
        peer, n = self.peer(person), 0
        listed: list[dict[str, Any]] = []  # every page is read before deleting: a delete shifts the later pages
        number = 1
        while True:
            page = self.client.call("POST", "/conclusions/list",
                                    {"filters": {"observer_id": peer, "observed_id": peer}},
                                    query={"size": 100, "page": number}) or {}
            items = page.get("items") or []
            listed.extend(items)
            pages = page.get("pages")
            if not items or (number >= int(pages) if pages is not None else len(items) < 100):
                break
            number += 1
        for c in listed:
            if c.get("id") and match(str(c.get("content") or "")):
                self.client.call("DELETE", "/conclusions/" + urllib.parse.quote(str(c["id"]), safe=""))
                n += 1
        found = [m for q in queries for m in self.client.call("POST", _peer_path(peer) + "/search", {"query": q, "limit": 50}) or []]
        for m in {(m.get("session_id"), m.get("id")): m for m in found}.values():
            if m.get("peer_id") == peer and match(str(m.get("content") or "")):
                self.client.call("PUT", f"/sessions/{m['session_id']}/messages/{m['id']}",
                                 {"metadata": {**(m.get("metadata") or {}), "forgotten": True}})
                n += 1
        return n

    def capabilities(self) -> dict[str, bool]:
        return {"semantic_search": True, "dialectic": True, "remote": True}
