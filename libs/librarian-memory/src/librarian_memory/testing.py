"""A fake Honcho server on loopback for tests (the v3 routes the adapter uses). Synthetic data only."""

from __future__ import annotations

import datetime
import json
import re
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def _words(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]{3,}", text.lower()))


class FakeHoncho:
    def __init__(self) -> None:
        self.peers: set[str] = set()
        self.session_peers: dict[str, dict[str, Any]] = {}
        self.messages: dict[str, list[dict[str, Any]]] = {}
        self.conclusions: list[dict[str, Any]] = []
        self.deleted: list[dict[str, Any]] = []
        self.auth: list[str | None] = []
        self.requests: list[tuple[str, str]] = []
        self.queries: list[dict[str, str]] = []
        self.fail_with: int | None = None
        self.delay_s = 0.0
        fake = self

        class H(BaseHTTPRequestHandler):
            def _reply(self, obj: Any, code: int = 200) -> None:
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _handle(self, method: str) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"null")
                url = urllib.parse.urlparse(self.path)
                fake.auth.append(self.headers.get("Authorization"))
                fake.requests.append((method, url.path))
                fake.queries.append(dict(urllib.parse.parse_qsl(url.query)))
                if fake.delay_s:
                    threading.Event().wait(fake.delay_s)
                if fake.fail_with:
                    self._reply({"detail": "synthetic failure"}, fake.fail_with)
                    return
                m = re.match(r"^/v3/workspaces/[^/]+(/.*)$", url.path)
                self._reply(*fake.route(method, urllib.parse.unquote(m[1]) if m else "", body,
                                        dict(urllib.parse.parse_qsl(url.query))))

            def do_GET(self) -> None:
                self._handle("GET")

            def do_POST(self) -> None:
                self._handle("POST")

            def do_PUT(self) -> None:
                self._handle("PUT")

            def do_DELETE(self) -> None:
                self._handle("DELETE")

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def facts(self, peer: str) -> list[str]:
        return [c["content"] for c in self.conclusions if c["observed_id"] == peer]

    def route(self, method: str, path: str, body: Any, query: dict[str, str]) -> tuple[Any, int]:
        if method == "GET" and (m := re.match(r"^/peers/([^/]+)/context$", path)):
            return {"peer_id": m[1], "target_id": m[1], "representation": "\n".join(self.facts(m[1])),
                    "peer_card": None}, 200
        if method == "POST" and path == "/peers":
            self.peers.add(body["id"])
            return {"id": body["id"]}, 200
        if method == "POST" and path == "/sessions":
            self.session_peers.setdefault(body["id"], {}).update(body.get("peers") or {})
            return {"id": body["id"]}, 200
        if method == "POST" and (m := re.match(r"^/sessions/([^/]+)/peers$", path)):
            self.session_peers.setdefault(m[1], {}).update(body)
            return {"id": m[1]}, 200
        if method == "POST" and (m := re.match(r"^/sessions/([^/]+)/messages$", path)):
            if m[1] not in self.session_peers:
                return {"detail": "session not found"}, 404
            msgs = self.messages.setdefault(m[1], [])
            msgs.extend({**x, "id": f"m{len(msgs) + i}", "session_id": m[1]} for i, x in enumerate(body["messages"]))
            return body["messages"], 200
        if method == "POST" and path == "/conclusions":
            now_iso = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            for c in body["conclusions"]:
                item = {"created_at": now_iso, "level": "explicit", "session_id": None, **c,
                        "id": f"c{len(self.conclusions) + len(self.deleted)}"}
                self.conclusions.append(item)
            return body["conclusions"], 200
        if method == "POST" and path == "/conclusions/list":
            f = (body or {}).get("filters") or {}
            matched = [c for c in self.conclusions
                       if ("observer_id" not in f or c.get("observer_id") == f.get("observer_id"))
                       and ("observed_id" not in f or c.get("observed_id") == f.get("observed_id"))]
            size = max(1, int(query.get("size") or 100))
            page = max(1, int(query.get("page") or 1))
            total = len(matched)
            pages = (total + size - 1) // size if total else 0
            start = (page - 1) * size
            return {"items": matched[start:start + size], "total": total, "page": page, "size": size,
                    "pages": pages}, 200
        if method == "DELETE" and (m := re.match(r"^/conclusions/([^/]+)$", path)):
            self.deleted += [c for c in self.conclusions if c.get("id") == m[1]]
            self.conclusions = [c for c in self.conclusions if c.get("id") != m[1]]
            return None, 200
        if method == "PUT" and (m := re.match(r"^/sessions/([^/]+)/messages/([^/]+)$", path)):
            for msg in self.messages.get(m[1], []):
                if msg["id"] == m[2]:
                    msg["metadata"] = body.get("metadata")
            return {}, 200
        if method == "POST" and path == "/conclusions/query":
            f = body.get("filters") or {}
            q = _words(body["query"])
            hits = [c for c in self.conclusions if c["observed_id"] == f.get("observed")
                    and c["observer_id"] == f.get("observer") and q & _words(c["content"])]
            return hits[: body.get("top_k", 10)], 200
        if method == "POST" and (m := re.match(r"^/peers/([^/]+)/search$", path)):
            q = _words(body["query"])
            hits = [msg for msgs in self.messages.values() for msg in msgs
                    if msg["peer_id"] == m[1] and q & _words(msg["content"])]
            return hits[: body.get("limit", 10)], 200
        return {"detail": f"not faked: {method} {path}"}, 404

    def __enter__(self) -> FakeHoncho:
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()
