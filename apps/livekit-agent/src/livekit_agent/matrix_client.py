"""A small Matrix client-server API client over aiohttp: only what joining an Element Call needs.

Why not matrix-nio: this needs a handful of endpoints (discovery, OpenID, get_token, room state and state events, delayed
events, invites, /sync) and no end-to-end encryption yet, and aiohttp is already a dependency of
livekit-agents. When Matrix E2EE lands, the key transport (Olm to-device) decides between nio and a lighter library; the
``KeyProvider`` hook in ``matrix_call`` is where it plugs in. The access token is sent only as a bearer header and is never
logged or put in an error message.

Egress: this module is path-keyed in the architecture test, which pins ONE door: ``_call``. It refuses any host other than
the configured homeserver and the configured jwt service (``extra_hosts``), and never follows a redirect.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
from collections.abc import Iterable
from typing import Any
from urllib.parse import quote, urlparse

import aiohttp

log = logging.getLogger("livekit_agent.matrix")
DELAYED = "/_matrix/client/unstable/org.matrix.msc4140"
TIMEOUT = aiohttp.ClientTimeout(total=40)


class MatrixError(RuntimeError):
    """A homeserver or service call failed. ``status`` is the HTTP status (0: no response), ``errcode`` Matrix's code."""

    def __init__(self, what: str, status: int = 0, errcode: str = "") -> None:
        code = errcode if re.fullmatch(r"[A-Za-z0-9_.]{1,64}", errcode or "") else ""  # never copy server text into a log line
        super().__init__(f"{what}: HTTP {status}{' ' + code if code else ''}" if status else f"{what}: no response")
        self.status, self.errcode = status, code


def _q(s: str) -> str:
    return quote(s, safe="")


def _livekit_entries(found: Any) -> list[dict[str, Any]]:
    """The usable LiveKit entries of an advertised transports list, each with its URL under ``livekit_service_url``
    (``url`` is what Tuwunel and the stable MSC4143 shape use; ``livekit_service_url`` wins when both are set)."""
    out: list[dict[str, Any]] = []
    for t in found if isinstance(found, list) else ():
        if not isinstance(t, dict) or t.get("type") not in ("livekit", "m.livekit"):
            continue
        url = t.get("livekit_service_url")
        if not isinstance(url, str) or not url:
            url = t.get("url")
        if isinstance(url, str) and url:
            out.append({**t, "livekit_service_url": url})
    return out


class MatrixClient:
    def __init__(self, base_url: str, token: str, session: aiohttp.ClientSession | None = None,
                 extra_hosts: Iterable[str] = ()) -> None:
        self._base, self._token = base_url.rstrip("/"), token
        self._hosts = {self._origin(base_url), *(self._origin(u) for u in extra_hosts)}  # the only places this client may talk to
        self._session, self._owns = session or aiohttp.ClientSession(timeout=TIMEOUT), session is None
        self._delayed: bool | None = None  # does the homeserver advertise MSC4140
        self._delayed_query_only = False  # it only knows the older delay query parameter

    @staticmethod
    def _origin(url: str) -> tuple[str, str, int | None]:
        u = urlparse(url)
        return (u.scheme, (u.hostname or "").lower(), u.port)

    def _check_host(self, url: str) -> None:
        if self._origin(url) not in self._hosts:
            raise MatrixError("refusing to contact a host that is not the configured homeserver or jwt service")

    async def close(self) -> None:
        if self._owns:
            await self._session.close()

    async def _call(self, what: str, method: str, url: str, *, auth: bool = True, json: Any = None,
                    params: dict[str, Any] | None = None, total_s: float | None = None) -> Any:
        headers = {"Authorization": f"Bearer {self._token}"} if auth else {}
        self._check_host(url)
        try:
            async with self._session.request(method, url, headers=headers, json=json, params=params, allow_redirects=False,
                                             timeout=aiohttp.ClientTimeout(total=total_s) if total_s else TIMEOUT) as r:
                try:
                    body = await r.json(content_type=None)
                except (aiohttp.ContentTypeError, ValueError):
                    body = None
                if r.status >= 300:  # 3xx too: a redirect could carry the token to another host
                    code = body.get("errcode", "") if isinstance(body, dict) else ""
                    raise MatrixError(what, r.status, str(code))
                return body
        except (aiohttp.ClientError, TimeoutError) as e:
            raise MatrixError(f"{what} ({type(e).__name__})") from e

    def _cs(self, path: str) -> str:
        return f"{self._base}/_matrix/client/{path}"

    async def whoami(self) -> dict[str, Any]:
        return await self._call("whoami", "GET", self._cs("v3/account/whoami"))

    async def rtc_transports(self) -> list[dict[str, Any]]:
        """The SFUs this homeserver advertises: ``/v1/rtc/transports`` (MSC4143/4519: ``transports`` or
        ``rtc_transports``), else the client well-known's ``org.matrix.msc4143.rtc_foci``. Accepts ``url`` or
        ``livekit_service_url`` (preferring ``livekit_service_url``) and normalizes each entry so
        ``entry["livekit_service_url"]`` holds the URL."""
        out: list[dict[str, Any]] = []
        try:
            body = await self._call("rtc transports", "GET", self._cs("v1/rtc/transports"))
            for key in ("transports", "rtc_transports"):  # the stable key first; a list with nothing usable falls through
                out = _livekit_entries(body.get(key) if isinstance(body, dict) else None)
                if out:
                    return out
        except MatrixError as e:
            if e.status not in (404, 405):
                raise
        try:
            wk = await self._call("well-known", "GET", f"{self._base}/.well-known/matrix/client", auth=False)
        except MatrixError as e:
            log.info("no well-known to discover SFUs from: %s", e)  # none advertised; the caller decides if that is fatal
            return []
        return _livekit_entries(wk.get("org.matrix.msc4143.rtc_foci") if isinstance(wk, dict) else None)

    async def openid_token(self, user_id: str) -> dict[str, Any]:
        return await self._call("openid token", "POST", self._cs(f"v3/user/{_q(user_id)}/openid/request_token"), json={})

    async def livekit_token(self, room_id: str, slot_id: str, sfu_url: str, member_id: str) -> str:
        """MSC4512 through the homeserver (lk-jwt-service as an application service): the JWT for ``sfu_url``."""
        body = await self._call("livekit get_token", "POST", self._cs("v1/rtc/livekit/get_token"),
                                json={"room_id": room_id, "slot_id": slot_id, "url": sfu_url, "member_id": member_id})
        return _jwt(body)

    async def room_state(self, room_id: str) -> list[dict[str, Any]]:
        body = await self._call("room state", "GET", self._cs(f"v3/rooms/{_q(room_id)}/state"))
        return [e for e in body if isinstance(e, dict)] if isinstance(body, list) else []

    async def send_state(self, room_id: str, event_type: str, key: str, content: dict[str, Any]) -> None:
        await self._call("send state", "PUT", self._cs(f"v3/rooms/{_q(room_id)}/state/{_q(event_type)}/{_q(key)}"), json=content)

    async def supports_delayed_events(self) -> bool:
        """MSC4140 as advertised in ``/versions`` ``unstable_features`` (what matrix-js-sdk checks). Cached."""
        if self._delayed is None:
            body = await self._call("versions", "GET", self._cs("versions"), auth=False)
            feats = body.get("unstable_features") if isinstance(body, dict) else None
            self._delayed = bool(isinstance(feats, dict) and feats.get("org.matrix.msc4140"))
        return self._delayed

    async def send_delayed_state(self, room_id: str, event_type: str, key: str, content: dict[str, Any], delay_ms: int) -> str:
        """MSC4140: the homeserver sends ``content`` after ``delay_ms`` unless it is restarted. Returns the delay id.
        Sources (read 2026-12-17): the MSC text, section "Unstable prefix", and matrix-js-sdk ``scheduleDelayedEvent``:
        first ``PUT /_matrix/client/unstable/org.matrix.msc4140/rooms/{room}/delayed_event/{type}/{txn}`` with
        ``{delay_ms, content, state_key}``; a server answering M_UNRECOGNIZED is older and takes the delay as the query
        parameter ``org.matrix.msc4140.delay`` of the ordinary ``PUT /_matrix/client/v3/rooms/{room}/state/{type}/{key}``."""
        body: Any = None
        if not self._delayed_query_only:
            try:
                body = await self._call("send delayed state", "PUT",
                                        f"{self._base}{DELAYED}/rooms/{_q(room_id)}/delayed_event/{_q(event_type)}/{secrets.token_hex(8)}",
                                        json={"delay_ms": delay_ms, "content": content, "state_key": key})
            except MatrixError as e:
                if e.errcode != "M_UNRECOGNIZED":
                    raise
                self._delayed_query_only = True
        if self._delayed_query_only:
            body = await self._call("send delayed state", "PUT", self._cs(f"v3/rooms/{_q(room_id)}/state/{_q(event_type)}/{_q(key)}"),
                                    json=content, params={"org.matrix.msc4140.delay": delay_ms})
        delay_id = body.get("delay_id") if isinstance(body, dict) else None
        if not isinstance(delay_id, str) or not delay_id:
            raise MatrixError("send delayed state: no delay_id in the reply", 200)
        return delay_id

    async def update_delayed(self, delay_id: str, action: str) -> None:
        """``action``: restart | cancel | send. ``POST .../delayed_events/{id}/{action}``; on M_UNRECOGNIZED the older form
        ``POST .../delayed_events/{id}`` with ``{"action": ...}`` (matrix-js-sdk ``updateScheduledDelayedEvent``)."""
        what = f"delayed event {action}"
        try:
            await self._call(what, "POST", f"{self._base}{DELAYED}/delayed_events/{_q(delay_id)}/{_q(action)}")
        except MatrixError as e:
            if e.errcode != "M_UNRECOGNIZED":
                raise
            await self._call(what, "POST", f"{self._base}{DELAYED}/delayed_events/{_q(delay_id)}", json={"action": action})

    async def scheduled_delayed(self) -> list[dict[str, Any]]:
        """Our scheduled delayed events (matrix-js-sdk ``_unstable_getDelayedEvents('scheduled')``: ``GET .../delayed_events``
        answering ``{"scheduled": [{delay_id, room_id, type, state_key, ...}]}``). Empty when the server cannot list them."""
        try:
            body = await self._call("list delayed events", "GET", f"{self._base}{DELAYED}/delayed_events",
                                    params={"status": "scheduled"})
        except MatrixError as e:
            log.info("cannot list delayed events: %s", e)
            return []
        items = body.get("scheduled") if isinstance(body, dict) else None
        return [i for i in items or [] if isinstance(i, dict)]

    async def send_sticky(self, room_id: str, event_type: str, content: dict[str, Any], duration_ms: int) -> None:
        await self._call("send sticky", "PUT", self._cs(f"v3/rooms/{_q(room_id)}/send/{_q(event_type)}/{secrets.token_hex(8)}"),
                         json=content, params={"org.matrix.msc4354.sticky_duration_ms": duration_ms})

    async def join_room(self, room_id: str) -> None:
        """Accept an invite (or join): the caller checks the room is allowlisted."""
        await self._call("join room", "POST", self._cs(f"v3/join/{_q(room_id)}"), json={})

    async def display_name(self, user_id: str) -> str | None:
        try:
            body = await self._call("get display name", "GET", self._cs(f"v3/profile/{_q(user_id)}/displayname"))
        except MatrixError as e:
            if e.status != 404:
                raise
            return None
        name = body.get("displayname") if isinstance(body, dict) else None
        return name if isinstance(name, str) else None

    async def set_display_name(self, user_id: str, name: str) -> None:
        await self._call("set display name", "PUT", self._cs(f"v3/profile/{_q(user_id)}/displayname"), json={"displayname": name})

    async def send_notice(self, room_id: str, text: str, *, notify: bool = False) -> None:
        """A plain-text ``m.notice`` (a bot message: clients do not notify on it). Never encrypted: this client has no E2EE."""
        await self._call("send notice", "PUT", self._cs(f"v3/rooms/{_q(room_id)}/send/m.room.message/{secrets.token_hex(8)}"),
                         json={"msgtype": "m.text" if notify else "m.notice", "body": text})

    async def create_direct_room(self, invitee: str) -> str:
        """A new direct chat with ``invitee``, created WITHOUT encryption (this client cannot join an encrypted call yet)."""
        body = await self._call("create room", "POST", self._cs("v3/createRoom"),
                                json={"is_direct": True, "invite": [invitee], "preset": "trusted_private_chat", "visibility": "private"})
        room = body.get("room_id") if isinstance(body, dict) else None
        if not isinstance(room, str) or not room:
            raise MatrixError("create room: no room_id in the reply", 200)
        return room

    async def sync(self, since: str | None, timeout_ms: int, room_ids: tuple[str, ...] | None, *,
                   messages: bool = False) -> dict[str, Any]:
        """One /sync limited to the allowlisted rooms and no timeline: only WHICH rooms changed is used (state is re-read).
        ``room_ids`` None: every room (needed to see an invite to a direct chat that is not on the allowlist yet; the
        timeline and state filters still keep only call and encryption events)."""
        flt = {"presence": {"types": []}, "account_data": {"types": []},
               "room": {"ephemeral": {"types": []}, "account_data": {"types": []},
                        "timeline": {"limit": 20 if messages else 1, "types": [
                            "org.matrix.msc3401.call.member", "m.room.member", "m.room.encryption", "m.call.invite",
                            *(("m.room.message", "m.room.encrypted") if messages else ())]},
                        "state": {"types": ["org.matrix.msc3401.call.member", "m.room.encryption"]}}}
        if room_ids is not None:
            flt["room"]["rooms"] = list(room_ids)
        params: dict[str, Any] = {"timeout": timeout_ms if since else 0, "filter": json.dumps(flt)}
        if since:
            params["since"] = since
        body = await self._call("sync", "GET", self._cs("v3/sync"), params=params, total_s=timeout_ms / 1000 + 30)
        return body if isinstance(body, dict) else {}

    async def service_token(self, service_url: str, room_id: str, slot_id: str, user_id: str, device_id: str,
                            member_id: str) -> tuple[str, str]:
        """jwt_mode = service: lk-jwt-service's own ``/get_token`` with an OpenID token (no homeserver forwarding).
        Returns (SFU url, JWT). The OpenID token goes only to the configured service."""
        body = await self._call("jwt service", "POST", f"{service_url.rstrip('/')}/get_token", auth=False, json={
            "room_id": room_id, "slot_id": slot_id, "openid_token": await self.openid_token(user_id),
            "member": {"id": member_id, "claimed_user_id": user_id, "claimed_device_id": device_id}})
        url = body.get("url") if isinstance(body, dict) else None
        if not isinstance(url, str) or not url:
            raise MatrixError("jwt service: no SFU url in the reply", 200)
        return url, _jwt(body)


def _jwt(body: Any) -> str:
    jwt = body.get("jwt") if isinstance(body, dict) else None
    if not isinstance(jwt, str) or not jwt:
        raise MatrixError("no jwt in the reply", 200)
    return jwt
