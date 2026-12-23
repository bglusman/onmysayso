"""A fake Matrix homeserver plus lk-jwt-service on loopback, just enough for the adapter: state, delayed events, OpenID,
get_token, transports, well-known and a scripted /sync. Everything it receives is recorded in ``calls``."""

from __future__ import annotations

import json
import time
from typing import Any

from aiohttp import web

TOKEN = "test-token-not-a-secret"
BOT, DEVICE = "@bot:example.test", "BOTDEVICE"
ROOM = "!room:example.test"
ROOM_V12 = "!MADE-UP-ROOM-ID_0123456789_abcdefghijklmnop"


def event(type_, sender, content, key="", ts=1_000_000):
    return {"type": type_, "sender": sender, "state_key": key, "content": content, "origin_server_ts": ts}


def power(bot_level=50, state_default=50):
    return event("m.room.power_levels", "@admin:example.test",
                 {"users": {BOT: bot_level}, "state_default": state_default, "users_default": 0})


def member(user, device, ts=None, expires=14_400_000, mid=None):
    ts = int(time.time() * 1000) if ts is None else ts
    c = {"application": "m.call", "call_id": "", "scope": "m.room", "device_id": device, "expires": expires}
    if mid:
        c["membershipID"] = mid
    return event("org.matrix.msc3401.call.member", user, c, f"_{user}_{device}_m.call", ts)


class FakeHomeserver:
    def __init__(self, *, transports_key: str = "rtc_transports", transports_url_field: str = "livekit_service_url") -> None:
        self.state = {ROOM: [power()], ROOM_V12: [power()]}
        self.calls, self.syncs = [], []
        self.transports_key = transports_key
        self.transports_status = 404
        self.transports_body: dict[str, Any] | None = None  # when set, the endpoint answers exactly this body
        self.transports: list[dict[str, Any]] | None = [{"type": "livekit", transports_url_field: "wss://sfu.example.test"}]
        self.well_known: list[dict[str, Any]] | None = None
        self.fail_restart = False
        self.whoami = {"user_id": BOT, "device_id": DEVICE}
        self.delay_n = 0
        self.delay_reply_without_id = False
        self.pending = {}  # delay_id -> (room, type, state_key, content)
        self.fail_restart_n = 0  # fail this many restarts, then succeed
        self.well_known_status = 200
        self.left = set()  # accounts whose m.room.member is not 'join'
        self.joins = []
        # MSC4140 flavour the server speaks: new (dedicated delayed_event endpoint, action in the path), legacy (delay query
        # parameter on the normal state endpoint, action in the body) or none (no delayed events at all)
        self.delayed = "new"
        self.svc_sfu_url = "wss://sfu.example.test"
        self.timeline_types = None
        self.displayname = {}  # user id -> display name
        self.created = []  # createRoom bodies

    @classmethod
    def tuwunel(cls) -> FakeHomeserver:
        """Tuwunel 2.1.1 / stable MSC4143 transport shape: ``{"transports": [{"type": "livekit", "url": ...}]}``."""
        return cls(transports_key="transports", transports_url_field="url")

    def app(self):
        a = web.Application()
        c, u = "/_matrix/client", "/_matrix/client/unstable/org.matrix.msc4140"
        a.add_routes([
            web.get(c + "/v3/account/whoami", self._whoami),
            web.get(c + "/v1/rtc/transports", self._transports),
            web.get("/.well-known/matrix/client", self._well_known),
            web.post(c + "/v3/user/{u}/openid/request_token", self._openid),
            web.post(c + "/v1/rtc/livekit/get_token", self._get_token),
            web.post("/svc/get_token", self._svc_get_token),
            web.get(c + "/v3/rooms/{r}/state", self._get_state),
            web.put(c + "/v3/rooms/{r}/state/{t}/{k}", self._put_state),
            web.put(u + "/rooms/{r}/delayed_event/{t}/{txn}", self._put_delayed_new),
            web.post(u + "/delayed_events/{d}/{a}", self._delayed_action_new),
            web.post(u + "/delayed_events/{d}", self._delayed_action),
            web.get(c + "/versions", self._versions),
            web.get(u + "/delayed_events", self._list_delayed),
            web.put(c + "/v3/rooms/{r}/send/{t}/{txn}", self._send),
            web.get(c + "/v3/sync", self._sync),
            web.post(c + "/v3/join/{r}", self._join),
            web.get(c + "/v3/profile/{u}/displayname", self._get_name),
            web.put(c + "/v3/profile/{u}/displayname", self._put_name),
            web.post(c + "/v3/createRoom", self._create_room),
        ])
        return a

    def _rec(self, req, body=None):
        self.calls.append({"method": req.method, "path": req.path, "query": dict(req.query), "json": body,
                           "auth": req.headers.get("Authorization")})

    async def _body(self, req):
        return await req.json() if req.can_read_body else None

    async def _whoami(self, req):
        self._rec(req)
        return web.json_response(self.whoami)

    async def _transports(self, req):
        self._rec(req)
        if self.transports is None:
            return web.json_response({"errcode": "M_UNRECOGNIZED"}, status=self.transports_status)
        if self.transports_body is not None:
            return web.json_response(self.transports_body)
        return web.json_response({self.transports_key: self.transports})

    async def _well_known(self, req):
        self._rec(req)
        if self.well_known_status != 200:
            return web.json_response({"errcode": "M_NOT_FOUND"}, status=self.well_known_status)
        return web.json_response({"org.matrix.msc4143.rtc_foci": self.well_known or []})

    async def _openid(self, req):
        self._rec(req, await self._body(req))
        return web.json_response({"access_token": "openid-token", "token_type": "Bearer", "matrix_server_name": "example.test",
                                  "expires_in": 3600})

    async def _get_token(self, req):
        self._rec(req, await self._body(req))
        return web.json_response({"jwt": "jwt-for-test"})

    async def _svc_get_token(self, req):
        self._rec(req, await self._body(req))
        return web.json_response({"url": self.svc_sfu_url, "jwt": "jwt-for-test"})

    async def _get_state(self, req):
        self._rec(req)
        room = req.match_info["r"]
        if room not in self.state:
            return web.json_response({"errcode": "M_FORBIDDEN"}, status=403)
        evs = list(self.state[room])
        have = {e["state_key"] for e in evs if e["type"] == "m.room.member"}
        for u in {e["sender"] for e in evs if e["type"] == "org.matrix.msc3401.call.member"} - have:
            evs.append(event("m.room.member", u, {"membership": "leave" if u in self.left else "join"}, u))
        return web.json_response(evs)

    def _set(self, room, type_, key, content, sender=BOT):
        evs = [e for e in self.state.setdefault(room, []) if (e["type"], e["state_key"]) != (type_, key)]
        self.state[room] = evs + [event(type_, sender, content, key)]

    async def _list_delayed(self, req):
        self._rec(req)
        return web.json_response({"scheduled": [{"delay_id": d, "room_id": r, "type": t, "state_key": k, "content": c}
                                                for d, (r, t, k, c) in self.pending.items()]})

    async def _versions(self, req):
        self._rec(req)
        return web.json_response({"versions": ["v1.11"], "unstable_features": {"org.matrix.msc4140": self.delayed != "none"}})

    @staticmethod
    def _unrecognized():
        return web.json_response({"errcode": "M_UNRECOGNIZED", "error": "Unrecognized request"}, status=404)

    async def _put_state(self, req):
        body = await self._body(req)
        self._rec(req, body)
        if "org.matrix.msc4140.delay" in req.query:  # the legacy way to schedule a delayed state event
            if self.delayed != "legacy":
                return self._unrecognized()
            self.delay_n += 1
            self.pending[f"delay{self.delay_n}"] = (req.match_info["r"], req.match_info["t"], req.match_info["k"], body)
            return web.json_response({"delay_id": f"delay{self.delay_n}"})
        self._set(req.match_info["r"], req.match_info["t"], req.match_info["k"], body)
        return web.json_response({"event_id": "$e"})

    async def _put_delayed_new(self, req):
        body = await self._body(req)
        self._rec(req, body)
        if self.delayed != "new":
            return self._unrecognized()
        if self.delay_reply_without_id:
            return web.json_response({})  # HTTP 200 and nothing scheduled: some servers answer like this
        self.delay_n += 1
        self.pending[f"delay{self.delay_n}"] = (req.match_info["r"], req.match_info["t"], body["state_key"], body["content"])
        return web.json_response({"delay_id": f"delay{self.delay_n}"})

    async def _delayed_action_new(self, req):
        self._rec(req, await self._body(req))
        if self.delayed != "new":
            return self._unrecognized()
        return await self._action_result(req.match_info["d"], req.match_info["a"])

    async def _delayed_action(self, req):
        body = await self._body(req)
        self._rec(req, body)
        if self.delayed != "legacy":
            return self._unrecognized()
        return await self._action_result(req.match_info["d"], body["action"])

    async def _action_result(self, delay_id, action):
        if self.fail_restart_n > 0:
            self.fail_restart_n -= 1
            return web.json_response({"errcode": "M_LIMIT_EXCEEDED"}, status=429)
        if self.fail_restart and action == "restart":
            return web.json_response({"errcode": "M_NOT_FOUND"}, status=404)
        if action in ("send", "cancel") and delay_id in self.pending:
            room, type_, key, content = self.pending.pop(delay_id)
            if action == "send":  # the homeserver sends the scheduled event now
                self._set(room, type_, key, content)
        return web.json_response({})

    async def _send(self, req):
        self._rec(req, await self._body(req))
        return web.json_response({"event_id": "$s"})

    async def _sync(self, req):
        self._rec(req)
        if self.syncs:
            nxt = self.syncs.pop(0)
            return web.json_response(nxt() if callable(nxt) else nxt)
        return web.json_response({"next_batch": "idle"})

    async def _join(self, req):
        self._rec(req, await self._body(req))
        self.joins.append(req.match_info["r"])
        self.state.setdefault(req.match_info["r"], [power()])
        return web.json_response({"room_id": req.match_info["r"]})

    async def _get_name(self, req):
        self._rec(req)
        name = self.displayname.get(req.match_info["u"])
        return web.json_response({"displayname": name} if name else {"errcode": "M_NOT_FOUND"}, status=200 if name else 404)

    async def _put_name(self, req):
        body = await self._body(req)
        self._rec(req, body)
        self.displayname[req.match_info["u"]] = body["displayname"]
        return web.json_response({})

    async def _create_room(self, req):
        body = await self._body(req)
        self._rec(req, body)
        self.created.append(body)
        room = f"!dm{len(self.created)}:example.test"
        self.state[room] = [power()]
        return web.json_response({"room_id": room})

    def paths(self, method=None):
        return [(c["method"], c["path"].rsplit("/", 1)[-1] if "delayed" in c["path"] else c["path"]) for c in self.calls
                if method in (None, c["method"])]


def bodies(hs, suffix):
    return [c for c in hs.calls if c["path"].endswith(suffix)]


__all__ = ["FakeHomeserver", "TOKEN", "BOT", "DEVICE", "ROOM", "ROOM_V12", "event", "member", "power", "bodies", "json"]
