"""In-memory fake Home Assistant ``todo`` backend for evals and real-gateway tests."""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from onmysayso_tools.ha import AllowlistError, Device, HaError, check_todo


@dataclass
class FakeTodoItem:
    summary: str
    status: str = "needs_action"
    uid: str = ""


class FakeTodoHa:
    """Thread-safe fake Home Assistant ``todo`` client implementing the exact ``HaClient`` todo surface."""

    def __init__(
        self,
        lists: Mapping[str, tuple[str, Sequence[tuple[str, str]]]] | None = None,
        *,
        dry_run: bool = False,
    ) -> None:
        self.dry_run = dry_run
        self._lock = threading.Lock()
        self._uid_seq = 0
        self._names: dict[str, str] = {}
        self._items: dict[str, list[FakeTodoItem]] = {}
        self.calls: list[dict[str, Any]] = []
        self.delay_s: float = 0.0
        self.fail_ops: dict[str, HaError] = {}
        self.fail_items: dict[str, HaError] = {}

        initial = lists if lists is not None else {
            "todo.shopping_list": ("Shopping List", [("milk", "needs_action"), ("bread", "completed")]),
            "todo.hardware": ("Hardware", [("wood glue", "needs_action")]),
            "todo.to_do_list": ("To-Do List", [("call dentist", "needs_action")]),
            "todo.private_notes": ("Private Notes", [("secret gift", "needs_action")]),
        }
        for eid, (name, raw_items) in initial.items():
            self._names[eid] = name
            self._items[eid] = []
            for summary, status in raw_items:
                self._uid_seq += 1
                self._items[eid].append(FakeTodoItem(summary=summary, status=status, uid=f"uid-{self._uid_seq}"))

    def _maybe_delay(self) -> None:
        if self.delay_s > 0:
            time.sleep(self.delay_s)

    def _check_entity(self, entity_id: str) -> None:
        if not entity_id.startswith("todo."):
            raise AllowlistError(f"{entity_id!r} is not a todo entity")
        if entity_id not in self._items:
            raise HaError(f"unknown todo entity {entity_id}", "Home Assistant does not have that list")

    def todo_lists(self) -> list[Device]:
        self._maybe_delay()
        with self._lock:
            self.calls.append({"op": "todo_lists", "path": "/api/states"})
            if err := self.fail_ops.get("todo_lists"):
                raise err
            return sorted(
                (Device(name=name, domain="todo", entity_id=eid) for eid, name in self._names.items()),
                key=lambda d: (d.name.lower(), d.entity_id),
            )

    def todo_get_items(self, entity_id: str, *, status: Sequence[str] | None = None) -> list[dict[str, Any]]:
        self._maybe_delay()
        with self._lock:
            self._check_entity(entity_id)
            self.calls.append({"op": "todo_get_items", "path": "/api/services/todo/get_items?return_response", "entity_id": entity_id})
            if err := self.fail_ops.get("todo_get_items"):
                raise err
            items = self._items[entity_id]
            return [
                {"summary": it.summary, "status": it.status, "uid": it.uid}
                for it in items
                if not status or it.status in status
            ]

    def todo_add_item(self, entity_id: str, item: str) -> dict[str, Any]:
        self._maybe_delay()
        path = "/api/services/todo/add_item"
        check_todo(path)
        with self._lock:
            self._check_entity(entity_id)
            call = {"op": "todo_add_item", "path": path, "body": {"entity_id": entity_id, "item": item}, "dry_run": self.dry_run}
            self.calls.append(call)
            if self.dry_run:
                return call
            if err := self.fail_items.get(item.lower()) or self.fail_ops.get("todo_add_item"):
                raise err
            self._uid_seq += 1
            self._items[entity_id].append(FakeTodoItem(summary=item, status="needs_action", uid=f"uid-{self._uid_seq}"))
            return call

    def todo_update_item(
        self, entity_id: str, item: str, *, status: str | None = None, rename: str | None = None
    ) -> dict[str, Any]:
        self._maybe_delay()
        path = "/api/services/todo/update_item"
        check_todo(path)
        with self._lock:
            self._check_entity(entity_id)
            body: dict[str, Any] = {"entity_id": entity_id, "item": item}
            if status is not None:
                body["status"] = status
            if rename is not None:
                body["rename"] = rename
            call = {"op": "todo_update_item", "path": path, "body": body, "dry_run": self.dry_run}
            self.calls.append(call)
            if self.dry_run:
                return call
            if err := self.fail_items.get(item.lower()) or self.fail_ops.get("todo_update_item"):
                raise err
            for entry in self._items[entity_id]:
                if entry.summary.lower() == item.lower() or entry.uid == item:
                    if status is not None:
                        entry.status = status
                    if rename is not None:
                        entry.summary = rename
                    return call
            raise HaError(f"item {item!r} not found", "Home Assistant could not find that item")

    def todo_remove_item(self, entity_id: str, item: str) -> dict[str, Any]:
        self._maybe_delay()
        path = "/api/services/todo/remove_item"
        check_todo(path)
        with self._lock:
            self._check_entity(entity_id)
            call = {"op": "todo_remove_item", "path": path, "body": {"entity_id": entity_id, "item": item}, "dry_run": self.dry_run}
            self.calls.append(call)
            if self.dry_run:
                return call
            if err := self.fail_items.get(item.lower()) or self.fail_ops.get("todo_remove_item"):
                raise err
            for idx, entry in enumerate(self._items[entity_id]):
                if entry.summary.lower() == item.lower() or entry.uid == item:
                    self._items[entity_id].pop(idx)
                    return call
            raise HaError(f"item {item!r} not found", "Home Assistant could not find that item")

    def active_summaries(self, entity_id: str) -> list[str]:
        with self._lock:
            return [it.summary for it in self._items.get(entity_id, []) if it.status != "completed"]

    def completed_summaries(self, entity_id: str) -> list[str]:
        with self._lock:
            return [it.summary for it in self._items.get(entity_id, []) if it.status == "completed"]

    def write_ops(self) -> list[str]:
        with self._lock:
            return [str(c["op"]) for c in self.calls if str(c["op"]) in ("todo_add_item", "todo_update_item", "todo_remove_item")]
