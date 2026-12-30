"""Typed input and output as a small part of JSON Schema: enough for a form, for OpenAPI and for a tool of an MCP server."""

from __future__ import annotations

import re
from typing import Any

Shape = dict[str, Any]


def text(what: str = "", *, longest: int = 200, pattern: str = "", example: str = "") -> Shape:
    return {"type": "string", "maxLength": longest, **({"pattern": pattern} if pattern else {}), **({"description": what} if what else {}),
            **({"examples": [example]} if example else {})}


def choice(*values: str, what: str = "") -> Shape:
    return {"type": "string", "enum": list(values), **({"description": what} if what else {})}


def flag(what: str = "") -> Shape:
    return {"type": "boolean", **({"description": what} if what else {})}


def number(least: float | None = None, most: float | None = None, *, what: str = "", whole: bool = False) -> Shape:
    return {"type": "integer" if whole else "number", **({"minimum": least} if least is not None else {}),
            **({"maximum": most} if most is not None else {}), **({"description": what} if what else {})}


def listing(of: Shape, what: str = "", *, most: int = 1000) -> Shape:
    return {"type": "array", "items": of, "maxItems": most, **({"description": what} if what else {})}


def thing(props: dict[str, Shape], *, needs: tuple[str, ...] | None = None, what: str = "", more: bool = False) -> Shape:
    """An object. ``needs``: the properties that must be there, None for all of them. ``more``: others may be there too."""
    return {"type": "object", "properties": props, "required": list(props if needs is None else needs), "additionalProperties": more,
            **({"description": what} if what else {})}


def table(of: Shape, what: str = "") -> Shape:
    """Names to values."""
    return {"type": "object", "additionalProperties": of, **({"description": what} if what else {})}


def maybe(of: Shape) -> Shape:
    """``of`` or null."""
    return {**of, "type": [of["type"], "null"], **({"enum": [*of["enum"], None]} if "enum" in of else {})}


ANY: Shape = {}
_TYPES: dict[str, tuple[type, ...]] = {"string": (str,), "boolean": (bool,), "integer": (int,), "number": (int, float), "array": (list,),
                                       "object": (dict,), "null": (type(None),)}


def problems(shape: Shape, value: Any, where: str = "") -> list[str]:
    """Everything in ``value`` that does not fit ``shape``, in words. The value itself is not repeated: it may be a secret."""
    at = where or "the request"
    kinds = shape.get("type")
    if kinds is None:
        return []
    kinds = [kinds] if isinstance(kinds, str) else kinds
    if not any(isinstance(value, _TYPES[k]) and not (isinstance(value, bool) and k in ("integer", "number")) for k in kinds):
        return [f"{at} must be {' or '.join('nothing' if k == 'null' else k for k in kinds)}"]
    if value is None:
        return []
    out: list[str] = []
    if "enum" in shape and value not in shape["enum"]:
        out.append(f"{at} must be one of {', '.join(str(v) for v in shape['enum'] if v is not None)}")
    if isinstance(value, str):
        if len(value) > shape.get("maxLength", 1 << 30):
            out.append(f"{at} is too long (at most {shape['maxLength']} characters)")
        elif "pattern" in shape and not re.fullmatch(shape["pattern"], value):
            out.append(f"{at} has characters or a form that is not allowed")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value < shape.get("minimum", value) or value > shape.get("maximum", value) or value != value:
            out.append(f"{at} must be between {shape.get('minimum', 'any')} and {shape.get('maximum', 'any')}")
    if isinstance(value, list):
        if len(value) > shape.get("maxItems", 1 << 30):
            out.append(f"{at} has too many entries")
        for i, v in enumerate(value):
            out += problems(shape.get("items", ANY), v, f"{where}[{i + 1}]")
    if isinstance(value, dict):
        props = shape.get("properties", {})
        out += [f"{f'{where}.' if where else ''}{k} is missing" for k in shape.get("required", ()) if k not in value]
        extra = shape.get("additionalProperties", True)
        for k, v in value.items():
            inner = f"{where}.{k}" if where else str(k)
            if k in props:
                out += problems(props[k], v, inner)
            elif extra is False:
                out.append(f"{inner} is not known here")
            elif isinstance(extra, dict):
                out += problems(extra, v, inner)
    return out
