"""Colour contrast of a page as it is drawn, by the formula of WCAG 2.2 (the one WebAIM's checker uses).

Text needs 4.5:1, or 3:1 when large (24 px, or 18.66 px bold). What must be seen to use a control (the edge of a field, a switch and
its knob, the sign of what is chosen, the ring of the focus) needs 3:1 (1.4.11). What cannot be pressed is not bound by either
(WCAG calls it inactive); it is still measured, and handed back apart. Chromium only: hover and focus are forced through its protocol."""

from __future__ import annotations

from typing import Any

from playwright.sync_api import Error, Page

PRESSED = "a[href], button, input, select, textarea, summary, label, [tabindex]"

MEASURE = r"""(mode) => {
  const rgba = (c) => {
    if (c === "transparent") return [0, 0, 0, 0];
    const m = c.match(/^rgba?\(([^)]+)\)$/);
    if (!m) throw new Error(`a colour this check cannot read: ${c}`);
    const [r, g, b, a = 1] = m[1].split(/[,\s\/]+/).filter(Boolean).map(Number);
    return [r, g, b, a];
  };
  const over = (top, under) => [0, 1, 2].map((i) => top[i] * top[3] + under[i] * (1 - top[3])).concat(1);
  const lum = (c) => { const f = (v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2]); };
  const ratio = (a, b) => { const x = lum(a), y = lum(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); };
  const hex = (c) => "#" + c.slice(0, 3).map((v) => Math.round(v).toString(16).padStart(2, "0")).join("");
  const behind = (e) => {
    const chain = [];
    for (; e; e = e.parentElement) chain.unshift(e);
    return chain.reduce((bg, x) => over(rgba(getComputedStyle(x).backgroundColor), bg), [255, 255, 255, 1]);
  };
  // What is drawn see-through, together with all that stands in it.
  const faded = (e, colour) => {
    for (let x = e; x; x = x.parentElement) {
      const o = Number(getComputedStyle(x).opacity);
      if (o < 1) colour = over([...colour.slice(0, 3), o], behind(x.parentElement));
    }
    return colour;
  };
  const inactive = (e) => Boolean(e.closest(":disabled, [aria-disabled=true], [aria-busy=true]"));
  const shown = (e) => {
    if (!e.checkVisibility({ opacityProperty: true, visibilityProperty: true }) || e.closest(".sr, thead") && getComputedStyle(e.closest(".sr, thead")).clipPath !== "none") return false;
    const b = e.getBoundingClientRect();
    return b.width > 1 && b.height > 1;
  };
  const name = (e) => {
    const one = (x) => x.localName + (x.id && !/-\d+$/.test(x.id) ? `#${x.id}` : "") + [...x.classList].map((c) => `.${c}`).join("") + ["data-tone", "aria-current", "aria-pressed", "aria-checked", "aria-busy"].filter((a) => x.hasAttribute(a)).map((a) => `[${a}=${x.getAttribute(a)}]`).join("");
    const toned = e.parentElement && e.parentElement.closest("[data-tone], .card, .split > div, dialog");
    return `${toned ? `${one(toned)} ` : ""}${e.parentElement ? `${one(e.parentElement)} > ` : ""}${one(e)}`;
  };
  const out = [];
  let looked = 0;
  const pair = (e, what, fg, bg, need) => {
    looked += 1;
    const got = ratio(fg, bg);
    if (got < need) out.push({ what, where: name(e), words: (e.textContent || e.value || "").trim().replace(/\s+/g, " ").slice(0, 40), fg: hex(fg), bg: hex(bg), ratio: Math.floor(got * 100) / 100, need, exempt: inactive(e) });
  };
  const needs = (s) => (parseFloat(s.fontSize) >= 24 || parseFloat(s.fontSize) >= 18.66 && Number(s.fontWeight) >= 700 ? 3 : 4.5);
  const words = (e, s, what) => { const bg = behind(e); pair(e, what, faded(e, over(rgba(s.color), bg)), faded(e, bg), needs(s)); };
  const all = [...document.body.querySelectorAll("*")].filter(shown);

  if (mode === "focus") {
    for (const e of all.filter((x) => x.matches("a[href], button, input, select, textarea, summary, [tabindex='0']") && !x.disabled)) {
      // A radio button in a box of its own is ringed by the box.
      const box = e.closest(".option"), ringed = box && getComputedStyle(box).outlineStyle !== "none" ? box : e;
      const s = getComputedStyle(ringed);
      if (s.outlineStyle === "none" || parseFloat(s.outlineWidth) < 2) { looked += 1; out.push({ what: "no focus ring", where: name(e), words: (e.textContent || "").trim().slice(0, 40), fg: "", bg: "", ratio: 0, need: 3, exempt: false }); continue; }
      const bg = behind(parseFloat(s.outlineOffset) < 0 ? ringed : ringed.parentElement);
      pair(e, "focus ring", over(rgba(s.outlineColor), bg), bg, 3);
    }
    return { out, looked };
  }

  for (const e of all) {
    const s = getComputedStyle(e);
    if ([...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())) words(e, s, "text");
    if (e.matches("input:not([type=radio], [type=checkbox]), select, textarea")) {
      if (e.value) words(e, s, "text in a field");
      else if (e.placeholder) { const p = getComputedStyle(e, "::placeholder"), bg = behind(e); pair(e, "placeholder", over(rgba(p.color), bg), bg, needs(p)); }
    }
    const before = getComputedStyle(e, "::before");
    if (before.content !== "none" && before.content !== '""' && before.content !== "normal") { const bg = behind(e); pair(e, "text before", over(rgba(before.color), bg), bg, needs(before)); }
  }

  // The parts of controls that are not words.
  const edge = (e) => { const s = getComputedStyle(e); return parseFloat(s.borderTopWidth) > 0 && s.borderTopStyle !== "none" ? over(rgba(s.borderTopColor), behind(e.parentElement)) : null; };
  const best = (e, what, colours, against) => {
    const found = colours.filter(Boolean).sort((a, b) => ratio(b, against) - ratio(a, against))[0];
    pair(e, what, faded(e, found), faded(e, against), 3);
  };
  for (const e of all) {
    if (e.matches("input:not([type=radio], [type=checkbox]), select, textarea")) best(e, "edge of a field", [edge(e), behind(e)], behind(e.parentElement));
    if (e.matches(".track")) best(e, "edge of a switch", [edge(e), behind(e)], behind(e.parentElement));
    if (e.matches(".knob")) pair(e, "knob of a switch", faded(e, behind(e)), faded(e, behind(e.parentElement)), 3);
  }

  // What is chosen must differ from what is not, by more than a pale tint.
  const STATE = "[aria-current]:not([aria-current=false]), [aria-pressed=true], .option:has(:checked)";
  for (const e of all.filter((x) => x.matches(STATE))) {
    const s = getComputedStyle(e), outer = behind(e.parentElement), fill = behind(e);
    const other = [...document.querySelectorAll(e.localName)].find((x) => x !== e && !x.matches(STATE) && x.className === e.className && x.parentElement.closest("ol, ul, div, nav") === e.parentElement.closest("ol, ul, div, nav"))
      || [...(e.closest("ol, ul, div, nav")?.querySelectorAll(e.localName) || [])].find((x) => x !== e && !x.matches(STATE));
    const o = other && getComputedStyle(other), plain = other ? behind(other) : outer;
    const signs = [ratio(fill, plain)];
    const line = edge(e);
    if (line && (!o || o.borderTopColor !== s.borderTopColor || o.borderTopWidth !== s.borderTopWidth)) signs.push(ratio(line, outer));
    if (s.boxShadow !== "none" && (!o || o.boxShadow !== s.boxShadow)) signs.push(ratio(over(rgba(s.boxShadow.match(/rgba?\([^)]+\)/)[0]), fill), plain));
    if (o && s.textDecorationLine.includes("underline") && (o.textDecorationLine !== s.textDecorationLine || o.textDecorationThickness !== s.textDecorationThickness)) signs.push(ratio(over(rgba(s.color), fill), fill));
    looked += 1;
    const got = Math.max(...signs);
    if (got < 3) out.push({ what: "sign of what is chosen", where: name(e), words: e.textContent.trim().slice(0, 40), fg: hex(fill), bg: hex(plain), ratio: Math.floor(got * 100) / 100, need: 3, exempt: inactive(e) });
  }
  return { out, looked };
}"""


class Contrast:
    """The pairs that are too faint, gathered over many looks at one page. ``at``: what is being looked at, for the message."""

    def __init__(self) -> None:
        self.found: dict[tuple[str, ...], dict[str, Any]] = {}
        self.looked = 0

    def look(self, page: Page, at: str) -> None:
        """As it stands, with everything that can be pressed hovered over, and with everything focused."""
        page.mouse.move(0, 0)
        self._measure(page, at, "")
        for state, mode in ((["hover"], ""), (["focus", "focus-visible"], "focus")):
            self._forced(page, f"{at}, {state[0]}", state, mode)

    def _forced(self, page: Page, at: str, state: list[str], mode: str) -> None:
        for last in (False, False, False, False, True):
            cdp = page.context.new_cdp_session(page)  # its end takes the forced state away again
            try:
                cdp.send("DOM.enable")
                cdp.send("CSS.enable")
                root = cdp.send("DOM.getDocument", {"depth": -1})["root"]["nodeId"]
                for node in cdp.send("DOM.querySelectorAll", {"nodeId": root, "selector": PRESSED})["nodeIds"]:
                    cdp.send("CSS.forcePseudoState", {"nodeId": node, "forcedPseudoClasses": state})
                self._measure(page, at, mode)
                return
            except Error as exc:
                if last or "Could not find node" not in str(exc):  # the page drew itself anew in between
                    raise
            finally:
                cdp.detach()

    def _measure(self, page: Page, at: str, mode: str) -> None:
        got = page.evaluate(MEASURE, mode)
        self.looked += got["looked"]
        for f in got["out"]:
            self.found.setdefault((f["what"], f["where"], f["fg"], f["bg"], str(f["exempt"])), {**f, "at": at})

    def faint(self, *, exempt: bool = False) -> list[str]:
        return [f"{f['what']} {f['ratio']}:1 (needs {f['need']}) {f['fg']} on {f['bg']}: {f['where']} {f['words']!r} [{f['at']}]" for f in self.found.values() if f["exempt"] is exempt]
