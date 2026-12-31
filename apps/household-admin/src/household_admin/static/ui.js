// Small pieces that every screen is made of. Text always goes in as text, never as markup.

const SVG = "http://www.w3.org/2000/svg";

export function h(tag, props = {}, ...children) {
  const [name, ...classes] = tag.split(".");
  const el = name === "svg" || name === "path" ? document.createElementNS(SVG, name) : document.createElement(name);
  if (classes.length) el.setAttribute("class", classes.join(" "));
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key === "value") el.value = value;
    else if (key === "checked") el.checked = value;
    else el.setAttribute(key, value === true ? "" : value);
  }
  el.append(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false && c !== ""));
  return el;
}

let ids = 0;
export const newId = (what = "f") => `${what}-${++ids}`;

// ---- words

export const list = (words) => (words.length < 2 ? words.join("") : `${words.slice(0, -1).join(", ")} and ${words.at(-1)}`);
export const upper = (text) => text.charAt(0).toUpperCase() + text.slice(1);

export function ago(at) {
  if (!at) return "never seen";
  const s = Math.max(0, Date.now() / 1000 - at);
  if (s < 45) return "just now";
  if (s < 3600) return `${Math.max(1, Math.round(s / 60))} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return new Date(at * 1000).toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" });
}

export const clock = (at) => new Date(at * 1000).toLocaleString(undefined, { weekday: "short", hour: "2-digit", minute: "2-digit" });
export const size = (n) => (n < 1000 ? `${n} bytes` : n < 1e6 ? `${Math.round(n / 1000)} KB` : `${(n / 1e6).toFixed(1)} MB`);
export const seconds = (ms) => (ms < 1000 ? `${(ms / 1000).toFixed(1)} s` : `${(ms / 1000).toFixed(1)} s`);

// ---- signs: a colour never stands alone

const SIGNS = { yes: "✓", no: "✕", some: "!", hush: "●", none: "–" };
const TONE = { ok: "yes", on: "yes", bad: "no", warn: "some", away: "no", unknown: "none", off: "none", info: "hush" };
export const tone = (state) => TONE[state] || state;

export function chip(kind, words) {
  return h("span.chip", { "data-tone": kind }, h("span.sign", { "aria-hidden": "true" }, SIGNS[kind] || SIGNS.none), words);
}

// ---- layout

/** The coloured top of a screen. `kind` is what the colour says: yes, no, some, hush, or plain when it says nothing. */
export function stage(kind, title, ...rest) {
  return h("header.stage", { "data-tone": kind }, h("h1.big", { tabindex: "-1", id: "title" }, title), ...rest);
}

export function part(title, { note = "", side = null, id = undefined } = {}, ...rest) {
  return h("section.part", { id }, h("div.part-head", {}, h("h2.big", {}, title), side), note && h("p.note", {}, note), ...rest);
}

/** A ruled row: what it is on the left, the rest on the right. */
export function row(left, ...right) {
  return h("div.row", {}, h("div.row-left", {}, left), h("div.row-right", {}, ...right));
}

export function empty(title, text, action = null) {
  return h("div.empty", {}, h("p.big", {}, title), h("p", {}, text), action);
}

/** Rows that a denser look shows as a table. `heads`: the names of its columns, seen only there. */
export function rowTable(heads, rows) {
  return h("div.rows.table", {}, h("div.row.head", {}, heads.map((t) => h("span", {}, t))), rows);
}

// ---- roomy or compact: kept by this browser, and nothing else is

const DENSE = "sayso-density";
const roomForMouse = matchMedia("(min-width: 960px) and (pointer: fine)");

function kept() {
  try {
    return localStorage.getItem(DENSE);
  } catch {
    return null; // a private window, or storage is off: the default does
  }
}

export const density = () => (["roomy", "compact"].includes(kept()) ? kept() : roomForMouse.matches ? "compact" : "roomy");

export function useDensity(choice = null) {
  try {
    if (choice) localStorage.setItem(DENSE, choice);
  } catch (error) {
    console.warn("the choice is not kept:", error.name);
  }
  const now = choice || density();
  document.documentElement.dataset.density = now;
  for (const b of document.querySelectorAll("[data-density-choice]")) {
    if (b.type === "radio") b.checked = b.value === now;
    else b.setAttribute("aria-pressed", String(b.dataset.densityChoice === now));
  }
}
roomForMouse.addEventListener("change", () => useDensity());

export function densitySwitch() {
  const now = document.documentElement.dataset.density;
  return h("div.density", { role: "group", "aria-label": "How dense the page is" }, [["roomy", "Roomy"], ["compact", "Compact"]].map(([v, words]) => h("button", {
    type: "button", "data-density-choice": v, "data-key": `density ${v}`, "aria-pressed": String(v === now), onclick: () => useDensity(v) }, words)));
}

// ---- things to press

/** `about`: what it is for, where the words alone do not say it. It comes after them in the name, because whoever steers by voice says the
 * words that stand there. `label` is only for a button without words. */
export function button(words, press, { kind = "", key = undefined, disabled = false, about = "", label = undefined, type = "button" } = {}) {
  return h(`button.btn${kind ? `.${kind}` : ""}`, {
    type, disabled, "data-key": key, "aria-label": about ? `${words}: ${about}` : label,
    onclick: press && (async (event) => {
      const el = event.currentTarget;
      if (el.getAttribute("aria-busy")) return;
      el.setAttribute("aria-busy", "true");
      try {
        await press(event);
      } finally {
        el.removeAttribute("aria-busy");
      }
    }),
  }, words);
}

/** A link inside the page that looks like a button. */
export const goto = (words, href, kind = "quiet") => h(`a.btn.${kind}`, { href }, words);

/** `about`: as for a button. */
export function toggle(words, on, press, { disabled = false, about = "", why = "", key = undefined, tone: colour = "yes" } = {}) {
  const id = newId("why");
  return h("div.toggle", {}, h("button.switch", {
    type: "button", role: "switch", "aria-checked": String(Boolean(on)), disabled, "data-key": key || `switch ${words}`, "data-tone": colour, "aria-label": about ? `${words}: ${about}` : undefined, "aria-describedby": why ? id : undefined,
    onclick: () => press(!on),
  }, h("span.track", { "aria-hidden": "true" }, h("span.knob")), h("span.switch-words", {}, words), h("span.switch-state", { "aria-hidden": "true" }, on ? "On" : "Off")),
  why && h("p.small", { id }, why));
}

/** Something to open. `key`: its name on this screen, so that it stays open, and only it, when the screen is drawn again. */
export const fold = (key, words, content, { open = false, ...props } = {}) => h("details", { ...props, open, "data-key": key }, h("summary", { "data-key": `${key} words` }, words), content);

/** One out of a few. `options`: [value, title, explanation]. */
export function pick(legend, name, options, value, change) {
  const group = newId(name);
  return h("fieldset.pick", {}, h("legend", {}, legend), h("div.options", {}, options.map(([v, title, what]) => h("label.option", {},
    h("input", { type: "radio", name: group, value: v, checked: v === value, "data-key": `${name} ${v}`, onchange: () => change?.(v) }),
    h("span", {}, h("b", {}, title), what && h("small", {}, what))))));
}

export function field(words, control, note = "") {
  const id = control.id || newId();
  control.id = id;
  if (note) control.setAttribute("aria-describedby", `${id}-note`);
  return h("div.field", {}, h("label", { for: id }, words), control, note && h("p.small", { id: `${id}-note` }, note));
}

export const input = (props = {}) => h("input", { type: "text", autocomplete: "off", spellcheck: "false", ...props });
export const area = (props = {}) => h("textarea", { rows: "3", ...props });
export function select(options, value, props = {}) {
  const el = h("select", props, options.map(([v, words]) => h("option", { value: v }, words)));
  el.value = value;
  return el;
}

export function form(children, submit, words = "Save", { kind = "" } = {}) {
  const el = h("form.form", { novalidate: true, onsubmit: async (event) => {
    event.preventDefault();
    const go = el.querySelector("[type=submit]");
    if (go.getAttribute("aria-busy")) return;
    go.setAttribute("aria-busy", "true");
    formSays(el, "");
    Object.assign(el.dataset, { sent: "", took: "yes" });
    try { await submit(); } finally {
      go.removeAttribute("aria-busy");
      const { took } = el.dataset;
      delete el.dataset.sent;
      delete el.dataset.took;
      if (took === "yes" && el.isConnected) { // it is saved: what stands here is no longer somebody's draft, and the screen may be drawn again
        delete el.dataset.dirty;
        el.dispatchEvent(new CustomEvent("saved", { bubbles: true }));
      }
    }
  } }, ...children, h("p.wrong", { role: "alert", hidden: true, "data-says": "" }), h("div.actions", {}, h(`button.btn${kind ? `.${kind}` : ""}`, { type: "submit" }, words)));
  return el;
}

const sign = () => h("span.sign", { "aria-hidden": "true" }, SIGNS.no);

/** The form that is being sent and still on the page. */
export const sentForm = () => document.querySelector("form[data-sent]");

/** What is wrong, in the form itself: it stays until the next try. With one field in it, that is the one. */
export function formSays(el, words) {
  const at = el.querySelector("[data-says]");
  at.hidden = !words;
  at.replaceChildren(...(words ? [sign(), words] : []));
  if (words) Object.assign(el.dataset, { took: "no", dirty: "" });
  const fields = [...el.querySelectorAll("input,select,textarea")];
  if (fields.length !== 1) return;
  at.id ||= newId("wrong");
  if (!words) return right(fields[0]);
  mark(fields[0], at.id);
}

const notes = new WeakMap(); // the description a field has while nothing is wrong

function mark(control, by) {
  if (!notes.has(control)) notes.set(control, control.getAttribute("aria-describedby") || "");
  control.setAttribute("aria-invalid", "true");
  control.setAttribute("aria-describedby", `${by} ${notes.get(control)}`.trim());
}

function right(control) {
  if (!control.getAttribute("aria-invalid")) return;
  control.removeAttribute("aria-invalid");
  if (notes.get(control)) control.setAttribute("aria-describedby", notes.get(control));
  else control.removeAttribute("aria-describedby");
}

/** Say at a field what is wrong with it, and go there. It is gone with the next letter. */
export function fieldSays(control, words) {
  const id = `${control.id}-wrong`;
  document.getElementById(id)?.remove();
  control.after(h("p.wrong", { id }, sign(), words));
  mark(control, id);
  control.addEventListener("input", () => { document.getElementById(id)?.remove(); right(control); }, { once: true });
  control.focus();
}

// ---- messages

export function toast(words, { bad = false, action = null } = {}) {
  const open = document.querySelector("dialog[open] [data-dialog-says]");
  if (open) { // what is behind an open dialog is not read out, and cannot be pressed
    open.replaceChildren(...(bad ? [sign()] : []), words);
    return open;
  }
  const el = h("div.toast", { "data-tone": bad ? "no" : "plain" }, h("p", {}, bad && h("span.sign", { "aria-hidden": "true" }, SIGNS.no), words), action);
  const box = document.getElementById("toasts");
  const here = box.contains(document.activeElement);
  box.replaceChildren(el); // one at a time: a pile of them would cover the page
  if (here) document.getElementById("title")?.focus({ preventScroll: true });
  const leave = () => {
    if (el.matches(":hover") || el.contains(document.activeElement)) setTimeout(leave, 4000); // somebody is about to press it
    else el.remove();
  };
  setTimeout(leave, action ? 20000 : bad ? 12000 : 8000);
  return el;
}

/** A sheet over the page. It can always be closed by a button that can be seen, and starts at its heading, so that nobody says yes to what
 * they have not come to yet. `tells`: the element with the words that belong to its title. */
export function dialog(title, content, actions, { wide = false, tells = null } = {}) {
  const id = newId("dialog");
  const before = document.activeElement?.dataset?.key;
  const el = h(`dialog.sheet${wide ? ".wide" : ""}`, { "aria-labelledby": id, "aria-describedby": tells?.id }, h("div.sheet-in", {}, h("div.sheet-head", {}, h("h2.big", { id, tabindex: "-1" }, title), button("Close", () => el.close(), { kind: "quiet" })),
    ...[content].flat(), h("p.sheet-says", { role: "status", "data-dialog-says": "" }), actions && h("div.actions", {}, actions)));
  el.addEventListener("close", () => {
    el.remove();
    (before && document.querySelector(`[data-key="${CSS.escape(before)}"]`))?.focus();
  });
  el.addEventListener("click", (event) => { if (event.target === el && !el.querySelector("[data-dirty]")) el.close(); }); // beside it; not when something is typed in it
  document.body.append(el);
  el.showModal();
  el.querySelector("h2").focus();
  return el;
}
