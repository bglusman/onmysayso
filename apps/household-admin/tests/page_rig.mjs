// The real page without a browser: just enough of a document for the modules in static/, talking to the real app on this machine.
// No layout and no CSS: what is seen, spoken and reached with Tab needs a browser. node page_rig.mjs <static folder> <address> <code> <scenario> [json]
import { pathToFileURL } from "node:url";

const [, , folder, base, code, scenario, given = "{}"] = process.argv;
const args = JSON.parse(given);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---- a small document

const PART = /^(\*|[a-z][a-z0-9]*)?((?:#[\w-]+|\.[\w-]+|\[[^\]]+\]|:[a-z-]+)*)$/i;
function fits(el, part) {
  const [, tag, rest] = part.match(PART) ?? (() => { throw new Error(`a selector this rig does not know: ${part}`); })();
  if (tag && tag !== "*" && el.localName !== tag.toLowerCase()) return false;
  return (rest.match(/#[\w-]+|\.[\w-]+|\[[^\]]+\]|:[a-z-]+/g) ?? []).every((p) => {
    if (p[0] === "#") return el.id === p.slice(1);
    if (p[0] === ".") return (el.getAttribute("class") || "").split(" ").includes(p.slice(1));
    if (p === ":hover") return false;
    const [, name, how, quoted] = p.match(/^\[([\w-]+)(?:(\^?=)(.*))?\]$/);
    const value = quoted?.replace(/^(["'])(.*)\1$/, "$2").replaceAll("\\", "");
    const has = el.getAttribute(name);
    return has !== null && (!how || (how === "=" ? has === value : has.startsWith(value)));
  });
}
const matches = (el, selector) => selector.split(/,(?![^[]*\])/).some((one) => {
  const parts = one.trim().match(/(?:\[[^\]]*\]|[^\s[])+/g);
  if (!fits(el, parts.pop())) return false;
  for (let up = el.parentElement; parts.length; up = up.parentElement) {
    if (!up) return false;
    if (fits(up, parts.at(-1))) parts.pop();
  }
  return true;
});

class Text { constructor(data) { this.textContent = String(data); this.parentElement = null; } }
class Element extends EventTarget {
  constructor(name) { super(); this.localName = name; this.tagName = name.toUpperCase(); this.kids = []; this.attributes = {}; this.parentElement = null; this.scrollTo = () => {};
    this.dataset = new Proxy(this, { get: (t, k) => t.getAttribute(data(k)) ?? undefined, set: (t, k, v) => (t.setAttribute(data(k), v), true), has: (t, k) => t.getAttribute(data(k)) !== null, deleteProperty: (t, k) => (t.removeAttribute(data(k)), true) }); }
  getAttribute(k) { return this.attributes[k] ?? null; }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  removeAttribute(k) { delete this.attributes[k]; }
  get children() { return this.kids.filter((k) => k instanceof Element); }
  get textContent() { return this.kids.map((k) => k.textContent).join(""); }
  set textContent(v) { this.replaceChildren(v); }
  get isConnected() { return document.documentElement.contains(this); }
  contains(other) { for (let e = other; e; e = e.parentElement) if (e === this) return true; return false; }
  matches(s) { return matches(this, s); }
  closest(s) { for (let e = this; e; e = e.parentElement) if (matches(e, s)) return e; return null; }
  querySelectorAll(s) { return this.children.flatMap((c) => [...(matches(c, s) ? [c] : []), ...c.querySelectorAll(s)]); }
  querySelector(s) { return this.querySelectorAll(s)[0] ?? null; }
  put(at, nodes) { const all = nodes.map((n) => (n instanceof Element || n instanceof Text ? n : new Text(n))); all.forEach((n) => { n.parentElement?.drop(n); n.parentElement = this; }); this.kids.splice(at, 0, ...all); }
  drop(node) { if (node instanceof Element && node.contains(document.activeElement)) document.activeElement = document.body; this.kids.splice(this.kids.indexOf(node), 1); node.parentElement = null; }
  append(...nodes) { this.put(this.kids.length, nodes); }
  replaceChildren(...nodes) { [...this.kids].forEach((k) => this.drop(k)); this.append(...nodes); }
  after(...nodes) { this.parentElement.put(this.parentElement.kids.indexOf(this) + 1, nodes); }
  replaceWith(...nodes) { const up = this.parentElement, at = up.kids.indexOf(this); up.drop(this); up.put(at, nodes); }
  remove() { this.parentElement?.drop(this); }
  focus() { if (this.isConnected && !this.disabled) document.activeElement = this; }
  select() {}
  dispatchEvent(event) { // it goes up, as in a page
    let done = true;
    const seen_first = new Event(event.type, { cancelable: true });
    Object.defineProperties(seen_first, { target: { value: this }, repeat: { value: Boolean(event.repeat) }, key: { value: event.key }, timeStamp: { value: event.timeStamp } });
    if (event.bubbles && this.isConnected) document.hear(seen_first, first);
    for (let e = this; e; e = event.bubbles ? e.parentElement ?? (e === document.documentElement ? document : null) : null) {
      const now = new Event(event.type, { cancelable: true });
      Object.defineProperties(now, { target: { value: this }, currentTarget: { value: e }, repeat: { value: Boolean(event.repeat) }, key: { value: event.key }, timeStamp: { value: event.timeStamp } });
      if (e === document ? !document.hear(now) : !EventTarget.prototype.dispatchEvent.call(e, now)) done = false;
    }
    return done;
  }
  click() {
    if (this.disabled) return;
    if (this.localName === "input" && ["radio", "checkbox"].includes(this.type)) {
      if (this.type === "radio" && this.checked) return;
      if (this.type === "radio") for (const r of document.querySelectorAll("input[type=radio]")) if (r.name === this.name) r.checked = false;
      this.checked = this.type === "radio" || !this.checked;
      for (const kind of ["input", "change"]) this.dispatchEvent(new Event(kind, { bubbles: true }));
    }
    this.dispatchEvent(new Event("click", { bubbles: true }));
    if (this.localName === "button" && this.type === "submit") this.closest("form")?.dispatchEvent(new Event("submit", { bubbles: true }));
  }
  showModal() { this.back = document.activeElement; this.open = true; }
  close() { if (!this.open) return; this.open = false; this.back?.focus(); setTimeout(() => this.dispatchEvent(new Event("close"))); }
}
const data = (key) => `data-${key.replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`)}`;
for (const k of ["id", "type", "name", "href"]) Object.defineProperty(Element.prototype, k, { get() { return this.getAttribute(k) ?? ""; }, set(v) { this.setAttribute(k, v); } });
for (const k of ["disabled", "hidden", "open"]) Object.defineProperty(Element.prototype, k, { get() { return this.getAttribute(k) !== null; }, set(v) { if (v) this.setAttribute(k, ""); else this.removeAttribute(k); } });
Object.defineProperty(Element.prototype, "value", { // of a select: only what is one of its options
  get() { return this.localName === "select" ? this.picked ?? this.querySelector("option")?.getAttribute("value") ?? "" : this.typed ?? this.getAttribute("value") ?? ""; },
  set(v) { if (this.localName === "option") this.setAttribute("value", v); else if (this.localName === "select") this.picked = v; else this.typed = String(v); } });

const root = new Element("html"), body = new Element("body"), heard = new EventTarget(), first = new EventTarget(); // `first`: who listens on the way down
for (const id of ["app", "toasts"]) { const el = new Element("div"); el.id = id; body.append(el); }
const place = new URL(base);
const address = { get pathname() { return place.pathname; }, get search() { return place.search; }, get hash() { return place.hash; }, get origin() { return place.origin; } };
const move = (_state, _title, to) => { const next = new URL(to, place); place.href = next.href; };
let cookie = "", csrf = "";
const real = globalThis.fetch;
const seen = [];
Object.assign(globalThis, {
  document: { documentElement: root, body, activeElement: body, visibilityState: "visible", title: "", createElement: (n) => new Element(n), createElementNS: (_ns, n) => new Element(n),
    getElementById: (id) => (id ? root.querySelector(`#${id}`) : null), querySelector: (s) => root.querySelector(s), querySelectorAll: (s) => root.querySelectorAll(s), contains: (e) => root.contains(e),
    addEventListener: (k, f, down) => (down ? first : heard).addEventListener(k, (e) => f(e.of)), removeEventListener() {}, hear(e, by = heard) { const o = new Event(e.type, { cancelable: true }); o.of = e; by.dispatchEvent(o); return !e.defaultPrevented; } },
  window: globalThis, location: address, history: { pushState: move, replaceState: move }, localStorage: { getItem: () => null, setItem() {} }, matchMedia: () => ({ matches: true, addEventListener() {} }),
  CSS: { escape: (s) => s }, EventSource: class News extends EventTarget { static CLOSED = 2; readyState = 0; constructor() { super(); News.last = this; } close() {} }, scrollTo() {}, addEventListener() {}, removeEventListener() {},
  fetch: async (path, options) => {
    const answer = await real(new URL(path, base), { ...options, headers: { ...options.headers, cookie, ...(options.method === "POST" ? { origin: new URL(base).origin } : {}) } });
    for (const c of answer.headers.getSetCookie()) if (!/_known|browser/i.test(c.split("=")[0])) cookie = c.split(";")[0];
    if (options.method === "POST") seen.push({ path, ...JSON.parse(options.body) });
    const whole = await answer.arrayBuffer(); // the end of an answer may come long after its beginning: until then it is under way
    if (path.startsWith("/api/v1/session")) csrf = JSON.parse(new TextDecoder().decode(whole)).csrf ?? csrf;
    return new Response(whole.byteLength ? whole : null, { status: answer.status, headers: answer.headers });
  } });
Object.defineProperty(globalThis, "navigator", { value: {} });
root.append(body);

// ---- what somebody does and is told

const until = async (test, what) => { for (const end = Date.now() + 8000; Date.now() < end; await sleep(5)) { const got = test(); if (got) return got; } throw new Error(`never: ${what}`); };
if (args.early) { const later = globalThis.setTimeout; globalThis.setTimeout = (f, ms, ...a) => later(f, ms >= 1000 ? ms - 40 : ms, ...a); } // node on a busy machine: a timer counts from before the work that set it
let under_way = 0;
{ // A reply that arrived is not yet read, and the page says nothing new before it is: reading counts as under way too.
  const f = globalThis.fetch;
  const read = (r) => { const j = r.json.bind(r); r.json = async () => { under_way++; try { return await j(); } finally { under_way--; } }; return r; };
  globalThis.fetch = async (...a) => { under_way++; try { return read(await f(...a)); } finally { under_way--; } };
}
const quiet = async () => { for (let calm = 0; calm < 5; await sleep(4)) calm = under_way ? 0 : calm + 1; };
const find = (s) => document.querySelector(s) ?? (() => { throw new Error(`not there: ${s}`); })();
const sheet = () => document.querySelector("dialog[open]");
const shownName = (el) => { const say = (n) => (n instanceof Text ? n.textContent : n.getAttribute("aria-hidden") === "true" ? "" : n.kids.map(say).join(" ")); return say(el).replace(/\s+/g, " ").trim(); };
const label = (el) => (el.id && document.querySelectorAll("label").find((l) => l.getAttribute("for") === el.id)) || el.closest("label");
const nameOf = (el) => el.getAttribute("aria-label") || (/^(INPUT|SELECT|TEXTAREA)$/.test(el.tagName) ? label(el) && shownName(label(el)) : shownName(el)) || "";
const press = (el) => { el.focus(); el.click(); };
const named = (where, words) => where.querySelectorAll("button").find((b) => nameOf(b).startsWith(words)) ?? (() => { throw new Error(`no button ${words}`); })();
/** One press as a browser tells it: by finger or mouse, by key (`again`: it is held down), or by a screen reader or a switch, which only clicks. */
const begin = (el, how) => el.dispatchEvent(Object.assign(new Event(how === "finger" ? "pointerdown" : "keydown", { bubbles: true }), { repeat: how === "held", key: "Enter" }));
const finish = (el, how) => { el.click(); if (how !== "held") el.dispatchEvent(new Event(how === "finger" ? "pointerup" : "keyup", { bubbles: true })); };
const by = (el, how) => { if (how === "reader") return el.click(); begin(el, how); return finish(el, how); };
const waits = (el) => el.getAttribute("aria-disabled") === "true";
const agree = async () => { await until(() => !waits(assent()), "time to read"); press(assent()); };
const assent = () => sheet().querySelectorAll("button").find((b) => /^(Yes|Do it)/.test(nameOf(b)));
const type = (el, text) => { el.focus(); el.value = text; el.dispatchEvent(new Event("input", { bubbles: true })); };
const focus = () => (document.activeElement === body ? "" : document.activeElement.dataset.key || nameOf(document.activeElement) || document.activeElement.tagName);
const open = async (path) => { window.SaySoPage.go(path); await until(() => location.pathname === path.split("?")[0] && document.querySelector("main h1") && !document.querySelector(".loading"), path); await quiet(); };
/** What the controls of a screen show. */
const shows = () => Object.fromEntries(find("main").querySelectorAll("input[type=radio],button[role=switch]").map((e) => [e.dataset.key || nameOf(e), e.type === "radio" ? e.checked === true : e.getAttribute("aria-checked")]));

await import(pathToFileURL(`${folder}/app.js`).href);
place.hash = `#code=${code}`;
await until(() => document.querySelectorAll("input[type=password]").length === 2, "the first start");

const RUN = {
  /** The first start: what is wrong is said at its field. */
  async look() { await open(args.path); return { text: find("main").textContent, radios: [...document.querySelectorAll("main input[type=radio]")].map((i) => [i.value, Boolean(i.checked)]) }; },
  async door() {
    const [first, ...passwords] = document.querySelectorAll("input"), out = [];
    const look = () => document.querySelectorAll("input").map((i) => [i.getAttribute("aria-invalid"), (i.getAttribute("aria-describedby") || "").split(" ").map((id) => document.getElementById(id)?.textContent).join(" ")]);
    for (const [c, a, b] of [["WRNG-CODE", args.password, args.password], [code, args.password, "another one"], [code, "short", "short"]]) {
      type(first, c); type(passwords[0], a); type(passwords[1], b);
      named(document, "Set the password").click(); await sleep(50); await quiet();
      out.push({ focus: document.querySelectorAll("input").indexOf(document.activeElement), fields: look() });
    }
    return out;
  },
  /** Press every choice and switch of a screen, and say no whenever it asks. Then the screen has to show what a new drawing of it shows. */
  async no() {
    const out = { wrong: [], asked: 0, sheets: [], focus: [] };
    for (const path of args.paths) {
      await open(path);
      for (const key of Object.keys(shows())) {
        const el = find(`main [data-key="${key}"]`);
        if (el.disabled || (el.type === "radio" && el.checked) || /^density/.test(key)) continue;
        press(el); await quiet();
        if (sheet()) {
          out.asked++;
          out.sheets.push(sheet().querySelectorAll("button").map(nameOf));
          if (/^Yes|^Do it/.test(focus())) out.focus.push(`${path}: ${key} starts on ${focus()}`);
          named(sheet(), "Leave it").click(); await sleep(5); await quiet();
        }
        if (!focus()) out.focus.push(`${path}: ${key} loses it`);
        const now = shows();
        await open("/history"); await open(path);
        const so = shows();
        for (const k of new Set([...Object.keys(now), ...Object.keys(so)])) if (now[k] !== so[k]) out.wrong.push(`${path}, ${key} pressed: ${k} shows ${now[k]} and is ${so[k]}`);
      }
    }
    return out;
  },
  /** A draft in one form, and a no to something else on the same screen. */
  async draft() {
    await open(`/people/${args.name}`);
    type(find("main form textarea"), "half a thought");
    press(find('[data-key="role teen"]')); await until(sheet, "a question"); named(sheet(), "Leave it").click(); await sleep(5); await quiet();
    const after = { text: find("main form textarea").value, teen: find('[data-key="role teen"]').checked === true, focus: focus() };
    press(named(find("main form"), "Save")); await until(sheet, "a question"); named(sheet(), "Leave it").click(); await sleep(5); await quiet();
    after.declined = find("main form textarea").value;
    press(named(find("main form"), "Save")); await until(sheet, "a question"); await agree(); await sleep(5); await quiet();
    return { ...after, saved: find("main form textarea").value, dirty: document.querySelectorAll("[data-dirty]").length, focus_after: focus() };
  },
  /** A new name stands in the heading at once. */
  async rename() { await open(`/rooms/${args.satellite}`); type(find("main form input"), "Another name"); press(named(find("main form"), "Save")); await quiet(); if (sheet()) await agree(); await sleep(5); await quiet(); return { heading: find("main h1").textContent }; },
  /** Something the server does not accept is said in the form, and stays. */
  async refused() {
    await open("/privacy"); const days = find("main input[type=number]"); type(days, "9999"); press(named(days.closest("form"), "Save")); await sleep(5); await quiet();
    const now = find("main input[type=number]");
    return { value: now.value, invalid: now.getAttribute("aria-invalid"), says: (now.getAttribute("aria-describedby") || "").split(" ").map((id) => document.getElementById(id)?.textContent).join(" ") };
  },
  /** Ask for more time again and again, say yes too late, and then in time. */
  async time() {
    await open(`/people/${args.name}`); press(find('[data-key="role teen"]')); await until(sheet, "a question");
    const el = sheet(), says = () => el.querySelector("[role=alert]").textContent, out = { tells: document.getElementById(el.getAttribute("aria-describedby")).textContent, waits: el.textContent.includes("waits until") };
    const more = el.querySelectorAll("button").find((b) => b.textContent === "Give me more time");
    out.hidden_first = more.hidden; await until(() => !more.hidden, "a warning"); out.warned = says(); out.over_when_warned = seen.some((c) => c.confirm);
    for (let i = 0; i < args.times; i++) { await sleep(args.wait); press(more); await quiet(); }
    out.focus = focus(); out.extended = says(); out.looks = seen.filter((c) => c.look && c.role).length;
    await until(() => says().startsWith("The time is over"), "the end"); named(el, "Yes").click(); await quiet();
    out.too_late = says(); out.still_open = sheet() === el; out.confirmed = seen.filter((c) => c.confirm).length; out.chosen = find('main [data-key="role teen"]').checked === true;
    named(el, "Yes").click(); await sleep(5); await quiet(); out.done = find("#toasts").textContent; out.teen = find('main [data-key="role teen"]').checked === true;
    return out;
  },
  /** Another page changes something the question speaks of, and then somebody asks for more time. */
  async moved() {
    await open(`/people/${args.name}`); press(find('[data-key="role teen"]')); await until(sheet, "a question"); const el = sheet(), more = el.querySelectorAll("button").find((b) => b.textContent === "Give me more time");
    await fetch("/api/v1/satellites/rename", { method: "POST", headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf }, body: JSON.stringify({ satellite: "kitchen-speaker", name: "Pantry" }) });
    more.focus(); more.click(); await quiet();
    return { says: el.querySelector("[role=alert]").textContent, tells: document.getElementById(el.getAttribute("aria-describedby")).textContent, focus: document.activeElement.localName, heading: el.querySelector("h2").textContent };
  },
  /** The thing the heading names gets another name meanwhile. */
  async renamed() {
    await open("/rooms/kitchen-speaker"); press(find('[data-key="unknown adult"]')); await until(sheet, "a question"); const el = sheet(), before = el.querySelector("h2").textContent;
    await fetch("/api/v1/satellites/rename", { method: "POST", headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf }, body: JSON.stringify({ satellite: "kitchen-speaker", name: "Pantry" }) });
    el.querySelectorAll("button").find((b) => b.textContent === "Give me more time").click(); await quiet(); return { before, heading: el.querySelector("h2").textContent };
  },
  /** The question changes while it is open, or after its time (`late`), and somebody presses yes twice. Then once more, with time to read. */
  async twice() {
    const yes = () => sheet().querySelectorAll("button").find((b) => /^(Yes|Do it)/.test(b.textContent)), days = () => seen.filter((c) => c.confirm).length;
    const post = (path, body) => fetch(`/api/v1/${path}`, { method: "POST", headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf }, body: JSON.stringify(body) });
    await open("/settings/file"); const text = find("main textarea"); type(text, text.value.replace('"keep_days": 7', '"keep_days": 5')); press(named(text.closest("form"), "Look at the change")); await until(sheet, "a question"); await quiet();
    const out = { first: yes().textContent, waits_at_first: waits(yes()) }; const before = sheet(), counted = days(); by(yes(), "reader"); await quiet(); out.at_once = days() - counted; await until(() => !waits(yes()), "time to read");
    await post("privacy/set_record", { on: false }); if (args.late) await until(() => /^The time is over/.test(before.querySelector("[role=alert]").textContent), "the end");
    const start = yes(); start.focus(); if (args.how === "held") begin(start, "key");
    by(start, args.how); await until(() => sheet() && waits(yes()), "other words"); await quiet();
    const now = yes(), sent = days(); out.word = now.textContent; out.waits = waits(now); out.disabled = now.disabled; out.name = sheet().querySelector("h2").textContent; now.focus(); by(now, args.how); await quiet();
    out.second = { sent: days() - sent, asks: yes() === now, says: sheet()?.querySelector("[role=alert]").textContent, focus: document.activeElement === now };
    if (!["held", "reader"].includes(args.how)) begin(now, args.how); // one that begins too early and ends when the button is ready
    await until(() => !waits(now), "the button to be ready"); if (args.how === "held") by(now, "held"); else if (args.how !== "reader") finish(now, args.how); await quiet(); out.begun_early = days() - sent;
    if (args.how === "held") now.dispatchEvent(new Event("keyup", { bubbles: true })); await sleep(750); out.usable = !waits(now); by(now, args.how === "held" ? "key" : args.how); await sleep(5); await quiet(); out.then = days() - sent; out.done = find("#toasts").textContent;
    return out;
  },
  /** The answer is an error, or none arrives, to the look or to the yes: the page shows what is so. */
  async failed() {
    const out = [], real_fetch = globalThis.fetch;
    for (const how of ["500", "gone"]) for (const when of ["look", "yes"]) for (const [path, key] of [["/people/Theo", "role teen"], ["/privacy", "everyone"], ["/behaviour/unsure_wake", "rule quiet"]]) {
      await open(path); const before = shows();
      const bad = async (at, o) => { if (how === "gone") { globalThis.fetch = async () => { throw new TypeError("no line"); }; return globalThis.fetch(); } return new Response('{"error":{"code":"broken","message":"Something went wrong."}}', { status: 500 }); };
      globalThis.fetch = (at, o) => (o.method === "POST" && o.body.includes(when === "look" ? '"look"' : '"confirm"') ? bad(at, o) : real_fetch(at, o));
      press(find(`[data-key="${key}"]`)); if (when === "yes") { await until(sheet, "a question"); await quiet(); await agree(); } await sleep(10); await quiet();
      const so = () => JSON.stringify(shows()) === JSON.stringify(before) && !sheet() && (find("#toasts").textContent || (how === "gone" && when === "look")); // as soon as it is, and no longer than two seconds
      for (const end = Date.now() + 2000; !so() && Date.now() < end;) await sleep(10);
      out.push({ how, when, key, right: JSON.stringify(shows()) === JSON.stringify(before), says: find("#toasts").textContent, focus: focus() }); globalThis.fetch = real_fetch; find("#toasts").replaceChildren(); EventSource.last.onopen(); await quiet();
    }
    return out;
  },
  /** The yes is carried out and its answer never arrives. Then the news come back, or (`silent`) only the line does. A draft, the focus and an open question stay. */
  async lost() {
    await open("/people/Theo"); type(find("main form textarea"), "half a thought"); const f = globalThis.fetch;
    globalThis.fetch = async (at, o) => { if (o.method === "POST" && o.body.includes('"confirm"')) { await f(at, o); globalThis.fetch = async () => { throw new TypeError("no line"); }; } if (globalThis.fetch !== cut) return globalThis.fetch(at, o); return f(at, o); };
    const cut = globalThis.fetch; press(find('[data-key="role teen"]')); await until(sheet, "a question"); await quiet(); await agree(); await until(() => find("#toasts").textContent, "a word"); await sleep(20);
    const at = () => ({ teen: find('main [data-key="role teen"]').checked === true, text: find("main form textarea").value, banner: !find(".offline").hidden }); const out = { down: at(), says: find("#toasts").textContent };
    globalThis.fetch = f; if (args.dialog) { press(document.querySelectorAll("button").find((b) => b.dataset.key === "more")); } else find("main form textarea").focus();
    const focused = document.activeElement; if (args.silent) await until(() => find('main [data-key="role teen"]').checked, "the truth"); else { EventSource.last.onerror(); EventSource.last.onopen(); } await sleep(5); await quiet();
    return { ...out, up: at(), focus: document.activeElement === focused, open: Boolean(sheet()) };
  },
  /** Names typed for a new satellite, and one opened entry of the history, when the screen is drawn again. */
  async again() {
    const rename = async (name) => { await fetch("/api/v1/satellites/rename", { method: "POST", headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf }, body: JSON.stringify({ satellite: "office-mac", name }) }); news(name); await sleep(5); await quiet(); };
    const news = (name) => { if (name === "One") { EventSource.last.onerror(); EventSource.last.onopen(); } else EventSource.last.dispatchEvent(Object.assign(new Event("change"), { data: "{}" })); };
    await open("/rooms/new"); press(named(find("main"), "Go on")); const texts = ["Bedroom lamp", "bedroom", "x.local"]; document.querySelectorAll(".wizard input").forEach((i, n) => type(i, texts[n])); const old = find(".wizard"); await rename("One"); const out = { new_drawing: find(".wizard") !== old, texts: document.querySelectorAll(".wizard input").map((i) => i.value) };
    for (const n of ["Two", "Three", "Four"]) await rename(n); await open("/history"); const one = document.querySelectorAll("main details")[1]; one.open = true; one.querySelector("summary").focus(); const key = one.dataset.key; await rename("Five");
    return { ...out, entries: document.querySelectorAll("main details").length, open: document.querySelectorAll("main details[open]").map((d) => d.dataset.key), key, focus: document.activeElement.parentElement?.dataset.key };
  },
  /** The server forgot the question (it was started again): it is asked once more, and says why. */
  async forgotten() {
    await open(`/people/${args.name}`); press(find('[data-key="role teen"]')); await until(sheet, "a question"); const f = globalThis.fetch; let once = true;
    globalThis.fetch = (path, o) => f(path, once && o.body?.includes('"confirm"') ? { ...o, body: ((once = false), o.body.replace(/"confirm":"[^"]+"/, '"confirm":"gone"')) } : o);
    const first = sheet(); await agree(); await until(() => sheet() && sheet() !== first, "a second question"); const says = sheet().querySelector("[role=alert]").textContent; await agree(); await sleep(5); await quiet();
    return { says, done: find("#toasts").textContent };
  },
  /** A success during the recovery debounce keeps the offline warning until the page is redrawn. */
  async debounce() {
    await open(`/people/${args.name}`);
    EventSource.last.onerror(); EventSource.last.onopen(); await quiet(); // sets drawn = now
    const f = globalThis.fetch;
    globalThis.fetch = async () => { throw new TypeError("no line"); };
    EventSource.last.dispatchEvent(Object.assign(new Event("change"), { data: "{}" }));
    await until(() => !find(".offline").hidden, "offline warning");
    globalThis.fetch = f;
    EventSource.last.onopen(); // succeeds during the debounce window without redrawing
    const during = { banner: !find(".offline").hidden };
    await until(() => find(".offline").hidden, "warning cleared after debounce");
    await quiet();
    return { during, after: { banner: !find(".offline").hidden } };
  },
  /** One of the reads of a screen never arrives, and the others do. How often is it all asked again? */
  async part() {
    await open("/privacy"); const f = globalThis.fetch; let asked = 0;
    globalThis.fetch = async (at, o) => { if (at.includes("settings/checks")) { asked++; throw new TypeError("no line"); } return f(at, o); };
    window.SaySoPage.go("/settings"); EventSource.last.onerror(); const from = Date.now(); await sleep(args.ms); return { asked, ms: Date.now() - from };
  },
  /** Open every sheet: it can be closed, the focus is in it, and goes back to where it came from. */
  async sheets() {
    const out = [];
    for (const [path, key] of args.openers) {
      await open(path); const from = document.querySelectorAll("button").find((b) => (b.dataset.key || "").startsWith(key)); press(from); await until(sheet, `${path} ${key}`);
      const close = sheet().querySelectorAll("button").filter((b) => nameOf(b) === "Close" && shownName(b) === "Close").length, inside = sheet().contains(document.activeElement);
      const words = document.getElementById(sheet().getAttribute("aria-labelledby"))?.textContent; named(sheet(), "Close").click(); await sleep(5); await quiet();
      out.push({ path, key, close, inside, words, back: document.activeElement === from || (Boolean(from.dataset.key) && document.activeElement.dataset.key === from.dataset.key), // after a no the screen is drawn again: the same button, and another element
        gone: !sheet() });
    }
    return out;
  },
  /** Every control of every screen: its name, and the words that can be seen on it. */
  async names() {
    const out = [];
    for (const path of args.paths) { await open(path); for (const el of document.querySelectorAll("button,a,input,select,textarea,summary")) out.push({ path, tag: el.tagName, role: el.getAttribute("role"), name: nameOf(el), seen: /^(BUTTON|A)$/.test(el.tagName) ? shownName(el) : "", key: el.dataset.key || "" }); }
    return out;
  },
};
if (scenario !== "door") {
  for (const i of document.querySelectorAll("input[type=password]")) type(i, args.password);
  named(document, "Set the password").click();
  await until(() => document.querySelector(".bar") && document.querySelector("main h1"), "home"); await quiet();
}
const result = await RUN[scenario]();
process.stdout.write(JSON.stringify(result), () => process.exit(0));
