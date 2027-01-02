// The frame of the page: which screen is shown, the menu, and what happens when something changes elsewhere.

import { door, listen, onTrouble, read, session } from "./api.js";
import { onChanged } from "./change.js";
import { prepare, shell } from "./shell.js";
import { button, densitySwitch, dialog, h, toast, useDensity } from "./ui.js";
import * as activity from "./screens/activity.js";
import * as behaviour from "./screens/behaviour.js";
import * as devices from "./screens/devices.js";
import * as entrance from "./screens/door.js";
import * as history from "./screens/history.js";
import * as models from "./screens/models.js";
import * as overview from "./screens/overview.js";
import * as pair from "./screens/pair.js";
import * as people from "./screens/people.js";
import * as privacy from "./screens/privacy.js";
import * as rooms from "./screens/rooms.js";
import * as settings from "./screens/settings.js";
import * as skills from "./screens/skills.js";

// Every screen has an address of its own, so that an app or a notification can open it. `main`: in the bar at the bottom of a phone.
const SCREENS = [
  { path: "", name: "Home", screen: overview, main: true },
  { path: "rooms", name: "Rooms", screen: rooms, main: true },
  { path: "people", name: "People", screen: people, main: true },
  { path: "activity", name: "Activity", screen: activity, main: true },
  { path: "skills", name: "Skills", screen: skills },
  { path: "behaviour", name: "Behaviour", screen: behaviour },
  { path: "devices", name: "Devices", screen: devices },
  { path: "privacy", name: "Privacy", screen: privacy },
  { path: "models", name: "Models", screen: models },
  { path: "history", name: "History", screen: history },
  { path: "settings", name: "Settings", screen: settings },
];

const app = document.getElementById("app");
let now = { path: null, data: "", stop: null, signedIn: false };
let turn = 0;
let redraw = false; // a control may show what was chosen and not what is so: the next drawing counts even if the data is what it was
let tell = false; // somebody narrowed a list: the next drawing says how much is in it
// Read out and not seen. It stays on the page while screens are drawn again, or nothing would be heard.
const heard = h("p.sr", { role: "status", "data-heard": "" });

function where() {
  const [first = "", ...rest] = location.pathname.split("/").filter(Boolean).map(decodeURIComponent);
  return { first, rest };
}

/** The same screen with another choice from its list: the focus stays where it is, and what came of it is said. */
function narrow(address) {
  window.history.pushState({}, "", address);
  heard.textContent = "";
  tell = true;
  show({ again: true });
}

export function go(address, { replace = false } = {}) {
  if (address !== location.pathname + location.search) window.history[replace ? "replaceState" : "pushState"]({}, "", address);
  show({ fresh: true });
}

function menu(current) {
  const link = (s) => h("a", { href: `/${s.path}`, "aria-current": s.path === current ? "page" : undefined }, s.name);
  const others = SCREENS.filter((s) => !s.main);
  const more = h("button", { type: "button", "aria-current": others.some((s) => s.path === current) ? "page" : undefined, "data-key": "more", onclick: () => {
    const sheet = dialog("Everything else", h("nav.sheet-menu", { "aria-label": "More screens" }, others.map((s) => {
      const a = link(s);
      a.addEventListener("click", () => sheet.close());
      return a;
    })), [densitySwitch(), shell.can("openSettings") && button("Settings of this app", () => shell.tell("openSettings"), { kind: "quiet" }), button("Sign out", leave, { kind: "quiet" })]);
  } }, "More");
  return [
    h("header.top", {}, h("a.mark.big", { href: "/", "aria-label": "On My Say-So, home" }, "On My ", h("span", {}, "Say-So")),
      h("nav.side", { "aria-label": "Screens" }, SCREENS.map(link)),
      h("div.top-end", {}, now.demo && h("p.demo", {}, h("b", {}, "Demo."), " A made-up household. Click everything."), densitySwitch(), button("Sign out", leave, { kind: "quiet" }))),
    h("nav.bar", { "aria-label": "Screens" }, SCREENS.filter((s) => s.main).map(link), more),
  ];
}

async function leave() {
  await door("sign-out");
  start();
}

// The line that says that a draft is not in use yet. One for all screens: it stays where it is when another screen comes, and is read out when
// it appears or says something else, not with every screen.
const APPLY = "sudo onmysayso-admin-apply";
const draftWords = h("b"), draftCommand = h("code");
const draftBanner = h("div.draft-banner", { hidden: true, "data-tone": "some" },
  h("p", { role: "status" }, draftWords, " To use it, run this on the machine: ", draftCommand));  // to be typed: no button copies it, see SECURITY.md

function frame(current) {
  const main = h("main", { id: "main" });
  app.replaceChildren(...menu(current), h("div.offline", { hidden: true, role: "alert" }, h("p", {}, h("b", {}, "SaySo cannot be reached."), " What you see may be old. It goes on by itself when the assistant is back."),
    button("Try again", () => show({ fresh: false }), { kind: "quiet" })), draftBanner, heard, shell.can("talk") ? h("button.talk", { type: "button", onclick: () => shell.tell("talk") }, "Talk") : "", main);
  return main;
}

function showDraftBanner(apply) {
  const cmd = apply?.command || APPLY;
  const words = cmd.includes("--refresh-page") ? ((apply?.message || "").includes("clock") ? "The stamp time does not match the clock." : "Changed outside this page.") : "Saved here, not in use yet.";
  if (draftWords.textContent !== words) draftWords.textContent = words;
  if (draftCommand.textContent !== cmd) draftCommand.textContent = cmd;
  const hidden = apply?.state !== "draft";
  if (draftBanner.hidden !== hidden) draftBanner.hidden = hidden;
}

/** What somebody typed and did not save comes along to the new drawing of a screen, and so does what they had opened. */
function bring(old, main) {
  const forms = [...main.querySelectorAll("form")];
  for (const f of old.forms) {
    const i = forms.findIndex((n) => asks(n) === asks(f));
    if (i >= 0) forms.splice(i, 1)[0].replaceWith(f);
  }
  for (const text of old.texts) {
    const same = main.querySelector(`textarea[data-key="${CSS.escape(text.dataset.key)}"]`);
    if (same && same.value !== text.value) Object.assign(same, { value: text.value }).dataset.dirty = "";
  }
  for (const d of main.querySelectorAll("details")) if (old.open.includes(d.dataset.key)) d.open = true;
}

const asks = (form) => [...form.querySelectorAll("label,legend,[type=submit]")].map((e) => e.textContent).join("|");

const kept = (main) => ({
  forms: [...main.querySelectorAll("form[data-dirty],form[data-sent]")],
  texts: [...main.querySelectorAll("textarea[data-dirty]")],
  open: [...main.querySelectorAll("details[open]")].map((d) => d.dataset.key),
});

const alike = (main, at) => [...main.querySelectorAll(at.tagName)].filter((e) => e.textContent === at.textContent);

/** Put the focus back to where it was before a screen was drawn again: the same thing, or what is chosen in its group, or the heading. */
function settle(before, main) {
  const { at, key, nth } = before;
  if (!at || document.activeElement === at) return;
  let same = main.contains(at) ? at : key ? main.querySelector(`[data-key="${CSS.escape(key)}"]`) : alike(main, at)[nth];
  if (same?.type === "radio" && !same.checked) same = [...main.querySelectorAll("input[type=radio]")].find((r) => r.name === same.name && r.checked) || same;
  if (!same || same.disabled) same = document.getElementById("title");
  same?.focus({ preventScroll: true });
}

/** Show the screen of the address. `fresh`: another screen than before; otherwise the same one with new data. `again`: draw it even if the
 * data is what it was. */
async function show({ fresh = false, again = false } = {}) {
  const mine = ++turn;
  redraw ||= again;
  const { first, rest } = where();
  const entry = SCREENS.find((s) => s.path === first);
  if (!entry) return go("/", { replace: true });
  let main = document.getElementById("main");
  const path = location.pathname;
  if (fresh || !main || now.path !== path) {
    fresh = true;
    tell = false;
    heard.textContent = "";
    main = frame(first);
    main.append(h("p.loading", {}, "One moment."));
    window.scrollTo(0, 0);
    shell.tell("went", path);
  }
  let data;
  try {
    data = await entry.screen.load(rest);
  } catch (error) {
    if (mine !== turn) return;
    if (error.code === "offline" && redraw && now.path === path) data = JSON.parse(now.data); // the last that was heard is still truer than a choice nobody made
    else if (error.code === "offline" && !fresh) return;
    else {
      if (["sign_in", "wrong_csrf", "set_up_first"].includes(error.code)) return;
      now.path = null;
      main.replaceChildren(h("div.empty", {}, h("h1.big", { id: "title", tabindex: "-1" }, error.code === "offline" ? "SaySo cannot be reached." : "That did not work."),
        h("p", {}, error.code === "offline" ? "Is the computer it runs on switched on, and are you at home or connected to it?" : `${error.message} ${error.hint || ""}`),
        h("div.actions", {}, button("Try again", () => show({ fresh: true })), error.code === "broken_settings" && first !== "settings" && h("a.btn.quiet", { href: "/settings" }, "Open Settings"))));
      return;
    }
  }
  if (mine !== turn) return;
  if (first === "settings" && data?.show?.apply) showDraftBanner(data.show.apply);
  else if (now.signedIn) read("settings.show").then((s) => showDraftBanner(s?.apply)).catch(() => {});
  const text = JSON.stringify(data);
  if (!fresh && !redraw && text === now.data && path === now.path) return;
  if (!fresh && !redraw && busy(main)) return; // somebody is typing: it shows with the next change
  const at = main.contains(document.activeElement) ? document.activeElement : null;
  const before = { at, key: at?.dataset.key, nth: at && alike(main, at).indexOf(at) };
  redraw = false;
  const old = !fresh && kept(main);
  const view = entry.screen.view(data, { rest, go, narrow, reload: () => show() });
  main.replaceChildren(...[view].flat(Infinity).filter(Boolean));
  if (old) bring(old, main);
  const heading = main.querySelector("h1")?.textContent;
  document.title = `${entry.name}${heading && heading !== entry.name ? `: ${heading}` : ""} · On My Say-So`; // the word of the menu first
  if (tell) heard.textContent = entry.screen.heard(data);
  tell = false;
  now = { ...now, path, data: text };
  if (fresh && now.moved) document.getElementById("title")?.focus({ preventScroll: true });
  else settle(before, main);
  now.moved = true;
}

function busy(main) {
  const at = document.activeElement;
  return document.querySelector("dialog[open]") || main.querySelector("[data-dirty]") || (main.contains(at) && /^(TEXTAREA|SELECT)$|^INPUT$/.test(at.tagName) && at.type !== "radio");
}

/** `came`: somebody just came through the entrance, and what they pressed is gone: the focus goes to the first screen's heading. */
async function start({ came = false } = {}) {
  now.stop?.();
  now.stop = null;
  for (const open of document.querySelectorAll("dialog[open]")) open.close(); // nothing of the inside stays over the entrance
  let state;
  try {
    state = await session();
  } catch {
    app.replaceChildren(h("main.entrance", { id: "main", "data-tone": "no" }, h("p.mark.big", {}, "On My ", h("span", {}, "Say-So")), h("div", {}, h("h1.big", {}, "SaySo cannot be reached."), h("p.lead", {}, "Is the computer it runs on switched on, and are you at home or connected to it?"), h("div.actions", {}, button("Try again", start))), h("p", {})));
    return;
  }
  now.demo = state.demo;
  now.signedIn = state.signed_in;
  if (where().first === "pair") return pair.enter(app);
  if (!state.signed_in) return entrance.enter(app, state, () => start({ came: true }));
  now.path = null;
  now.moved = came;
  let waiting = 0;
  now.stop = listen({
    change: (made) => {
      if (made.by && !made.by.startsWith("you")) toast(`${made.by}: ${made.title}.`);
      show();
    },
    apply: () => show({ again: true }),
    beat: () => {
      const entry = SCREENS.find((s) => s.path === where().first);
      if (entry?.screen.live && document.visibilityState === "visible" && Date.now() - waiting > 2500) {
        waiting = Date.now();
        show();
      }
    },
    bye: start,
  });
  await show({ fresh: true });
}

onChanged(() => now.signedIn && show({ again: true }));
document.addEventListener("saved", (event) => { if (now.signedIn && document.getElementById("main")?.contains(event.target)) show({ again: true }); });
onTrouble({
  offline: (is) => { const el = document.querySelector(".offline"); if (el) el.hidden = !is; },
  back: () => { if (now.signedIn) show({ again: true }); },
  signedOut: () => { if (now.signedIn) { now.signedIn = false; start(); } },
});
prepare(go);
useDensity();
// Safari does not put the focus on what is pressed, and a sheet would not know where to give it back.
document.addEventListener("click", (event) => {
  const pressed = event.target.closest("button,a[href],input,summary");
  if (pressed && !pressed.contains(document.activeElement)) pressed.focus({ preventScroll: true });
}, true);
document.addEventListener("click", (event) => {
  const a = event.target.closest("a[href^='/']");
  if (!a || a.target || a.hasAttribute("download") || event.metaKey || event.ctrlKey || event.shiftKey || a.getAttribute("href").startsWith("/api/")) return;
  event.preventDefault();
  go(a.getAttribute("href"));
});
document.addEventListener("input", (event) => event.target.closest("form")?.setAttribute("data-dirty", ""));
window.addEventListener("popstate", () => (now.signedIn && where().first !== "pair" ? show({ fresh: true }) : start()));
document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible" && now.signedIn) show(); });
if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch((error) => console.warn("the page is not kept for offline:", error.message));
start();
