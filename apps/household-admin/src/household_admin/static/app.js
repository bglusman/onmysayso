// The frame of the page: which screen is shown, the menu, and what happens when something changes elsewhere.

import { door, listen, onTrouble, session } from "./api.js";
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

function where() {
  const [first = "", ...rest] = location.pathname.split("/").filter(Boolean).map(decodeURIComponent);
  return { first, rest };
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
    })), [densitySwitch(), shell.can("openSettings") && button("Settings of this app", () => shell.tell("openSettings"), { kind: "quiet" }), button("Sign out", leave, { kind: "quiet" }), button("Close", () => sheet.close(), { kind: "quiet" })]);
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

function frame(current) {
  const main = h("main", { id: "main" });
  app.replaceChildren(...menu(current), h("div.offline", { hidden: true, role: "alert" }, h("p", {}, h("b", {}, "SaySo cannot be reached."), " What you see may be old. It goes on by itself when the assistant is back."),
    button("Try again", () => show({ fresh: false }), { kind: "quiet" })), shell.can("talk") ? h("button.talk", { type: "button", onclick: () => shell.tell("talk") }, "Talk") : "", main);
  return main;
}

/** Show the screen of the address. `fresh`: another screen than before; otherwise the same one with new data. */
async function show({ fresh = false } = {}) {
  const mine = ++turn;
  const { first, rest } = where();
  const entry = SCREENS.find((s) => s.path === first);
  if (!entry) return go("/", { replace: true });
  let main = document.getElementById("main");
  const path = location.pathname;
  if (fresh || !main || now.path !== path) {
    fresh = true;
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
    if (error.code === "offline" && !fresh) return;
    if (["sign_in", "wrong_csrf", "set_up_first"].includes(error.code)) return;
    now.path = null;
    main.replaceChildren(h("div.empty", {}, h("h1.big", { id: "title", tabindex: "-1" }, error.code === "offline" ? "SaySo cannot be reached." : "That did not work."),
      h("p", {}, error.code === "offline" ? "Is the computer it runs on switched on, and are you at home or connected to it?" : `${error.message} ${error.hint || ""}`),
      h("div.actions", {}, button("Try again", () => show({ fresh: true })), error.code === "broken_settings" && first !== "settings" && h("a.btn.quiet", { href: "/settings" }, "Open Settings"))));
    return;
  }
  if (mine !== turn) return;
  const text = JSON.stringify(data);
  if (!fresh && text === now.data && path === now.path) return;
  if (!fresh && busy(main)) return; // somebody is typing: it shows with the next change
  const key = document.activeElement?.dataset?.key;
  const view = entry.screen.view(data, { rest, go, reload: () => show() });
  main.replaceChildren(...[view].flat(Infinity).filter(Boolean));
  document.title = `${main.querySelector("h1")?.textContent || entry.name} · On My Say-So`;
  now = { ...now, path, data: text };
  if (fresh && now.moved) document.getElementById("title")?.focus({ preventScroll: true });
  else if (key) main.querySelector(`[data-key="${CSS.escape(key)}"]`)?.focus({ preventScroll: true });
  now.moved = true;
}

function busy(main) {
  const at = document.activeElement;
  return document.querySelector("dialog[open]") || main.querySelector("[data-dirty]") || (main.contains(at) && /^(TEXTAREA|SELECT)$|^INPUT$/.test(at.tagName) && at.type !== "radio");
}

async function start() {
  now.stop?.();
  now.stop = null;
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
  if (!state.signed_in) return entrance.enter(app, state, start);
  now.path = null;
  now.moved = false;
  let waiting = 0;
  now.stop = listen({
    change: (made) => {
      if (made.by && !made.by.startsWith("you")) toast(`${made.by}: ${made.title}.`);
      show();
    },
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

onChanged(() => show());
onTrouble({
  offline: (is) => { const el = document.querySelector(".offline"); if (el) el.hidden = !is; },
  signedOut: () => { if (now.signedIn) { now.signedIn = false; start(); } },
});
prepare(go);
useDensity();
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
