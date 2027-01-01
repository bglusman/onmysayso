// Home: is everything well, what goes on, and what needs somebody.

import { read } from "../api.js";
import { ago, chip, goto, h, part, stage, tone } from "../ui.js";
import { request } from "./activity.js";

export const live = true;

export async function load() {
  const all = await read("overview.show");
  const lately = await read("activity.list", { limit: 4 }).catch((error) => { if (error.code === "broken_settings") return { requests: [], says: error.message }; throw error; });
  return { ...all, lately };
}

const WORDS = { ready: "Ready", listening: "Listening", speaking: "Speaking", playing: "Playing", away: "Away", muted: "Muted", new: "New", unknown: "Not known" };
const LOOK = { ready: "yes", listening: "yes", speaking: "yes", playing: "yes", away: "no", muted: "hush", new: "some", unknown: "none" };
export const stateChip = (s) => chip(LOOK[s.state] || "none", WORDS[s.state] || s.state);

export function view(data) {
  const urgent = data.todo.filter((t) => t.weight !== "info");
  const calm = data.todo.filter((t) => t.weight === "info");
  return [
    stage(tone(data.state), data.headline, urgent.length ? h("ul.todos", {}, urgent.map((t) => h("li", {}, h("p", {}, h("b", {}, t.what), " ", t.next), goto("Have a look", t.go, "on-colour", t.what))))
      : h("p.lead", {}, "Everything answers, and nothing waits for you.")),
    part("In the rooms", { side: goto("All rooms", "/rooms") }, h("ul.rooms", {}, data.satellites.map((s) => h("li", {}, h("a.room", { href: `/rooms/${s.id}`, "data-state": s.state, "data-key": `room ${s.id}` },
      h("b.big", {}, s.name), stateChip(s), h("span.room-says", {}, s.playing || s.says), h("small", {}, s.state === "unknown" ? (s.last_seen ? `Last heard ${ago(s.last_seen)}` : "Not heard yet") : s.state === "away" ? `Last seen ${ago(s.last_seen)}` : "")))))),
    h("div.columns", {}, h("div", {}, part("Lately", { side: goto("All activity", "/activity") }, data.lately.requests.length ? h("ol.requests", {}, data.lately.requests.map((r) => request(r, { small: true }))) : h("p.note", {}, data.lately.says || "Nobody has asked for anything yet.")),
    calm.length > 0 && part("Good to know", {}, h("ul.plain-list", {}, calm.map((t) => h("li", {}, chip("hush", "Note"), h("p", {}, h("b", {}, t.what), " ", t.next), goto("Change it", t.go, "quiet", t.what)))))),
    part("What it runs on", { side: goto("Models and services", "/models") }, h("ul.services", {}, data.services.map((s) => h("li", {}, h("b", {}, s.title), chip(tone(s.state), s.state === "ok" ? "Works" : s.state === "warn" ? "So-so" : s.state === "bad" ? "Broken" : "Not known"), h("span", {}, s.says)))))),
  ];
}
