// Activity: what was said, who said it, what came of it, and why.

import { read } from "../api.js";
import { change } from "../change.js";
import { ago, area, button, chip, clock, dialog, empty, field, form, goto, h, input, seconds, select, stage } from "../ui.js";

export const live = true;

const asked = () => Object.fromEntries(new URLSearchParams(location.search));

export async function load() {
  const { search, person, satellite, wrong } = asked();
  const [found, people, satellites] = await Promise.all([read("activity.list", { search, person, satellite, wrong, limit: 40 }), read("people.list"), read("satellites.list")]);
  return { ...found, people: people.people.map((p) => p.name), satellites: satellites.satellites.map((s) => [s.id, s.name]) };
}

function markWrong(r) {
  const note = area({ value: r.note?.text || "", maxlength: "500", placeholder: "It should have …" });
  const box = dialog("What went wrong?", [h("p", {}, "You said “", r.heard, "”."), form([field("What should have happened?", note, "The note stays in this house. It keeps what you type here, not what was said.")], async () => {
    box.close();
    await change("activity.mark_wrong", { request: r.id, note: note.value }, { ask: false, done: "Noted. Thank you." });
  }, "Keep the note")]);
  note.focus();
}

/** One request. `small`: on the home screen, without the reasons. */
export function request(r, { small = false } = {}) {
  if (r.private) {
    return h("li.request", { "data-private": true }, h("div.request-said", {}, h("p.when", {}, ago(r.at)), h("p.hushed", {}, chip("hush", "Private"), " Somebody said something in private. It is not shown.")));
  }
  const no = r.did === "Said no";
  return h("li.request", {}, h("div.request-said", {}, h("p.when", {}, h("b", {}, r.person || "Somebody it does not know"), h("span.sep", {}, ", "), `${r.place}, `, h("time", { title: clock(r.at) }, ago(r.at))),
    h("p.heard.big", {}, `“${r.heard}”`), r.reply ? h("p.bubble", {}, r.reply) : h("p.bubble.silent", {}, r.did === "Said nothing" ? "Nothing happens." : "It says nothing, and does it.")),
  !small && h("div.request-why", {}, chip(no ? "no" : r.did === "Said nothing" ? "hush" : r.did === "Asked back" ? "some" : "yes", r.did), h("p", {}, r.why), r.ms !== null && h("p.small", {}, `It took ${seconds(r.ms)}.`),
    r.note ? h("div.wrong-note", {}, h("p", {}, h("span.sign", { "aria-hidden": "true" }, "✕"), h("b", {}, "This was wrong. "), r.note.text), h("div.actions", {}, button("Change the note", () => markWrong(r), { kind: "quiet", key: `note ${r.id}` }),
      button("Take it off", () => change("activity.unmark", { request: r.id }, { ask: false }), { kind: "quiet", key: `unmark ${r.id}` })))
      : button("This was wrong", () => markWrong(r), { kind: "quiet", key: `wrong ${r.id}`, about: r.heard })));
}

export const heard = (data) => (data.requests.length === 1 ? "1 request shown." : data.requests.length ? `${data.requests.length} requests shown.` : "Nothing found.");

export function view(data, { narrow: to }) {
  const at = asked();
  const search = input({ type: "search", value: at.search || "", placeholder: "lights, Theo, pancakes …" });
  const who = select([["", "Everybody"], ...data.people.map((p) => [p, p])], at.person || "", { "data-key": "who" });
  const place = select([["", "Everywhere"], ...data.satellites], at.satellite || "", { "data-key": "where" });
  const look = (more = {}) => {
    const all = Object.entries({ search: search.value.trim(), person: who.value, satellite: place.value, wrong: at.wrong || "", ...more }).filter(([, v]) => v);
    search.form.removeAttribute("data-dirty"); // what is chosen is in the address now: the new form shows it
    to(`/activity${all.length ? `?${new URLSearchParams(all)}` : ""}`);
  };
  who.onchange = () => look();
  place.onchange = () => look();
  const narrowed = Object.values(at).some(Boolean);
  return [
    stage("plain", "Who said what.", h("p.lead", {}, "And what came of it. Private and off the record stays that way: you see that something was said, and no more.")),
    h("form.filter", { role: "search", onsubmit: (e) => { e.preventDefault(); look(); } }, field("Search", search), field("Who", who), field("Where", place),
      h("div.actions", {}, button("Search", null, { type: "submit" }), h("button.btn.quiet", { type: "button", "aria-pressed": String(Boolean(at.wrong)), "data-key": "only wrong", onclick: () => look({ wrong: at.wrong ? "" : "true" }) }, at.wrong ? "✓ Only what went wrong" : "Only what went wrong"),
        narrowed && goto("Show everything", "/activity"))),
    data.says && h("p.note.boxed", {}, data.says, " ", h("a", { href: "/privacy" }, "Open Privacy")),
    data.requests.length ? h("ol.requests.full", {}, data.requests.map((r) => request(r))) : empty("Nothing here.", narrowed ? "Nobody said anything like that lately." : data.says ? "What was asked is not shown here." : "Nobody has asked for anything yet."),
    data.more && h("p.note", {}, "Only the latest are shown. Search to find older ones."),
  ];
}
