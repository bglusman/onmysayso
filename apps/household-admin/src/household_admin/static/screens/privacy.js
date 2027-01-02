// Privacy: where words and sounds go, what is kept, and how to get rid of it.

import { read } from "../api.js";
import { change } from "../change.js";
import { button, chip, field, form, goto, h, input, part, row, size, stage, toggle } from "../ui.js";

export async function load() {
  return read("privacy.show");
}

export function view(data) {
  const days = input({ type: "number", min: "1", max: "365", value: data.record.days, inputmode: "numeric" });
  const inside = data.ways.filter((w) => !w.outside);
  const outside = data.ways.filter((w) => w.outside);
  const ways = (all) => h("ul.ways", {}, all.map((w) => h("li", {}, h("b", {}, w.what), h("span.arrow", { "aria-hidden": "true" }, "→"), h("span", {}, h("span.sr", {}, "goes to "), w.to), h("small", {}, w.why))));
  return [
    stage("hush", data.all_at_home ? "It stays at your place." : "Mostly at your place.", h("p.lead", {}, data.sound_at_home === false ? "The sound of voices leaves your home to become words: your settings name a speech server outside. Where words and sound go is your choice." : "Your voice becomes words on your own network. The sound goes no further. Where the words go is your choice.")),
    h("div.split", {}, h("section", { "data-tone": "yes" }, h("h2.big", {}, "Stays at home"), inside.length ? ways(inside) : h("p", {}, "Nothing yet.")), h("section", { "data-tone": "some" }, h("h2.big", {}, "Leaves the house"), outside.length ? ways(outside) : h("p", {}, "Nothing."), outside.length > 0 && goto("Choose other models", "/models", "on-colour"))),
    part("Who is answered by whom", { note: "Worked out by the assistant’s own rules, with your scripts." }, h("div.table-wrap", {}, h("table", {}, h("thead", {}, h("tr", {}, ["Who", "Answered by", "Is it kept?"].map((t) => h("th", { scope: "col" }, t)))), h("tbody", {}, data.who.map((w) => h("tr", {}, h("th", { scope: "row" }, w.who), h("td", { "data-label": "Answered by" }, h("span", {}, w.model, " "), chip(w.outside ? "some" : "yes", w.outside ? "Online" : "At home")), h("td", { "data-label": "Is it kept?" }, w.kept))))))),
    part("What is kept", {}, h("div.rows", {}, data.kept.map((k) => row([h("h3.big", {}, k.title), h("p.small", {}, k.bytes == null ? "Size not known" : size(k.bytes))], h("p", {}, k.says), k.can_delete ? button("Delete it all", () => change("privacy.delete_record", {}, { done: "Deleted." }), { kind: "danger", key: `delete ${k.id}`, about: k.title, disabled: !k.bytes }) : h("p.small", {}, k.why_not))))),
    part("The record of requests", { note: "What was said and answered, written down to find mistakes. Everybody who can be heard should know about it. “Off the record” is never in it." },
      toggle("Write down what is said and answered", data.record.on, (on) => change("privacy.set_record", { on }), { tone: "some", key: "record" }),
      data.record.on && toggle("Also guests and voices it does not know", data.record.everyone, (everyone) => change("privacy.set_record", { everyone }), { tone: "some", key: "everyone" }),
      data.record.on && form([field("Days it is kept", days)], () => change("privacy.set_record", { days: Number(days.value) }))),
    part("Recordings of sound", {}, h("ul.plain-list", {}, data.recording.map((r) => h("li", {}, chip(r.on ? "some" : "yes", r.on ? "Records" : "Does not record"), h("p", {}, r.name), goto("Open", `/rooms/${r.satellite}`, "quiet", r.name)))), h("p.small", {}, "Recording is switched on and off in the satellite’s own settings file, because everybody in the room has to agree first.")),
  ];
}
