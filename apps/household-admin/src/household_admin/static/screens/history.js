// History: every change, who made it, and the way back.

import { read } from "../api.js";
import { change } from "../change.js";
import { ago, button, chip, clock, empty, h, stage } from "../ui.js";

export async function load() {
  return read("history.list");
}

export function view(data) {
  return [
    stage("plain", "What changed.", h("p.lead", {}, "Every change of the settings, by whom, and the way back. Keys are never in here.")),
    data.changes.length ? h("ol.changes-list", {}, data.changes.map((c) => h("li", { "data-gone": Boolean(c.undone_by) }, h("div", {}, h("p.when", {}, h("time", { title: clock(c.at) }, ago(c.at)), `, by ${c.by}`), h("h2.big", {}, c.title),
      c.undone_by && chip("none", "Undone"), c.widens.length > 0 && h("p", {}, chip("some", "Let more happen"), " ", c.widens.join(" "))),
    h("div", {}, c.changes.length > 0 && h("details", {}, h("summary", {}, c.changes.length === 1 ? "What exactly" : `What exactly (${c.changes.length})`), h("ul.changes", {}, c.changes.map((l) => h("li", {}, h("span.change-what", {}, l.what),
      h("span.change-from", {}, h("del", {}, l.before || "nothing"), h("span", { "aria-hidden": "true" }, " → "), h("span.sr", {}, "becomes "), h("ins", {}, l.after || "nothing")), h("code", {}, l.setting))))),
    c.can_undo && button("Undo this change", () => change("history.undo", { id: c.id }), { kind: "quiet", key: `undo ${c.id}`, label: `Undo: ${c.title}` })))))
      : empty("Nothing yet.", "Whatever you change shows up here, with a way back."),
  ];
}
