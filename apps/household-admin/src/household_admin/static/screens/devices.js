// Home devices: what the assistant may use, by room.

import { read } from "../api.js";
import { change } from "../change.js";
import { button, chip, empty, h, part, stage, toast, toggle } from "../ui.js";

const KIND = { light: "Light", climate: "Heating", switch: "Switch", media_player: "Speaker or screen", cover: "Blind or door", sensor: "Sensor", lock: "Lock", alarm_control_panel: "Alarm", camera: "Camera", scene: "Scene", fan: "Fan", person: "Person", device_tracker: "Whereabouts" };

export async function load() {
  return read("devices.list");
}

export function view(data) {
  const rooms = Object.groupBy ? Object.groupBy(data.devices, (d) => d.room || "Somewhere") : data.devices.reduce((all, d) => { (all[d.room || "Somewhere"] ||= []).push(d); return all; }, {});
  const look = async () => {
    try { await read("devices.look"); window.SaySoPage.go("/devices"); } catch (error) { toast(`${error.message} ${error.hint}`, { bad: true }); }
  };
  const off = !data.skill_on;
  return [
    stage(off ? "some" : "plain", off ? "It leaves your devices alone." : "What it may touch.", h("p.lead", {}, off ? "Lights and devices are switched off as a skill. Switch it on under Skills." : "Home Assistant says which devices there are. Here you see what the assistant makes of them."),
      data.practice && h("p", {}, chip("some", "Practice mode"), " Nothing is really switched."), h("div.actions", {}, off && h("a.btn.on-colour", { href: "/skills/home" }, "Open Skills"), button("Ask Home Assistant again", look, { kind: off ? "on-colour" : "quiet", key: "look" }))),
    data.can_hide && h("p.note.boxed", {}, data.can_hide),
    data.devices.length ? h("div.pack", {}, Object.entries(rooms).sort(([a], [b]) => a.localeCompare(b)).map(([room, all]) => part(room, {}, h("ul.devices", {}, all.map((d) => h("li", {}, h("div", {}, h("b", {}, d.name), h("small", {}, KIND[d.kind] || d.kind)), d.sensitive && h("p", {}, chip("some", d.offered ? "Needs a right" : "Never offered"), h("small", {}, d.note)),
      d.offered && !data.can_hide ? toggle("Offered", d.shown, (shown) => change("devices.show", { entity: d.entity, shown }, { ask: false, done: shown ? `${d.name} is offered.` : `${d.name} is hidden.` }), { key: `device ${d.entity}`, about: [d.name, d.room].filter(Boolean).join(", ") }) : !d.sensitive && chip(d.offered ? "yes" : "none", d.offered ? "Offered" : "Not offered")))))))
      : empty("No devices known yet.", data.says || "Ask Home Assistant which there are. It only reads their names.", button("Ask it", look)),
  ];
}
