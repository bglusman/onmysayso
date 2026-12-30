// Skills: what it can do, what to say, who may, and what leaves the house.

import { read } from "../api.js";
import { change } from "../change.js";
import { button, chip, field, form, h, input, part, row, select, stage, toggle } from "../ui.js";

const PROOF = { home: ["yes", "Works in a home"], tested: ["some", "Tested only"], planned: ["none", "Planned"] };
const SERVICE = { music_assistant: "Music Assistant", plex: "Plex", spotify: "Spotify", none: "None" };

export async function load() {
  return read("skills.list");
}

export function view(data, { rest: [open] }) {
  const there = data.skills.filter((s) => s.proof !== "planned");
  const on = there.filter((s) => s.on).length;
  const out = [
    stage("plain", `It can do ${on} things.`, h("p.lead", {}, "You need not learn commands. These are only examples; say it your way.")),
    h("div.rows.skills", {}, there.map((s) => skill(s, open === s.name, data))),
    h("div.pack", {}, part("When two fit", { note: "“Play Thriller” can be a song and a book. If you say which, that decides. If you are in the middle of one, that goes on. Else this order counts." }, data.overlaps.length ? data.overlaps.map(order) : h("p", {}, "No two skills want the same sentence today, so there is nothing to put in order.")),
    part("Words of your own", { note: "Teach it what you call things." }, data.words.length > 0 && h("ul.plain-list", {}, data.words.map((w) => h("li", {}, h("p", {}, h("b", {}, `“${w.word}”`), ` means ${w.skill.replaceAll("_", " ")}`), button("Forget it", () => change("skills.set_word", { word: w.word }), { kind: "quiet", key: `word ${w.word}`, label: `Forget the word ${w.word}` })))), word(data)),
    part("Not yet", { note: "Agreed, and not built. Listed so that you know it is not your fault when it says no." }, h("ul.planned", {}, data.skills.filter((s) => s.proof === "planned").map((s) => h("li", {}, h("b", {}, s.title), h("span", {}, s.what)))))),
  ];
  return out;
}

function skill(s, open, data) {
  const yes = s.who.filter((w) => w.may).map((w) => w.name);
  const no = s.who.filter((w) => !w.may).map((w) => w.name);
  return row([h("h2.big", {}, s.title), h("p.chips", {}, s.origin !== "built in" && chip("hush", "Add-on"), chip(...PROOF[s.proof]), s.leaves_house ? chip("some", "Goes online") : chip("hush", "Stays at home"))],
    h("p", {}, s.what), s.examples.length > 0 && h("ul.examples", {}, s.examples.map((e) => h("li", {}, `“${e}”`))),
    !s.can_switch ? h("p.small.always", {}, s.origin === "built in" ? "Always there." : s.why_not) : toggle(s.on ? "Switched on" : "Switched off", s.on, (value) => change("skills.switch", { skill: s.name, on: value }), { disabled: Boolean(s.needs && !s.on && !Object.keys(data.music.speakers).length), key: `skill ${s.name}` }),
    h("details", { open }, h("summary", {}, "Who may, what leaves the house"), h("div.more", {}, s.who.length > 0 && [h("p", {}, chip("yes", "May"), " ", yes.join(", ") || "nobody"), no.length > 0 && h("p", {}, chip("no", "May not"), " ", no.join(", "))],
      h("p", {}, h("b", {}, "Leaves the house: "), s.leaves_house || "nothing."), s.note && h("p", {}, s.note), s.who.length > 0 && h("p", {}, h("a", { href: "/people" }, "Change who may do what")))),
    s.name === "music" && music(data.music, open));
}

function music(m, open) {
  const service = select(["music_assistant", "plex", "none"].map((v) => [v, SERVICE[v]]), ["music_assistant", "plex"].includes(m.service) ? m.service : "none");
  const loudest = input({ type: "number", min: "1", max: "100", value: m.loudest, inputmode: "numeric" });
  const usual = select(Object.keys(m.speakers).map((r) => [r, r]), m.usual_room);
  const rows = h("div.pairs", {});
  const line = (room = "", player = "") => rows.append(h("div.pair", {}, input({ value: room, placeholder: "kitchen", "aria-label": "Room" }), input({ value: player, placeholder: "media_player.kitchen", "aria-label": "Speaker in Home Assistant", autocapitalize: "none" })));
  for (const [r, p] of Object.entries(m.speakers)) line(r, p);
  line();
  return h("details", { open }, h("summary", {}, "Set up music"), form([h("div.fields", {}, field("Service", service), Object.keys(m.speakers).length > 0 && field("Usual room", usual), field("Loudest, in percent", loudest, "Nobody can ask for more.")),
    h("div.field", {}, h("span.label", {}, "Which speaker is in which room"), rows, h("p.small", {}, "The name of a speaker is its id in Home Assistant. Leave a line empty to drop it."))], async () => {
    const speakers = Object.fromEntries([...rows.children].map((p) => [...p.children].map((i) => i.value.trim())).filter(([r, p]) => r && p));
    await change("skills.set_music", { service: service.value, speakers, loudest: Number(loudest.value), ...(usual.value ? { usual_room: usual.value } : {}) });
  }));
}

function order(o) {
  const names = o.skills.map((s) => s.name);
  const move = (i, by) => {
    const next = [...names];
    [next[i], next[i + by]] = [next[i + by], next[i]];
    return change("skills.set_order", { order: next });
  };
  return h("div.order", {}, h("p", {}, `They all could take “${o.example.replace("{title}", "The Old Lighthouse")}”:`), h("ol", {}, o.skills.map((s, i) => h("li", {}, h("span.big", {}, i + 1), h("b", {}, s.title), h("span.move", {},
    button("↑", () => move(i, -1), { kind: "quiet", disabled: i === 0, label: `${s.title}: earlier`, key: `up ${s.name}` }), button("↓", () => move(i, 1), { kind: "quiet", disabled: i === names.length - 1, label: `${s.title}: later`, key: `down ${s.name}` }))))),
  o.made_up && h("p.small", {}, "These three are made up for the demo. The skills of today do not overlap."));
}

function word(data) {
  const said = input({ maxlength: "60", placeholder: "bedtime book" });
  const names = [...new Set([...data.overlaps.flatMap((o) => o.skills.map((s) => s.name)), "timer_set", "lights"])];
  const what = select(names.map((n) => [n, n.replaceAll("_", " ")]), names[0]);
  return form([h("div.fields", {}, field("When you say", said), field("it means", what))], async () => { await change("skills.set_word", { word: said.value, skill: what.value }); }, "Teach it");
}

