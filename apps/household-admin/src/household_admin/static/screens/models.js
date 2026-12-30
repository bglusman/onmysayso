// Models and services: what does the thinking, the hearing and the speaking.

import { read } from "../api.js";
import { change } from "../change.js";
import { button, chip, dialog, field, form, h, input, list, part, pick, row, seconds, select, stage, toast, toggle, tone } from "../ui.js";

const STATE = { ok: "Works", warn: "So-so", bad: "Broken", off: "Off", unknown: "Not checked" };
const OPENS = { chat: "the chat model", second: "the second chat model", decision: "the decision model", home: "Home Assistant", books: "the audiobook server", music: "the music service", addon: "an add-on" };
const KEY = { set: ["yes", "Key is set"], not_seen: ["some", "Key not seen here"] };

export async function load() {
  return read("models.list");
}

export function view(data) {
  const broken = data.slots.filter((s) => s.state === "bad");
  return [
    stage(broken.length ? "some" : "plain", broken.length ? "Somebody does not answer." : "What does the thinking.", h("p.lead", {}, "A large model that talks, a small one that decides quickly, and servers that hear and speak. Each can be at home or online.")),
    h("div.rows", {}, data.slots.map((s) => slot(s, data))),
    part("Keys", { note: "A key opens one service, like a password, and only goes there. When you move a service, you are asked whether its key may go to the new address. A key is never shown again, to nobody." }, h("ul.plain-list", {}, data.keys.map((k) => h("li", {}, chip(...(KEY[k.set] || ["none", "Not set"])), h("p", {}, h("code", {}, k.name), k.service ? ` for ${OPENS[k.service]}` : k.for.length ? ` for ${k.for.join(", ").toLowerCase()}` : "",
      k.unconfirmed?.length > 0 && h("small", {}, ` The settings send it to ${list(k.unconfirmed)}, and you never agreed to that here. This page does not use it until you do.`)),
      h("span.actions", {}, k.unconfirmed?.length > 0 && button("It may go there", () => change("models.confirm_key", { name: k.name }), { key: `confirm ${k.name}`, label: `Let the key ${k.name} go to ${list(k.unconfirmed)}` }), button(k.set === "set" ? "Replace" : "Set", () => setKey(k), { kind: "quiet", key: `key ${k.name}`, label: `Set the key ${k.name}` }), k.set === "set" && button("Take away", () => change("models.remove_key", { name: k.name }), { kind: "danger", key: `drop ${k.name}`, label: `Take the key ${k.name} away` }))))),
    button("Add another key", () => setKey({ name: "", service: "" }), { kind: "quiet", key: "new key" })),
  ];
}

function setKey({ name, service }) {
  const which = input({ value: name, placeholder: "MY_SERVICE_KEY", autocapitalize: "characters", readonly: Boolean(name) });
  const value = input({ type: "password", autocomplete: "off" });
  const opens = select([["", "Choose"], ...Object.entries(OPENS)], service || "");
  const box = dialog(name ? "Set a key" : "A new key", form([field("Its name", which, "Capital letters, digits and _."), service === "" && field("What does it open?", opens, "It is sent there, and nowhere else."), field("The key", value, "Paste it. It is stored on the computer of the assistant, readable by its owner only.")], async () => {
    const args = { name: which.value.trim(), value: value.value.trim(), ...(service === "" && opens.value ? { service: opens.value } : {}) };
    value.value = "";
    box.close();
    await change("models.set_key", args, { ask: false, done: "The key is set. It counts after a restart of the assistant." });
  }, "Store it"));
  (name ? value : which).focus();
}

async function test(s) {
  const got = await read("models.test", { slot: s.id }).catch((error) => ({ ok: false, says: error.message, ms: 0 }));
  toast(`${s.title}: ${got.says}${got.ok ? ` (${seconds(got.ms)})` : ""}`, { bad: !got.ok });
}

function slot(s, data) {
  return row([h("h2.big", {}, s.title), h("p.chips", {}, chip(tone(s.state), STATE[s.state]), s.on && chip(s.outside ? "some" : "yes", s.outside ? "Online" : "At home"))],
    h("p", {}, s.what), s.on && h("p", {}, s.model && [h("b", {}, s.model), " at "], h("code", {}, s.address || "nowhere yet")), h("p.small", {}, s.says, " ", s.next),
    h("div.actions", {}, s.on && button("Try it", () => test(s), { kind: "quiet", key: `test ${s.id}`, label: `Try ${s.title}` }), button("Change", () => edit(s, data), { kind: "quiet", key: `edit ${s.id}`, label: `Change ${s.title}` })));
}

function edit(s, data) {
  const address = input({ type: "url", value: s.id === "decision" && s.outside ? "" : s.address, placeholder: "http://model-server.example:8000/v1" });
  const model = input({ value: s.id === "decision" && s.outside ? "" : s.model, placeholder: "qwen3.5-9b" });
  const key = select([["", "No key"], ...data.keys.filter((k) => !k.service || k.service === s.id || k.name === s.key_name).map((k) => [k.name, k.name])], s.key_name);
  const where = () => h("div.fields", {}, field("Address", address, "The part before /chat/completions."), field("Name of the model", model), field("Its key", key, "Store the key itself under Keys first."));
  const send = (name, args) => async () => { box.close(); await change(name, args()); };
  let content;
  let box = null;
  if (s.id === "chat") content = form([h("p", {}, "It answers everybody, children and guests included. If it is online, so are their words."), where()], send("models.set_chat", () => ({ address: address.value, model: model.value, key_name: key.value })), "Look at the change");
  else if (s.id === "second") {
    content = [form([h("p", {}, "It answers known adults in ordinary conversations. Private things, children and guests stay with the first one."), where()], send("models.set_second", () => ({ on: true, address: address.value, model: model.value, key_name: key.value })), "Look at the change"),
      s.on && button("Switch it off", send("models.set_second", () => ({ on: false })), { kind: "quiet" })];
  } else if (s.id === "decision") {
    let place = !s.on ? "off" : s.outside ? "online" : "home";
    const extra = h("div", {}, where());
    extra.hidden = place !== "home";
    content = form([pick("Where are quick decisions made?", "where", [["online", "Online", "What known adults say goes to opencode.ai. Quick, and needs a key."], ["home", "At home", "A small model on your network. Works for everybody."], ["off", "Nowhere", "The chat model does it all. Slower."]], place, (v) => { place = v; extra.hidden = v !== "home"; }), extra],
      send("models.set_decision", () => ({ where: place, ...(place === "home" ? { address: address.value, model: model.value, key_name: key.value } : {}) })), "Look at the change");
  } else if (s.id === "home") {
    content = [form([h("div.fields", {}, field("Address", address), field("Its key", key, "A long-lived access token from your profile in Home Assistant."))], send("models.set_home_assistant", () => ({ address: address.value, key_name: key.value })), "Look at the change"),
      toggle("Practice mode: nothing is really switched", data.practice, (practice) => send("models.set_home_assistant", () => ({ practice }))(), { tone: "some" })];
  } else {
    const which = select(data.speech.map((x) => [x.satellite, x.name]), data.speech[0]?.satellite);
    const at = input({ value: data.speech[0]?.[s.id] || "", placeholder: "speech-server.example:10300" });
    which.onchange = () => { at.value = data.speech.find((x) => x.satellite === which.value)?.[s.id] || ""; };
    content = data.speech.length ? form([h("p", {}, "Each satellite talks to its speech servers itself, so this is set for each of them."), h("div.fields", {}, field("Satellite", which), field("Server and port", at))], send("models.set_speech", () => ({ satellite: which.value, [s.id]: at.value })), "Look at the change")
      : h("p", {}, "There is no satellite with settings in this folder yet.");
  }
  box = dialog(s.title, content, null, { wide: true });
}
