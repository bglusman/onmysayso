// People: the same words get a different answer, depending on who asks. And one person: rights, manners, voice.

import { read } from "../api.js";
import { change } from "../change.js";
import { area, button, chip, field, form, goto, h, input, list, part, pick, row, rowTable, stage, toggle, upper } from "../ui.js";

const ROLE = { adult: "Adult", teen: "Teen", child: "Child", household: "Household", guest: "Guest", unknown: "Unknown" };
const ROLE_PICK = [["adult", "Adult", "Everything but the sensitive things, until you allow those."], ["teen", "Teen", "Lights, music, a memory of their own. No online models."], ["child", "Child", "Asks things and sets timers. Nothing leaves the house by web search."]];
let asked = 0;

export async function load([name]) {
  const all = await read("people.list");
  if (name === "new") return { ...all, satellites: (await read("satellites.list")).satellites.filter((s) => s.kind !== "web").map((s) => ({ id: s.id, name: s.name })) };
  return name ? all : { ...all, ...(await read("people.compare")) };
}

export function view(data, { rest: [name], go }) {
  if (name === "new") return add(data, go);
  if (name) {
    const one = data.people.find((p) => p.name === name);
    return one ? person(one, data.own_rule, go) : [stage("plain", "Nobody of that name."), h("div.actions.pad", {}, goto("Everybody", "/people"))];
  }
  return [
    saysWho(data.asks),
    data.own_rule && ownRule(),
    part("Who lives here", { side: goto("Add somebody", "/people/new") }, rowTable(["Name", "To know", "What they may do", ""], data.people.map((p) => row([h("h3.big", {}, h("a", { href: `/people/${encodeURIComponent(p.name)}`, "data-key": `open ${p.name}` }, p.name)), h("p.small", {}, p.roles.map((r) => ROLE[r]).join(" or "))],
      h("p", {}, `May ${list(p.rights.filter((r) => r.allowed && !r.sensitive).slice(0, 4).map((r) => r.words))}${p.rights.filter((r) => r.allowed && !r.sensitive).length > 4 ? ", and more" : ""}.`),
      h("p.chips", {}, sensitive(p), depends(p.rights.filter((r) => r.answer === "depends").map((r) => r.words)), p.voice === "saved" ? chip("yes", "Voice saved") : p.voice === "not_saved" ? chip("some", p.to_meet ? "Not introduced yet" : "Voice not saved") : null, p.ask_first && chip("hush", "Asked first")),
      goto("Change", `/people/${encodeURIComponent(p.name)}`, "quiet", p.name))))),
    part("Everybody else", { note: "Guests, and voices it does not know. They may ask things and set timers. More only where you say so." }, rowTable(["Where", "", "What they may do", ""], data.unknown.map((u) => row([h("h3", {}, u.name)], h("p", {}, u.rights && data.own_rule ? `May ${list(u.rights) || "do nothing"}.` : u.may === "restricted" ? "As little as possible." : `As much as ${u.may === "adult" ? "an adult" : "a teen"}.`, " ", depends(u.depends || []), " ", h("a", { href: `/rooms/${u.satellite}`, "aria-label": `Change it there: ${u.name}` }, "Change it there")))))),
    data.pending_clear && data.pending_clear.length > 0 && part("Still to clear", { note: "Voice prints below have been deleted. Only the account name is kept beside the voice file until the core clears the rest (forgotten memories are hidden from use, not erased from the memory file)." }, rowTable(["Account", "Where", "Status"], data.pending_clear.map((item) => row([h("code", {}, item.account)], h("p", {}, item.satellite), h("p", {}, chip(item.reason === "unsupported_store" ? "no" : "some", item.reason === "unsupported_store" ? "Store cannot clear" : "Waiting"), " ", item.says))))),
  ];
}

const ownRule = () => part("Your script decides", { side: goto("Try it out", "/behaviour/turn_access") }, h("p.note", {}, "A script of yours has the last word on who may do what. What you read here is what it answers in an ordinary moment; “depends” means that it answers otherwise in another."));

const rooms = (p) => p.where.length - (p.own_devices.length < p.where.length ? p.own_devices.length : 0);

const depends = (words) => words.length > 0 && chip("some", `Depends (your script): ${words.length > 2 ? `${words.length} things` : list(words)}`);

// A long row of warnings says less than one: more than two are counted.
function sensitive(p) {
  const all = p.rights.filter((r) => r.sensitive && r.allowed);
  const only = (r) => (r.where.length < rooms(p) ? ` (${list(r.where)})` : "");
  return all.length > 2 ? chip("some", `${all.length} sensitive things${only(all[0])}`) : all.map((r) => chip("some", `May ${r.words}${only(r)}`));
}

function saysWho(asks) {
  const answers = h("ul.answers", { "aria-live": "polite" });
  const said = h("p.said.big", {});
  const show = (i) => {
    asked = i;
    said.textContent = `“${asks[i].say}”`;
    answers.replaceChildren(...asks[i].answers.map((a) => h("li", { "data-tone": a.answer === "yes" ? "yes" : a.answer === "off" ? "none" : "no" }, h("b.big", {}, a.who), chip(a.answer === "yes" ? "yes" : a.answer === "off" ? "none" : "no", a.answer === "yes" ? "Yes" : a.answer === "off" ? "Off" : "No"), h("span", {}, a.why))));
    for (const [n, b] of [...picks.querySelectorAll("button")].entries()) b.setAttribute("aria-pressed", String(n === i));
  };
  const picks = h("div.asks", { role: "group", "aria-label": "Choose a sentence" }, asks.map((a, i) => h("button", { type: "button", "data-key": `ask ${i}`, onclick: () => show(i) }, a.say)));
  show(Math.min(asked, asks.length - 1));
  return [stage("yes", "Says who?", h("p.lead", {}, "Same words, different answer. It depends on who is asking. Say this in a room at home:"), picks), h("div.says-who", {}, said, answers)];
}

function person(p, own, go) {
  if (p.voice_introduced) {
    const setKind = (role) => Promise.all(p.voices.map((v) => change("people.set_voice_kind", { satellite: v.satellite, voice: v.voice, role })));
    const allowedNow = p.rights.filter((r) => r.allowed || r.answer === "depends");
    return [
      stage("plain", p.name, h("p.lead", {}, `${p.roles.map((r) => ROLE[r]).join(" or ")} (introduced by voice). Speaks at ${list(p.where.map((w) => w.name))}.`), h("p.back", {}, h("a", { href: "/people" }, "← Everybody"))),
      own && ownRule(),
      h("div.pack", {},
        part("Counts as", { note: "Saved in the voice file right away. The satellite tells the core this role on the next turn; sensitive things stay off unless you add them under Add somebody." },
          p.most !== "adult" && h("p", {}, `Limited by the household setting “Most a voice-introduced person counts as”: ${ROLE[p.most]} at most.${p.limited_from ? ` The voice file says ${ROLE[p.limited_from]}; ${p.name} counts as ${ROLE[p.role]}.` : ""}`),
          pick("Saved voice role", "role", ROLE_PICK.slice(ROLE_PICK.findIndex(([v]) => v === p.most)), p.role, (role) => setKind(role))),
        part(`What ${p.name} may do`, { note: "Effective rights as evaluated by the core and your policy. Add them as a household person to grant more rights or set preferences." },
          h("p", {}, allowedNow.length ? allowedNow.map((r) => chip(r.answer === "depends" ? "some" : "yes", `${upper(r.words)}${r.answer === "depends" ? " (depends)" : ""}`)) : chip("no", "Restricted")),
          h("div.actions", {}, goto("Add somebody", "/people/new"))),
        part("Their voice", {}, h("ul.plain-list", {}, p.voices.map((v) => h("li", {}, chip("yes", "Saved"), h("p", {}, `at ${p.where.find((w) => w.satellite === v.satellite)?.name || v.satellite}`), button("Delete this voice", () => change("people.forget_voice", { satellite: v.satellite, voice: v.voice }), { kind: "danger", key: `voice ${v.satellite}`, about: `${p.name}, ${p.where.find((w) => w.satellite === v.satellite)?.name || v.satellite}` })))),
          h("p.small", {}, `Deleting this voice removes the voice print at this satellite right away. ${p.name}'s memories, marked moments, alarms, reminders, and open-connection histories stay on the core until cleared; only the account name is kept in the still-to-clear list beside the voice file so the assistant can retry (forgotten memories are hidden from use, not erased from the memory file).`))),
    ];
  }
  const set = (args) => change("people.change", { name: p.name, ...args });
  const right = (r) => toggle(upper(r.words), own ? r.setting : r.allowed, (allowed) => change("people.set_right", { name: p.name, right: r.right, allowed }), {
    disabled: !r.possible, tone: r.sensitive ? "some" : "yes", key: `right ${r.right}`,
    why: [own && (r.answer === "depends" ? "Depends on the moment: your script decides." : (r.answer === "yes") !== r.setting ? `Your script has the last word: ${r.answer === "yes" ? "yes" : "no"}.` : ""), r.note, r.allowed && r.where.length < rooms(p) ? `Now only at ${list(r.where)}.` : ""].filter(Boolean).join(" ") });
  const shown = p.rights.filter((r) => r.possible || r.allowed || r.answer === "depends");
  const never = p.rights.filter((r) => !shown.includes(r));
  const risky = shown.filter((r) => r.sensitive);
  const style = area({ value: p.style, maxlength: "1000", placeholder: "Short answers, please. No jokes before coffee." });
  const words = area({ rows: "3", value: (p.words || []).join("\n"), placeholder: "One word or phrase per line" });
  return [
    stage("plain", p.name, h("p.lead", {}, `${p.roles.map((r) => ROLE[r]).join(" or ")}. Speaks at ${list(p.where.map((w) => w.name))}.`), h("p.back", {}, h("a", { href: "/people" }, "← Everybody"))),
    own && ownRule(),
    h("div.pack", {}, part("Counts as", {}, pick("The most that is possible at all", "role", ROLE_PICK, p.role, (role) => set({ role }))),
    part(`What ${p.name} may do`, { note: p.own_devices.length && p.own_devices.length < p.where.length ? `In the rooms. On ${list(p.own_devices)}, which belongs to ${p.name}, it is everything ${p.role === "adult" ? "an adult" : `a ${p.role}`} may do.` : "" }, h("div.toggles", {}, shown.filter((r) => !r.sensitive).map(right)), never.length > 0 && h("p.note", {}, chip("no", "Never"), ` for a ${p.role}: ${list(never.map((r) => r.words))}.`)),
    risky.length > 0 && part("The sensitive things", { note: "Off until you switch them on, for one person at a time. Leave the front door out of it if you can." }, h("div.toggles", {}, risky.map(right))),
    part("How it talks to them", {}, form([field("In your own words", style, "This is sent to the chat model with every question, so keep secrets out of it.")], () => set({ style: style.value })),
      toggle("Asks what they think before it tells them", p.ask_first, (on) => set({ ask_first: on }), { key: "ask first", tone: "hush", why: "Good for homework. They can say “just tell me”." }),
      p.role === "child" && toggle("Remembers what they say, for them alone", p.remember, (on) => set({ remember: on }), { key: "remember" }),
      h("p.small", {}, "A greeting of their own is planned; the assistant cannot do that yet.")),
    p.voice_introduced ? null : part("Their own words (private)", { note: "One word or phrase per line. Given as hints to speech recognition only on a device or room with exactly one account (a room microphone with a single account counts as such, even if the room is shared), and never for an unknown or guest account unless your policy says so. Never read aloud, never sent online unless you choose that service for hearing, never changes who somebody is taken for or what they may do, and hidden in history and answers to apps without permission to read words. Note: the default speech servers (wyoming-faster-whisper 3.13.0 and mlx-stt-server with Cohere 2) ignore per-request word hints today; Qwen3-ASR and Whisper through mlx-stt-server accept them as hotwords." },
      form([field("Private words", words)], () => set({ words: words.value.split("\n").map((w) => w.trim()).filter(Boolean) }))),
    part("Their voice", {}, p.voices.length ? h("ul.plain-list", {}, p.voices.map((v) => h("li", {}, chip("yes", "Saved"), h("p", {}, `at ${p.where.find((w) => w.satellite === v.satellite)?.name || v.satellite}`), button("Delete this voice", () => change("people.forget_voice", { satellite: v.satellite, voice: v.voice }), { kind: "danger", key: `voice ${v.satellite}`, about: `${p.name}, ${p.where.find((w) => w.satellite === v.satellite)?.name || v.satellite}` }))))
      : h("p", {}, p.voice === "not_known" ? "The voices are kept on the satellites, and this page cannot see them from here." : p.to_meet ? `Not introduced yet. An adult it knows can say “Meet ${p.name}”. ${p.name} is asked too, and then its voice is learned.` : "No voice is saved. Voices are learned at the satellite."),
      p.voice_introduced ? h("p.small", {}, `Deleting this voice removes the voice print at this satellite right away. ${p.name}'s memories, marked moments, alarms, reminders, and open-connection histories stay on the core until cleared; only the account name is kept in the still-to-clear list beside the voice file so the assistant can retry (forgotten memories are hidden from use, not erased from the memory file).`)
        : p.voices.length ? h("p.small", {}, "Deleting a saved voice removes only the voice print at that satellite. Memories, marked moments, alarms, and reminders on the core are not removed.") : null),
    part("Goodbye", {}, button(`Remove ${p.name}`, async () => { if (await change("people.remove", { name: p.name })) go("/people"); }, { kind: "danger", key: "remove" }))),
  ];
}

function add(data, go) {
  const name = input({ maxlength: "60", placeholder: "Robin", autocapitalize: "words" });
  let role = "adult";
  const places = new Set(data.satellites.map((s) => s.id));
  return [
    stage("plain", "Meet somebody.", h("p.back", {}, h("a", { href: "/people" }, "← Everybody"))),
    h("section.part", {}, form([field("Name", name), pick("Counts as", "new role", ROLE_PICK, role, (v) => { role = v; }),
      h("fieldset.checks", {}, h("legend", {}, "Where may it meet them?"), data.satellites.map((s) => h("label.check", {}, h("input", { type: "checkbox", checked: true, onchange: (e) => (e.target.checked ? places.add(s.id) : places.delete(s.id)) }), h("span", {}, s.name)))),
      h("p.small", {}, "Where it knows voices, an adult can then say “Meet Robin”. Robin is asked, too: without a yes, nothing is learned.")],
    async () => { if (await change("people.add", { name: name.value.trim(), role, satellites: [...places] })) go(`/people/${encodeURIComponent(name.value.trim())}`); }, "Add")),
  ];
}
