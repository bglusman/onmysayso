// Rooms and satellites: the list, one satellite, and adding a new one.

import { call, read } from "../api.js";
import { change } from "../change.js";
import { ago, button, chip, empty, field, fieldSays, form, goto, h, input, list, newId, part, pick, row, rowTable, select, stage, toast, toggle, upper } from "../ui.js";
import { stateChip } from "./overview.js";

export const live = true;
const KINDS = { voice: "Voice device", computer: "Computer", web: "Phone or browser" };
const ROLES = { adult: "adult", teen: "teen", child: "child", guest: "guest", household: "anybody at home", unknown: "unknown voices" };
const known = (s) => s.who.filter((w) => w.role !== "unknown");

export async function load([id]) {
  if (id === "new") return { people: (await read("people.list")).people.map((p) => ({ name: p.name, role: p.role })) }; // nothing that changes by itself: it would start the steps over
  return read("satellites.list");
}

export function view(data, { rest: [id], go }) {
  if (id === "new") return add(data, go);
  if (id) {
    const one = data.satellites.find((s) => s.id === id);
    return one ? detail(one, data) : [stage("plain", "No such satellite."), h("div.actions.pad", {}, goto("All rooms", "/rooms"))];
  }
  const away = data.satellites.filter((s) => s.state === "away");
  const unknown = data.satellites.every((s) => s.state === "unknown");
  return [
    stage(unknown || !data.satellites.length ? "plain" : away.length ? "some" : "yes", away.length ? `${list(away.map((s) => s.name))} ${away.length === 1 ? "is" : "are"} not there.` : "Where it listens.",
      h("p.lead", {}, "A satellite is a microphone and a speaker in a room: a small device, a computer or your phone."), h("div.actions", {}, goto("Add a satellite", "/rooms/new", "on-colour"))),
    data.satellites.length ? rowTable(["Satellite", "How it is", "What it does", ""], data.satellites.map((s) => row([h("h2.big", {}, h("a", { href: `/rooms/${s.id}`, "data-key": `open ${s.id}` }, s.name)), h("p.small", {}, [upper(s.room || "no room"), KINDS[s.kind], s.place].filter(Boolean).join(", "))],
      h("p.chips", {}, stateChip(s), s.room_kind === "private" ? chip("hush", `Private, ${s.owner || "one person"}`) : s.tells_voices_apart ? chip("yes", "Knows voices") : s.kind === "web" ? null : chip("some", "Everybody is a guest"), s.version_state !== "unknown" && chip(s.version_state === "same" ? "yes" : "some", s.version_says), s.records && chip("some", "Records sound"), s.problem && chip("no", "Needs repair")),
      h("p", {}, s.state === "unknown" ? s.last_seen ? `Last heard ${ago(s.last_seen)}.` : "Not heard yet." : `${s.playing ? `${s.says}: ${s.playing}` : s.says}.`, " ", known(s).length ? `Speaks with ${list(known(s).map((w) => w.person))}.` : "Speaks with whoever is there."),
      s.problem && h("p", {}, s.problem), goto("Settings", `/rooms/${s.id}`, "quiet", s.name)))) : empty("It has no ears yet.", "Add a first satellite, and it can hear you.", goto("Add a satellite", "/rooms/new")),
    data.gaps.now && h("p.note", {}, data.gaps.now),
  ];
}

function detail(s, data) {
  const names = { [s.id]: s.name };
  const set = (name, args) => change(name, { satellite: s.id, ...args }, { names });
  const name = input({ value: s.name, maxlength: "60" });
  const rooms = newId("rooms");
  const room = input({ value: s.room, maxlength: "40", list: rooms });
  const place = input({ value: s.place, maxlength: "40", placeholder: "Home" });
  const l = s.listening;
  const readOnly = !s.settings_here && s.kind !== "web";
  const after = l && input({ type: "number", value: l.after_answer_s, min: "1", max: "120", inputmode: "decimal" });
  const longest = l && input({ type: "number", value: l.conversation_max_s, min: "10", max: "1800", inputmode: "decimal" });
  const pause = l && input({ type: "number", value: l.turn_silence_s, min: "0.3", max: "3", step: "0.1", inputmode: "decimal" });
  return [
    stage(s.state === "away" || s.problem ? "some" : s.state === "muted" ? "hush" : s.state === "unknown" ? "plain" : "yes", s.name, h("p.lead", {}, s.kind === "web" ? "A phone or browser. " : `A ${KINDS[s.kind].toLowerCase()} in the ${s.room || "house"}. `, s.playing ? `${s.says}: ${s.playing}.` : `${s.says}.`),
      h("p.back", {}, h("a", { href: "/rooms" }, "← All rooms"))),
    s.problem && h("p.note.boxed", {}, chip("no", "Needs repair"), " It would not start like this: ", s.problem),
    readOnly && h("p.note.boxed", {}, "The settings file of this satellite is not in this folder, so some things can only be changed on the satellite itself."),
    h("div.pack", {}, part("What it is called", {}, form([h("div.fields", {}, field("Name", name), h("div.field", {}, h("label", { for: room.id = newId() }, "Room"), room, h("datalist", { id: rooms }, data.rooms.map((r) => h("option", { value: r })))),
      field("Place", place, "Only a label for now, such as a holiday home."))], async () => {
      if (name.value.trim() && name.value.trim() !== s.name) await set("satellites.rename", { name: name.value });
      if (room.value.trim() && room.value.trim().toLowerCase() !== s.room) await set("satellites.set_room", { room: room.value });
      if (place.value.trim() !== s.place) await set("satellites.set_place", { place: place.value });
    })),
    part("Its microphone", {}, toggle("Its microphone is open", !s.muted, (on) => change("satellites.mute", { satellite: s.id, muted: !on }, { ask: false }),
      { disabled: Boolean(data.gaps.mute) || s.state === "away", why: data.gaps.mute || (s.muted ? "It hears nothing." : "It waits for its name."), key: "mute" })),
    s.kind !== "web" && part("Who speaks here", { note: s.tells_voices_apart ? "It tells people apart by voice. A single short word is often too little for that; then it does what anybody in the room may do, and no more." : "" },
      s.tells_voices_apart ? null : pick("What kind of room is it?", "room kind", [["shared", "Shared", "Everybody is a guest: they may ask things and set timers."], ["private", "Private", "Whoever speaks is taken for one person, with their memory and rights. Only for a room nobody else uses."]], s.room_kind, async (kind) => {
        const owner = kind === "private" ? document.getElementById("owner")?.value : undefined;
        await set("satellites.set_room", { kind, owner });
      }),
      !s.tells_voices_apart && known(s).length > 0 && s.room_kind !== "private" && field("If it becomes private, whose room is it?", select(known(s).map((w) => [w.person, w.person]), s.owner || known(s)[0].person, { id: "owner" })),
      h("ul.people-here", {}, s.who.map((w) => h("li", {}, w.role === "unknown" ? h("span", {}, "Voices it does not know") : h("a", { href: `/people/${encodeURIComponent(w.person)}` }, w.person), h("small", {}, w.role === "unknown" ? "as little as possible" : ROLES[w.role])))),
      s.unknown_may && pick("What may a voice it does not know do?", "unknown", [["restricted", "As little as possible", "Ask things and set timers."], ["teen", "As much as a teen", "Also lights, music and what the household remembers."], ["adult", "As much as an adult", "Good for a party, bad for a television in the room."]],
        s.unknown_may, (may) => set("satellites.set_unknown", { may }))),
    s.kind !== "web" && l && part("How it listens", { note: l.names.length ? `It answers to ${list(l.names.map((n) => `“${n}”`))}.` : "" },
      l.while_playing && pick("While a film or music plays that it can hear", "playing", [["careful", "Careful", "Only voices it knows can change anything. The television cannot switch off your lights."], ["button", "Only the button", "Its name does not wake it."], ["off", "As always", "Whoever says its name is heard. So is the television."]],
        l.while_playing, (v) => set("satellites.set_listening", { while_playing: v })),
      toggle("You can talk over its answer", l.interrupt, (on) => set("satellites.set_listening", { interrupt: on }), { key: "interrupt" }),
      l.tone !== null && toggle("A short tone when it wakes", l.tone, (on) => set("satellites.set_listening", { tone: on }), { key: "tone" }),
      form([h("div.fields", {}, field(s.kind === "voice" ? "Seconds it waits for you to speak" : "Seconds it goes on listening after an answer", after), field("Longest conversation, in seconds", longest, "After that it wants to hear its name again."), field("How long it waits when you pause", pause, "In seconds (0.3 to 3). Changing this needs an up-to-date satellite. Higher gives you more time to finish a sentence. Where it tells voices apart, it only waits longer when a sentence trails off and what follows lasts a second or more."))],
        () => set("satellites.set_listening", { after_answer_s: Number(after.value), conversation_max_s: Number(longest.value), turn_silence_s: Number(pause.value) }))),
    part("Privacy here", {}, pick("What is said here is", "privacy", [["normal", "Ordinary", "People can still say “off the record”."], ["private", "Private from the start", "Kept for the person alone, and not sent to the second (online) chat model or the online decision model. Saying “private” aloud does only the first. The main chat model still gets the words."], ["off_the_record", "Never kept", "Nothing said here is saved, and it is not sent to the second (online) chat model or the online decision model. Saying “off the record” aloud does only the first. The main chat model still gets the words."]], s.privacy, (mode) => set("satellites.set_privacy", { mode })),
      h("p", {}, s.records ? [chip("some", "Records sound"), " The sound of this room is written to files. Everybody who can be heard has to agree. It is switched off in its settings file."] : "It does not record the sound of the room."),
      s.records && s.sound && h("p", {}, s.last_seen ? `Last turn heard ${ago(s.last_seen)}. ` : "No turn heard yet, as far as this page knows. ", soundSays(s))),
    s.version_state !== "unknown" && part("Version", {}, h("p", {}, chip(s.version_state === "same" ? "yes" : "some", s.version_says))),
    part("Settings file and farewell", {}, h("div.actions", {}, s.settings_here && goto("See its settings file", `/settings/file/${s.id}`), button("Remove this satellite", async () => { if (await set("satellites.remove", {})) window.SaySoPage.go("/rooms"); }, { kind: "danger", key: "remove" })))),
  ];
}

function soundSays(s) {
  if (s.sound === "saved") return `Last sound written ${ago(s.last_sound)}.`;
  if (s.sound === "none") return "No sound has been written yet.";
  if (s.sound === "missing") return "The recording folder was not found on this computer. It may have been deleted, or the satellite may run on another computer.";
  return "This page cannot see the recording folder, so it does not know when sound was last written.";
}

// ---- adding one, step by step

let draft = null;
const fresh = () => ({ step: 0, kind: "voice", name: "", room: "", room_kind: "shared", owner: "", people: {}, device_address: "", code: null });

function add(data, go) {
  draft ??= fresh();
  for (const typed of document.querySelectorAll("main .wizard [data-draft]")) draft[typed.dataset.draft] = typed.value; // the screen is drawn again in the middle of it
  const box = h("div.wizard", {});
  const again = () => {
    const here = document.querySelector("main .wizard"); // not `box`: the screen may have been drawn again meanwhile
    if (!here) return go("/rooms/new");
    here.replaceChildren(...steps(data, go, again).flat(Infinity).filter(Boolean));
    return here.querySelector("h2")?.focus();
  };
  box.append(...steps(data, go, again).flat(Infinity).filter(Boolean));
  return [stage("plain", "A new satellite.", h("p.back", {}, h("a", { href: "/rooms" }, "← All rooms"))), box];
}

function steps(data, go, again) {
  const titles = ["What is it?", "Where is it?", "Who speaks there?", "Let it in"];
  const head = [h("ol.steps-bar", {}, titles.map((t, i) => h("li", { "aria-current": i === draft.step ? "step" : undefined, "data-done": i < draft.step }, h("span.big", {}, i + 1, i < draft.step && [h("span", { "aria-hidden": "true" }, " ✓"), h("span.sr", {}, " done")]), t))), h("h2.big", { tabindex: "-1" }, titles[draft.step])];
  const next = (check) => () => { const wrong = check?.(); if (wrong) return fieldSays(...wrong); draft.step += 1; return again(); };
  const back = draft.step > 0 && !draft.code && button("Back", () => { draft.step -= 1; again(); }, { kind: "quiet" });
  if (draft.step === 0) {
    return [...head, pick("The thing that listens", "kind", [["voice", "A small voice device", "Such as a Home Assistant Voice Preview Edition. A program on a computer of yours looks after it."], ["computer", "A computer", "With its own microphone and speaker, such as a Mac."],
      ["web", "A phone or a browser", "To type, or to hold a button and talk."]], draft.kind, (v) => { draft.kind = v; }), h("div.actions", {}, button("Go on", next()))];
  }
  if (draft.step === 1) {
    const name = input({ value: draft.name, placeholder: draft.kind === "web" ? "Jonas’s phone" : "Bedroom", maxlength: "60", "data-draft": "name" });
    const room = input({ value: draft.room, placeholder: "bedroom", maxlength: "40", "data-draft": "room" });
    const address = input({ value: draft.device_address, placeholder: "voice-bedroom.local", autocapitalize: "none", "data-draft": "device_address" });
    return [...head, h("div.fields", {}, field("What should it be called?", name), draft.kind !== "web" && field("Which room is it in?", room), draft.kind === "voice" && field("Its name on your network", address, "You see it in the app or page the device came with. It often ends in .local")),
      h("div.actions", {}, button("Go on", () => {
        Object.assign(draft, { name: name.value.trim(), room: room.value.trim(), device_address: address.value.trim() });
        return next(() => (!draft.name ? [name, "Give it a name."] : draft.kind !== "web" && !draft.room ? [room, "Say which room."] : draft.kind === "voice" && !draft.device_address ? [address, "Say what it is called on your network."] : null))();
      }), back)];
  }
  if (draft.step === 2) {
    const whose = select([["", draft.kind === "web" ? "Nobody in particular: a guest" : "Choose somebody"], ...data.people.map((p) => [p.name, p.name])], draft.owner, { onchange: (e) => { draft.owner = e.target.value; } });
    return [...head, draft.kind === "web" ? field("Whose is it?", whose, "It then may do what this person may do.") : [
      pick("What kind of room is it?", "new room kind", [["shared", "Shared", "Everybody is a guest until it knows their voices."], ["private", "Private", "Whoever speaks is taken for one person. Only for a room nobody else uses."]], draft.room_kind, (v) => { draft.room_kind = v; again(); }),
      draft.room_kind === "private" && field("Whose room?", whose),
      h("fieldset.checks", {}, h("legend", {}, "Who may be known there?"), data.people.map((p) => h("label.check", {}, h("input", { type: "checkbox", checked: Boolean(draft.people[p.name]), onchange: (e) => { if (e.target.checked) draft.people[p.name] = p.role; else delete draft.people[p.name]; } }), h("span", {}, p.name, h("small", {}, ROLES[p.role]))))),
      h("p.small", {}, "Voices are learned later, at the device itself.")], h("div.actions", {}, button("Go on", next(() => (draft.room_kind === "private" && draft.kind !== "web" && !draft.owner ? [whose, "Say whose room it is."] : null))), back)];
  }
  if (!draft.code) {
    const people = Object.entries(draft.people).map(([name, role]) => ({ name, role }));
    const args = { kind: draft.kind, name: draft.name, ...(draft.kind === "web" ? {} : { room: draft.room, room_kind: draft.room_kind, people }), ...(draft.owner ? { owner: draft.owner } : {}), ...(draft.kind === "voice" ? { device_address: draft.device_address } : {}) };
    return [...head, h("dl.summary", {}, h("dt", {}, "Name"), h("dd", {}, draft.name), h("dt", {}, "What"), h("dd", {}, KINDS[draft.kind]), draft.kind !== "web" && [h("dt", {}, "Room"), h("dd", {}, `${upper(draft.room)}, ${draft.room_kind}`)],
      h("dt", {}, "Who"), h("dd", {}, draft.owner || (people.length ? list(people.map((p) => p.name)) : "everybody, as a guest"))), h("p", {}, "You get a code that works once, for 15 minutes. The new device brings it along and gets its key."),
    h("div.actions", {}, button("Make the code", async () => { const got = await change("satellites.add", args); if (got?.code) { draft.code = got; again(); } }), back)];
  }
  const c = draft.code;
  const watch = setInterval(async () => {
    if (!document.contains(head[1])) return clearInterval(watch);
    const { waiting } = await read("satellites.waiting").catch(() => ({ waiting: [{ id: c.id }] }));
    if (waiting.some((w) => w.id === c.id)) return undefined;
    clearInterval(watch);
    const there = (await read("satellites.list")).satellites.some((s) => s.name === draft.name);
    const name = draft.name;
    toast(there ? `${name} is in. Restart the assistant when it suits you.` : "The code was not used in time.", { bad: !there });
    if (!there) { draft.code = null; return again(); } // what was typed stays: a new code is one press away
    draft = fresh();
    return go("/rooms");
  }, 2000);
  return [...head, h("div.code", {}, qrPicture(c.picture), h("div", {}, h("p", {}, "On the new device, open"), h("p", {}, h("code", {}, c.address.split("#")[0])), h("p", {}, "and type"), h("p.the-code.big", {}, c.code), h("p.small", {}, `Or scan the picture. It works until ${new Date(c.expires_at * 1000).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })}, once.`))),
    !c.reachable && h("p.note.boxed", {}, chip("some", "Only on this computer"), " This page listens on this computer alone, so another device cannot open the address. Start the program with --allow-origin or --host for that, or open the address here and carry the file over."),
    h("p", { role: "status" }, "Waiting for it to call …"), h("div.actions", {}, h("a.btn.quiet", { href: c.address, target: "_blank", rel: "noopener" }, "Open it here"), button("Cancel the code", async () => { await call("satellites.cancel_code", { id: c.id }); draft = fresh(); clearInterval(watch); go("/rooms"); }, { kind: "quiet" }))];
}

function qrPicture(rows) {
  const n = rows.length;
  const d = rows.flatMap((r, y) => r.map((on, x) => (on ? `M${x + 4} ${y + 4}h1v1h-1z` : ""))).join("");
  return h("svg.qr", { viewBox: `0 0 ${n + 8} ${n + 8}`, role: "img", "aria-label": "The address with the code, as a QR code", "shape-rendering": "crispEdges" }, h("path", { d: `M0 0h${n + 8}v${n + 8}h-${n + 8}z`, fill: "#fff" }), h("path", { d, fill: "#17130f" }));
}
