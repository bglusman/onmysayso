// Settings and health: checks, restarts, language, backups, who gets in, and the raw files.

import { read } from "../api.js";
import { change } from "../change.js";
import { ago, area, button, chip, clock, density, dialog, field, form, goto, h, input, list, part, pick, stage, toast, toggle, tone, useDensity } from "../ui.js";

const STATE = { ok: "Well", warn: "Look at it", bad: "Broken", unknown: "Not known" };

export async function load([what, id]) {
  if (what === "file") return { file: await read("settings.text", id ? { satellite: id } : {}), id };
  const [show, checks, backups, apps] = await Promise.all([read("settings.show"), read("settings.checks"), read("settings.backups"), read("admin.apps")]);
  return { show, checks, backups: backups.backups, apps };
}

export function view(data, { go }) {
  if (data.file) return file(data, go);
  const { show, checks } = data;
  const apply = show.apply || { state: "draft", message: "Saved here, not in use yet. To use it, run this on the machine: sudo onmysayso-admin-apply", command: "sudo onmysayso-admin-apply", in_use_since: null };
  const waiting = [...(show.waiting.core ? ["the assistant"] : []), ...show.waiting.satellites.map((s) => s.name)];
  const stageTone = checks.checks.some((c) => c.state === "bad") ? "no"
    : apply.state !== "in_use" || waiting.length || !checks.all_well ? "some" : "yes";
  const isOutside = apply.state === "draft" && (apply.command || "").includes("--refresh-page");
  const outsideTitle = (apply.message || "").includes("clock") ? "The stamp time does not match the clock." : "Changed outside this page.";
  const stageTitle = apply.state === "draft" ? (isOutside ? outsideTitle : "Saved here, not in use yet.")
    : apply.state === "applied" ? "Applied. Waiting for the assistant to restart."
    : waiting.length ? "Your changes are waiting."
    : checks.all_well ? "In good health."
    : "Something is not right.";
  const applyBody = apply.state === "draft" ? [
    h("p.lead", {}, isOutside ? "Run this on the machine: " : "To use it, run this on the machine: ", h("code", {}, apply.command || "sudo onmysayso-admin-apply")),
  ] : apply.state === "applied" ? [
    h("p.lead", {}, `Applied to the assistant's settings, not in use yet. ${show.waiting.how || "Restart the assistant to put it in use."}`),
    h("div.actions", {}, button(show.demo ? "Restart now" : "I have restarted it", async () => {
      const got = await change("settings.restarted", {}, { ask: false });
      if (got?.apply?.state === "in_use") toast("In use now.");
      else if (got) toast("Noted. In use shows only after the assistant starts with these settings.");
    }, { kind: "on-colour", key: "restart" })),
  ] : [
    apply.in_use_since && h("p.small", {}, `In use since ${clock(apply.in_use_since)}.`),
    waiting.length > 0 && [h("p.lead", {}, `Waiting for a restart of ${list(waiting)}. ${show.waiting.how || "That takes a few seconds, and it hears nobody meanwhile."}`), h("div.actions", {}, button(show.demo ? "Restart now" : "I have restarted it", async () => {
      const got = await change("settings.restarted", {}, { ask: false });
      if (got) toast(got.done ? "Restarted." : "Noted.");
    }, { kind: "on-colour", key: "restart" }))],
  ];
  return [
    stage(stageTone, stageTitle, [applyBody].flat(Infinity).filter(Boolean)),
    h("div.pack", {}, part("Checks", {}, h("ul.services", {}, checks.checks.map((c) => h("li", {}, h("b", {}, c.title), chip(tone(c.state), STATE[c.state]), h("span", {}, c.says, " ", c.next && h("b", {}, c.next))))))),
    basics(show),
    ownWords(show),
    look(),
    backups(data.backups),
    apps(data.apps),
    password(),
    part("The files themselves", { note: "Everything on these pages ends up in a draft settings file, and one for each satellite. You can also edit them as text. Nothing is saved that the assistant would not start with." }, h("div.actions", {}, goto("Open the settings file", "/settings/file"), goto("Everything that changed", "/history"))),
    part("About", {}, h("dl.summary", {}, h("dt", {}, "Version"), h("dd", {}, show.version || "not known"), h("dt", {}, "Draft settings are in"), h("dd", {}, h("code", {}, show.folder)), h("dt", {}, "In use"), h("dd", {}, apply.state === "in_use" ? (apply.in_use_since ? `Since ${clock(apply.in_use_since)}` : "Yes") : "Not yet — apply and restart the assistant"), h("dt", {}, "Time zone"), h("dd", {}, show.time_zone, show.time_zone_note && h("small", {}, ` ${show.time_zone_note}`)), h("dt", {}, "Weather data"), h("dd", {}, "When Open-Meteo is used: ", "Weather data by Open-Meteo.com", " (CC BY 4.0)."), h("dt", {}, "Connection"), h("dd", {}, location.protocol === "https:" ? "Encrypted (HTTPS)." : "Plain HTTP. Anyone on your home network who watches traffic can read your password, session cookie, tokens, and settings."), h("dt", {}, "For programs"), h("dd", {}, h("a", { href: "/api/v1/openapi.json", target: "_blank", rel: "noopener" }, "Description of the API")))),
  ];
}

function ownWords(show) {
  const words = area({ rows: "4", value: (show.words || []).join("\n"), placeholder: "Pumpernickel\nSunroom\nNocturnes" });
  return part("Own words and names", { note: "Pet names, rooms, playlists and unusual words, one per line. Sent as hints to your speech-to-text server on your home network, never online unless you choose that service for hearing under Behaviour. Never read aloud, and never changes who somebody is taken for. Note: the default speech servers (wyoming-faster-whisper 3.13.0 and mlx-stt-server with Cohere 2) ignore per-request word hints today, so this list has no effect with them; mlx-stt-server with Qwen3-ASR or Whisper accepts them as hotwords, and direct mlx-whisper accepts them as initial_prompt." },
    form([field("Words for the whole house", words)], () => change("settings.set_words", { words: words.value.split("\n").map((w) => w.trim()).filter(Boolean) })));
}

function look() {
  const choice = pick("On this browser", "density", [["roomy", "Roomy", "Large headings and much air."], ["compact", "Compact", "Slim headings and close rows. A household on one screen."]], density(), useDensity);
  for (const b of choice.querySelectorAll("input")) b.dataset.densityChoice = b.value;
  return part("How it looks", {}, choice);
}

function basics(show) {
  const language = input({ value: show.language || "", maxlength: "40", placeholder: "the language of the question" });
  const wait = input({ type: "number", min: "1", max: "300", value: show.longest_wait_s, inputmode: "decimal" });
  const moment = input({ type: "number", min: "0", max: "60", step: "0.5", value: show.one_moment_after_s, inputmode: "decimal" });
  return part("Manners", {}, form([h("div.fields", {}, field("Language of the answers", language, "Leave it empty to be answered in the language you speak."), field("Longest wait, in seconds", wait, "Then it gives up on an answer."), field("“One moment”, after seconds", moment, "It says so when it needs longer than this. 0: never."))], () => change("settings.set_basics", {
    ...(language.value.trim() !== (show.language || "") ? { language: language.value.trim() || "any" } : {}), longest_wait_s: Number(wait.value), one_moment_after_s: Number(moment.value) })),
  toggle("Children may play the question game", show.children_games, (on) => change("settings.set_basics", { children_games: on }), { key: "games" }));
}

function backups(all) {
  const pickFile = h("input.sr", { type: "file", accept: "application/json,.json", tabindex: "-1", "aria-label": "A document with settings", onchange: async (event) => {
    const [chosen] = event.target.files;
    event.target.value = "";
    if (!chosen) return;
    let document_;
    try { document_ = JSON.parse(await chosen.text()); } catch { toast("This is not a document with settings.", { bad: true }); return; }
    await change("settings.import", { document: document_ });
  } });
  const take = async () => {
    const text = JSON.stringify(await read("settings.export"), null, 2);
    const link = h("a", { href: URL.createObjectURL(new Blob([text], { type: "application/json" })), download: `onmysayso-settings-${new Date().toISOString().slice(0, 10)}.json` });
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 5000);
  };
  return part("Backups", { note: "Settings, satellites and scripts. Keys, voices and memories are not in them: copy the folders of the assistant for those." }, h("div.actions", {}, button("Make a backup now", () => change("settings.make_backup", {}, { ask: false, done: "Kept." }), { key: "backup" }), button("Take a copy with you", take, { kind: "quiet", key: "export" }), button("Bring a copy back", () => pickFile.click(), { kind: "quiet", key: "import" }), pickFile),
    all.length > 0 && h("ul.plain-list", {}, all.map((b) => h("li", {}, h("p", {}, h("b", {}, b.name || clock(b.at)), ` ${ago(b.at)}`), button("Go back to this", () => change("settings.restore", { id: b.id }), { kind: "quiet", key: `restore ${b.id}`, about: b.name || clock(b.at) })))));
}

function apps(data) {
  const give = () => {
    const name = input({ maxlength: "60", placeholder: "My phone, or a coding assistant" });
    const words = h("input", { type: "checkbox" });
    const groups = data.groups.map((g) => [g, h("input", { type: "checkbox" })]);
    const box = dialog("Let an app in", form([h("p", {}, "It gets a token, a long password for programs. Without more it may only look, and not at what people said."), field("What is it?", name),
      h("fieldset.checks", {}, h("legend", {}, "It may also"), h("label.check", {}, words, h("span", {}, "Read what people said", h("small", {}, "If a model online works for this app, their words go there.")))),
      h("fieldset.checks", {}, h("legend", {}, "It may change"), groups.map(([g, box_]) => h("label.check", {}, box_, h("span", {}, g))))], async () => {
      const args = { name: name.value.trim(), words: words.checked, groups: groups.filter(([, b]) => b.checked).map(([g]) => g) };
      box.close();
      const got = await change("admin.let_in", args);
      if (got?.token) dialog("Its token", [h("p", {}, "Copy it now. It is never shown again."), h("p.token", {}, h("code", {}, got.token)), h("p.small", {}, `The app sends it as “Authorization: Bearer …”. Tools for assistants (MCP) are at ${location.origin}/api/v1/mcp. Never give it to the voice assistant itself: a sentence said in the room could then change its rules.`)],
        [button("Copy it", async () => { try { await navigator.clipboard.writeText(got.token); toast("Copied."); } catch { toast("Select it and copy it by hand.", { bad: true }); } })]);
    }, "Go on"));
    name.focus();
  };
  return part("Apps that may come in", { note: "For an app on your phone, or an assistant that helps you with the settings. When it wants to let more happen, it has to show you first." }, data.apps.length > 0 && h("ul.plain-list", {}, data.apps.map((a) => h("li", {}, h("p", {}, h("b", {}, a.name), ` ${a.groups.length ? `may change ${list(a.groups)}` : "may only look"}${a.words ? ", and read what people said" : ""}. Since ${clock(a.made)}.`), button("Shut it out", () => change("admin.shut_out", { id: a.id }, { ask: false, done: "It is out." }), { kind: "danger", key: `out ${a.id}`, about: a.name })))), button("Let an app in", give, { kind: "quiet", key: "let in" }));
}

function password() {
  const old = input({ type: "password", autocomplete: "current-password" });
  const fresh = input({ type: "password", autocomplete: "new-password" });
  return part("Password of this page", {}, form([h("div.fields", {}, field("The old one", old), field("The new one", fresh, "At least 10 characters."))], async () => {
    const done = await change("admin.change_password", { old: old.value, new: fresh.value }, { ask: false, done: "Changed. Other browsers have to sign in again." });
    if (done) { old.value = ""; fresh.value = ""; }
  }, "Change it", { kind: "quiet" }));
}

function file({ file: f, id }, go) {
  const text = area({ rows: "28", value: f.text, class: "code-area", "aria-label": f.file, autocapitalize: "none", autocorrect: "off", spellcheck: "false" });
  return [
    stage("plain", f.file, h("p.lead", {}, "The settings as they are written. What is secret is hidden, and stays as it is if you leave it alone."), h("p.back", {}, h("a", { href: id ? `/rooms/${id}` : "/settings" }, "← Back"))),
    h("section.part", {}, form([text], async () => { if (await change("settings.write_text", { text: text.value, ...(id ? { satellite: id } : {}) })) go(id ? `/rooms/${id}` : "/settings"); }, "Look at the change")),
  ];
}
