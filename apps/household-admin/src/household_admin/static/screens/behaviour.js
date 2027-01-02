// Behaviour: the decisions it takes by itself, ready-made alternatives, and scripts of one's own.

import { read } from "../api.js";
import { change } from "../change.js";
import { area, button, chip, fold, goto, h, part, pick, row, stage, toast } from "../ui.js";

export async function load() {
  return read("behaviour.list");
}

const nowWords = (r) => (r.now === "builtin" ? "Built-in rule" : r.now === "own" ? "Your own script" : r.choices.find((c) => c.id === r.now)?.title);

export function view(data, { rest: [name] }) {
  if (name) {
    const rule = data.rules.find((r) => r.name === name);
    return rule ? one(rule) : [stage("plain", "No such rule."), h("div.actions.pad", {}, goto("All rules", "/behaviour"))];
  }
  const rows = (all) => h("div.rows", {}, all.map((r) => row([h("h3.big", {}, h("a", { href: `/behaviour/${r.name}`, "data-key": `open ${r.name}` }, r.title)), h("p.chips", {}, chip(r.now === "builtin" ? "none" : "hush", nowWords(r)))], h("p", {}, r.question), h("p.small", {}, r.now === "builtin" ? r.builtin : r.choices.find((c) => c.id === r.now)?.what || "Decided by your script."), goto("Look and change", `/behaviour/${r.name}`, "quiet", r.title))));
  return [
    stage("plain", "How it behaves.", h("p.lead", {}, "It decides a few things by itself. Each has a built-in rule. Pick another one, or write your own.")),
    part("Everyday", {}, rows(data.rules.filter((r) => r.everyday))),
    part("Deeper down", { note: "Who may do what, what is kept, and which model hears it. Change these only if you know why. If a script fails, the most cautious answer counts." }, rows(data.rules.filter((r) => !r.everyday))),
  ];
}

const say = (answer) => Object.entries(answer).map(([k, v]) => `${k.replaceAll("_", " ")}: ${v === null ? "nobody" : v === true ? "yes" : v === false ? "no" : Array.isArray(v) ? v.join(", ").replaceAll("_", " ") || "nothing" : v}`).join("\n");

function one(rule) {
  const blank = `-- ${rule.title}\n-- What it knows: ${Object.keys(rule.knows).join(", ")}\n\nfunction decide(facts)\n    return delegate("builtin", facts)\nend\n`;
  const editor = area({ rows: "14", value: rule.script || blank, "aria-label": "The script", class: "code-area", autocapitalize: "none", autocorrect: "off", spellcheck: "false", "data-key": "script" });
  editor.addEventListener("input", () => { editor.dataset.dirty = ""; note("Changed. Try it again to see what it would do."); });
  const results = h("div.tries", {});
  // The table is not read out whole: one sentence says what came of it, and the table is there to be read.
  const said = h("p.sr", { role: "status" });
  const show = (words, ...what) => { results.replaceChildren(...what); said.textContent = words; };
  const note = (words) => show(words, h("p.small", {}, words));
  const tryIt = async (script) => {
    try {
      const got = await read("behaviour.try", { decision: rule.name, script }, { long: true });
      const different = got.problem ? 0 : got.tries.filter((t) => t.error || !t.same).length;
      // Explicit roles: a phone shows the table as blocks, and some browsers then forget that it is one.
      const head = (t) => h("th", { scope: "col", role: "columnheader" }, t);
      show(got.problem ? `Does not work: ${got.problem}` : `Tried in ${got.tries.length} situations. ${different} differ from the built-in rule.`,
        got.problem ? h("p", {}, chip("no", "Does not work"), " ", h("code", {}, got.problem)) : h("div.table-wrap", {}, h("table", { role: "table", "aria-label": "What it would do" }, h("thead", { role: "rowgroup" }, h("tr", { role: "row" }, ["Situation", "Built-in rule", "This script"].map(head))),
          h("tbody", { role: "rowgroup" }, got.tries.map((t) => h("tr", { role: "row" }, h("th", { scope: "row", role: "rowheader" }, t.situation), h("td", { role: "cell", "data-label": "Built-in rule" }, h("pre", {}, say(t.builtin))), h("td", { role: "cell", "data-label": "This script" }, t.error ? chip("no", "Fails") : t.same ? chip("none", "The same") : chip("some", "Different"), h("pre", {}, t.error || say(t.yours)))))))));
      return !got.problem;
    } catch (error) {
      toast(error.message, { bad: true });
      return false;
    }
  };
  const use = async (id) => {
    if (id === "builtin") return change("behaviour.use_builtin", { decision: rule.name });
    if (id === "own") { // nothing has changed yet, so the choice goes back to what is so
      for (const b of choice.querySelectorAll("input")) b.checked = b.value === rule.now;
      details.open = true;
      note("Nothing has changed yet. Write it here, then press “Use this script”.");
      return editor.focus();
    }
    return change("behaviour.set_script", { decision: rule.name, script: rule.choices.find((c) => c.id === id).script });
  };
  const words = (v) => (Array.isArray(v) ? v.join(", ") : { bool: "yes or no", "bool?": "yes, no or nothing", str: "a word", "str?": "a word or nothing", int: "a number", caps: "a list of rights", str_list: "a list of words", reason_map: "a name and a reason for each" }[v] || v);
  const details = fold("editor", "Write your own", h("div.more", {},
    h("p", {}, "A script is a few lines of Lua. It gets facts about the moment and says what to do. ", h("code", {}, "delegate(\"builtin\", facts)"), " asks the built-in rule. It can do nothing else: no files, no network."),
    h("div.shape", {}, h("div", {}, h("h2", {}, "What it knows"), h("dl", {}, Object.entries(rule.knows).map(([k, v]) => [h("dt", {}, h("code", {}, k)), h("dd", {}, words(v))]))), h("div", {}, h("h2", {}, "What it answers"), h("dl", {}, Object.entries(rule.answers).map(([k, v]) => [h("dt", {}, h("code", {}, k)), h("dd", {}, words(v))])))),
    editor, h("div.actions", {}, button("Try it", () => tryIt(editor.value), { kind: "quiet", key: "try" }), button("Use this script", async () => { if (await tryIt(editor.value)) await change("behaviour.set_script", { decision: rule.name, script: editor.value }); }, { key: "use" })), said, results), { open: rule.now === "own", class: "editor" });
  const options = [["builtin", "The built-in rule", rule.builtin], ...rule.choices.map((c) => [c.id, c.title, c.what]), ["own", "Something of your own", "A short script. You can try it before it counts."]];
  const choice = pick("What should it do?", "rule", options, rule.now, use);
  return [
    stage("plain", rule.title, h("p.lead", {}, rule.question), h("p.back", {}, h("a", { href: "/behaviour" }, "← All rules"))),
    h("section.part", {}, choice),
    h("section.part", {}, details),
  ];
}
