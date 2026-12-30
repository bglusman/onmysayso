// Every change of a setting takes the same road: ask what would change, show it, do it on a yes, offer to undo it.

import { call, Refused } from "./api.js";
import { button, dialog, h, list, toast } from "./ui.js";

let reload = () => {};
export function onChanged(run) { reload = run; }

function trouble(error) {
  if (!(error instanceof Refused)) throw error;
  if (error.code === "nothing") toast("That is how it is already.");
  else if (error.code !== "offline") toast(`${error.message}${error.hint ? ` ${error.hint}` : ""}`, { bad: true });
  return null;
}

function restartWords(need, names) {
  const what = [...(need.core ? ["the assistant"] : []), ...need.satellites.map((s) => names[s] || s.replaceAll("-", " "))];
  return what.length ? `It counts after a restart of ${list(what)}. You choose when.` : "It counts at once.";
}

function question(q, names) {
  return new Promise((done) => {
    let yes = false;
    const lines = q.changes.map((c) => h("li", {}, h("span.change-what", {}, c.what), h("span.change-from", {}, h("del", {}, c.before || "nothing"), h("span", { "aria-hidden": "true" }, " → "),
      h("span.sr", {}, "becomes "), h("ins", {}, c.after || "nothing"))));
    const el = dialog(q.title, [
      q.says && h("p", {}, q.says),
      lines.length > 0 && h("ul.changes", {}, lines),
      q.widens.length > 0 && h("div.widens", { "data-tone": "some" }, h("p.widens-head", {}, h("span.sign", { "aria-hidden": "true" }, "!"), "This lets more happen"), h("ul", {}, q.widens.map((w) => h("li", {}, w)))),
      q.warnings.map((w) => h("p.small", {}, w)),
      q.changes.length > 0 && h("p.small", {}, `${restartWords(q.restart, names)}${q.can_undo ? " You can undo it under History." : ""}`),
    ], [
      button(q.widens.length ? "Yes, allow it" : "Do it", () => { yes = true; el.close(); }),
      button("Leave it", () => el.close(), { kind: "quiet" }),
    ]);
    el.addEventListener("close", () => done(yes));
  });
}

/** Do an operation that changes something. `ask: false`: small things that need no look first. Gives its result, or null. */
export async function change(name, args = {}, { ask = true, names = {}, done = "" } = {}) {
  try {
    let answer = await call(name, args, { look: ask });
    if (answer.status === "ask") {
      if (!(await question(answer.question, names))) {
        await reload();
        return null;
      }
      answer = await call(name, args, { confirm: answer.question.number });
    }
    const made = answer.result;
    if (made?.can_undo) {
      toast(name === "history.undo" ? `Undone: ${made.title.replace("Undo: ", "")}.` : `Done: ${made.title}.`, { action: name === "history.undo" ? null : button("Undo", () => change("history.undo", { id: made.id }, { ask: false }), { kind: "quiet" }) });
    } else if (done) toast(done);
    await reload();
    return made ?? {};
  } catch (error) {
    const none = trouble(error);
    if (error.code === "changed_meanwhile" || error.code === "confirm_expired") await reload();
    return none;
  }
}
