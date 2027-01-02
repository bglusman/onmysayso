// Every change of a setting takes the same road: ask what would change, show it, do it on a yes, offer to undo it.

import { call, Refused } from "./api.js";
import { button, dialog, formSays, h, list, sentForm, toast } from "./ui.js";

const WARN_S = 60; // this long before a question runs out the page says so

const READ_MS = 1000; // so long nobody can have read words that have just appeared

// When the press began that a click comes from. A second tap, or a key that is held down, belongs to what stood there when it began. A click
// that nothing came before is made by a screen reader, a switch or a voice, and begins with itself.
let began = 0, held = 0;
document.addEventListener("pointerdown", (event) => { began = event.timeStamp; }, true);
document.addEventListener("keydown", (event) => { if (!["Enter", " "].includes(event.key)) return; if (!event.repeat) held = event.timeStamp; began = held; }, true);
for (const over of ["pointerup", "pointercancel", "keyup"]) document.addEventListener(over, () => { const was = began; setTimeout(() => { if (began === was) began = 0; }, 700); }, true);
window.addEventListener("blur", () => { began = 0; }); // its end is never told

let reload = () => {};
export function onChanged(run) { reload = run; }

const words = (error) => `${error.message}${error.hint ? ` ${error.hint}` : ""}`;

function trouble(error, sent) {
  if (!(error instanceof Refused)) throw error;
  const form = sentForm();
  if (error.code === "offline" && sent) {
    if (form) form.dataset.took = "no";
    toast("The answer did not arrive, so nobody knows yet whether it was done. This page shows it when the assistant is back.", { bad: true });
  } else if (error.code === "nothing") toast("That is how it is already.");
  else if (form) formSays(form, words(error)); // where it was typed, and it stays
  else if (error.code !== "offline") toast(words(error), { bad: true });
  return null;
}

function restartWords(need, names) {
  const what = [...(need.core ? ["the assistant"] : []), ...need.satellites.map((s) => names[s] || s.replaceAll("-", " "))];
  return what.length ? `Saved as a draft, not in use yet. Apply it under Settings, then restart ${list(what)}.` : "Saved locally on this page.";
}

function told(q, names) {
  const lines = q.changes.map((c) => h("li", {}, h("span.change-what", {}, c.what), h("span.change-from", {}, h("del", {}, c.before || "nothing"), h("span", { "aria-hidden": "true" }, " → "),
    h("span.sr", {}, "becomes "), h("ins", {}, c.after || "nothing"))));
  return [
    q.says && h("p", {}, q.says),
    lines.length > 0 && h("ul.changes", {}, lines),
    q.widens.length > 0 && h("div.widens", { "data-tone": "some" }, h("p.widens-head", {}, h("span.sign", { "aria-hidden": "true" }, "!"), "This lets more happen"), h("ul", {}, q.widens.map((w) => h("li", {}, w)))),
    q.warnings.map((w) => h("p.small", {}, w)),
    q.changes.length > 0 && h("p.small", {}, `${restartWords(q.restart, names)}${q.can_undo ? " You can undo it under History." : ""}`),
  ].flat().filter(Boolean);
}

const EARLY = "These words are new, so that press did not count. Look at them, then press once more.";
const sameAs = (a, b) => JSON.stringify({ ...a, number: "" }) === JSON.stringify({ ...b, number: "" });
const at = (ms) => new Date(ms).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });

/** Show a question and wait. Gives the number that stands for the yes, or "". `again` asks the server anew: it gives a new number for what is
 * so by then, as often as somebody needs. `note`: why it is asked once more. */
function question(first, names, again, note) {
  return new Promise((done, fail) => {
    let q = null, until = 0, yes = "", clocks = [], broken = null, el = null, open = 0, opens = 0;
    const body = h("div.told", { id: `told-${first.number}` });
    const waits = h("p.small", {});
    const says = h("p", { role: "alert" });
    const more = button("Give me more time", () => ask("You have more time."), { kind: "quiet" });
    more.hidden = true;
    const say = (text, late) => { more.hidden = !late; says.replaceChildren(text); };
    const agree = button(first.widens.length ? "Yes, allow it" : "Do it", (event) => {
      const start = began || event.timeStamp;
      began = 0; // one press, one answer; a key that is still held says so again
      if (start < open) return says.textContent === EARLY || say(EARLY, !more.hidden);
      if (Date.now() >= until) return ask("The time was over, so nothing was changed yet. Look at it again, then say yes."); // a yes counts only for a question that is still open
      yes = q.number;
      return el.close();
    });
    /** New words stand there, of the first question as well: the second tap of two may land on its yes. A yes has to begin after there was time to
     * see them; until then the button says that it waits. */
    const wait = () => {
      open = Infinity;
      agree.setAttribute("aria-disabled", "true");
      clearTimeout(opens);
      opens = setTimeout(() => { // one moment for both: a button that looks usable is, also when the timer of a busy machine is a little early
        open = performance.now();
        agree.removeAttribute("aria-disabled");
      }, READ_MS);
    };
    const take = (next) => {
      const other = q && !sameAs(q, next);
      if (!q || other) body.replaceChildren(...told(next, names));
      if (other) {
        el.querySelector("h2").textContent = next.title;
        agree.textContent = next.widens.length ? "Yes, allow it" : "Do it";
        wait();
      }
      q = next;
      until = Date.now() + q.expires_in_s * 1000;
      waits.textContent = `This question waits until ${at(until)}. Then you can ask for more time.`;
      clocks.forEach(clearTimeout);
      const early = Math.min(WARN_S, q.expires_in_s / 2);
      clocks = [setTimeout(() => say(`This question runs out in ${early >= 60 ? "one minute" : `${Math.round(early)} seconds`}.`, true), (q.expires_in_s - early) * 1000),
        setTimeout(() => say("The time is over, and nothing was changed. What you chose is still here.", true), q.expires_in_s * 1000)];
      return other;
    };
    const ask = async (fine) => {
      try {
        const answer = await again();
        const other = take(answer.question);
        say(other ? "Something changed since you were asked. Look at it again." : `${fine} It waits until ${at(until)}.`, true);
        if (other) el.querySelector("h2").focus(); // not on the yes: these are other words
      } catch (error) {
        if (error.code === "offline") return say(error.message, true);
        broken = error;
        el.close();
      }
      return undefined;
    };
    take(first);
    wait();
    el = dialog(first.title, [body, waits, h("div.time-left", {}, says, more)], [
      agree,
      button("Leave it", () => el.close(), { kind: "quiet" }),
    ], { tells: body });
    if (note) say(note, false);
    el.addEventListener("close", () => {
      [...clocks, opens].forEach(clearTimeout);
      if (broken) fail(broken);
      else done(yes);
    });
  });
}

const AGAIN = { confirm_expired: "That question was no longer open, so nothing was changed. Look at it again.", changed_meanwhile: "Something changed since you were asked, so nothing was done. Look at it again." };

// What was pressed and has its question on the way or open. The same press again, before the question is there to cover the page, asks nothing:
// else the same question stands there twice, and a yes to the one leaves the other.
const asking = new Set();

/** Do an operation that changes something. `ask: false`: small things that need no look first. Gives its result, or null.
 *
 * Whatever comes of it, the screen then shows what the server says and not what was pressed: after a no and after an error it is drawn again. */
export async function change(name, args = {}, { ask = true, names = {}, done = "" } = {}) {
  const look = () => call(name, args, { look: true });
  const same = ask ? JSON.stringify([name, args]) : "";
  if (same && asking.has(same)) return null;
  if (same) asking.add(same);
  let sent = !ask; // something is on its way that may be carried out
  try {
    let answer = await call(name, args, { look: ask });
    let note = "";
    while (answer.status === "ask") {
      const number = await question(answer.question, names, look, note);
      if (!number) {
        asking.delete(same);
        const form = sentForm();
        if (form) form.dataset.took = "no"; // what was typed stays
        void reload(); // nobody waits for the drawing: the button that asked can be pressed again at once
        return null;
      }
      try {
        sent = true;
        answer = await call(name, args, { confirm: number });
      } catch (error) {
        note = AGAIN[error.code];
        if (!note) throw error;
        sent = false;
        answer = await look();
      }
    }
    asking.delete(same); // it is answered: drawing the screen again is nothing to wait for
    const made = answer.result;
    if (made?.can_undo) {
      toast(name === "history.undo" ? `Undone: ${made.title.replace("Undo: ", "")}.` : `Done: ${made.title}.`, { action: name === "history.undo" ? null : button("Undo", () => change("history.undo", { id: made.id }, { ask: false }), { kind: "quiet" }) });
    } else if (done) toast(done);
    await reload();
    return made ?? {};
  } catch (error) {
    asking.delete(same);
    try { return trouble(error, sent); } finally { void reload(); }
  }
}
