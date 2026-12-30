// The entrance: choose a password on the first start, or sign in.

import { door } from "../api.js";
import { field, form, h, input } from "../ui.js";

export function enter(app, state, done) {
  const given = new URLSearchParams(location.hash.slice(1)).get("code") || "";
  if (given) window.history.replaceState({}, "", location.pathname); // the code does not stay in the address
  const wrong = h("p.wrong", { role: "alert", hidden: true });
  const say = (text) => { wrong.replaceChildren(h("span.sign", { "aria-hidden": "true" }, "✕"), text); wrong.hidden = false; };
  const password = input({ type: "password", autocomplete: state.set_up ? "current-password" : "new-password", required: true });
  const enterWith = async (which, body) => {
    try {
      await door(which, body);
      await done();
    } catch (error) {
      say(error.message);
      password.select();
    }
  };
  let content;
  if (state.set_up) {
    content = [h("h1.big", {}, "Says who?"), h("p.lead", {}, "Your password, please. A voice will not do here."),
      form([field("Password", password), wrong], () => enterWith("sign-in", { password: password.value }), "Sign in")];
  } else {
    const code = input({ value: given, autocapitalize: "characters", placeholder: "ABCD-EFGH" });
    const again = input({ type: "password", autocomplete: "new-password" });
    content = [h("h1.big", {}, "This one moves on your say-so."), h("p.lead", {}, "Choose a password for this page. Whoever has it makes the rules at home."),
      form([field("One-time code", code, "It is in the terminal where the program runs. That shows it is really you."), field("New password", password, "At least 10 characters. A few words are fine."),
        field("Once more", again), wrong], async () => {
        if (password.value !== again.value) return say("The two passwords are not the same.");
        return enterWith("set-up", { code: code.value, password: password.value });
      }, "Set the password")];
  }
  app.replaceChildren(h("main.entrance", { id: "main" }, h("p.mark.big", {}, "On My ", h("span", {}, "Say-So")), h("div", {}, ...content), state.demo && h("p.note", {}, "This is the demo: a made-up household, and any password will do. It is all gone when the program stops.")));
  (state.set_up || given ? password : app.querySelector("input")).focus();
}
