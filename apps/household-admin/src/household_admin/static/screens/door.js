// The entrance: before first pairing show only where to find the one-time code; with a code choose a password; afterwards sign in.

import { door } from "../api.js";
import { field, fieldSays, form, formSays, h, input } from "../ui.js";

function networkNote(state) {
  if (state.demo) return null;
  if (!state.tls) {
    return h("p.note.boxed", {}, h("b", {}, "Not encrypted (plain HTTP). "),
      "Anyone who can observe or tamper with traffic can act as the owner and capture your password, session cookie, tokens, satellite keys, and every setting shown or changed on this page.");
  }
  if (state.tls_self_signed) {
    return h("p.note.boxed", {}, h("b", {}, "Self-signed certificate. "),
      "Your browser warns because this certificate was made on this computer, not by a public authority. That is expected for a home server. ",
      "Compare the certificate fingerprint shown by your browser with the one printed in a shell on the computer running this server (using the code command). Never trust a fingerprint shown by the web page itself.");
  }
  return null;
}

export function enter(app, state, done) {
  const given = new URLSearchParams(location.hash.slice(1)).get("code") || "";
  if (given) window.history.replaceState({}, "", location.pathname); // the code does not stay in the address
  if (!state.set_up && !state.demo && !given) {
    const command = state.code_command || "household-admin code --folder <folder>";
    app.replaceChildren(
      h("main.entrance", { id: "main" },
        h("p.mark.big", {}, "On My ", h("span", {}, "Say-So")),
        h("div", {},
          h("h1.big", {}, "Open the one-time code on the computer it runs on"),
          h("p.token", {}, h("code", {}, command))),
        h("p", {})),
    );
    return;
  }
  const password = input({ type: "password", autocomplete: state.set_up ? "current-password" : "new-password", required: true });
  const enterWith = async (which, body, code) => {
    try {
      await door(which, body);
      await done();
    } catch (error) {
      const at = ["wrong_code", "code_expired"].includes(error.code) ? code : password;
      if (["wrong_code", "code_expired", "wrong_password", "weak_password"].includes(error.code)) fieldSays(at, error.message);
      else formSays(at.closest("form"), error.message);
      at.select();
    }
  };
  let content;
  if (state.set_up) {
    content = [h("h1.big", {}, "Says who?"), h("p.lead", {}, "Your password, please. A voice will not do here."),
      form([field("Password", password)], () => enterWith("sign-in", { password: password.value }), "Sign in")];
  } else {
    const code = input({ value: given, autocapitalize: "characters", placeholder: "ABCD-EFGH-JKMN-PQRS" });
    const again = input({ type: "password", autocomplete: "new-password" });
    content = [h("h1.big", {}, "This one moves on your say-so."), h("p.lead", {}, "Choose a password for this page. Whoever has it makes the rules at home."),
      form([field("One-time code", code, state.demo ? "It is in the terminal where the program runs. That shows it is really you." : "From the computer it runs on. That shows it is really you. It works for one hour."), field("New password", password, "At least 10 characters. A few words are fine."),
        field("Once more", again)], async () => {
        if (password.value !== again.value) return fieldSays(again, "The two passwords are not the same.");
        return enterWith("set-up", { code: code.value, password: password.value }, code);
      }, "Set the password")];
  }
  const note = networkNote(state);
  app.replaceChildren(h("main.entrance", { id: "main" }, h("p.mark.big", {}, "On My ", h("span", {}, "Say-So")), h("div", {}, ...content, note), state.demo && h("p.note", {}, "This is the demo: a made-up household, and any password will do. It is all gone when the program stops.")));
  (state.set_up || given ? password : app.querySelector("input")).focus();
}
