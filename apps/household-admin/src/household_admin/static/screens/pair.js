// The page a new device opens with its one-time code. It works without a password: the code is the right.

import { call } from "../api.js";
import { button, field, form, h, input, toast } from "../ui.js";

function save(name, text) {
  const link = h("a", { href: URL.createObjectURL(new Blob([text], { type: "text/plain" })), download: name });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
}

async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
    toast("Copied.");
  } catch {
    toast("Copying is not possible here. Select it and copy it by hand.", { bad: true });
  }
}

function given(app, got) {
  const line = (words, value, name) => h("div.field", {}, h("span.label", {}, words), h("div.copy", {}, h("code", {}, value), button("Copy", () => copy(value), { kind: "quiet", label: `Copy ${name}` })));
  const web = got.kind === "web";
  app.replaceChildren(h("main.entrance", { id: "main" }, h("p.mark.big", {}, "On My ", h("span", {}, "Say-So")), h("div", {}, h("h1.big", {}, `${got.name} is in.`),
    h("p.lead", {}, "This is shown once. Keep it on this device and nowhere else."), line("Its key", got.key, "the key"), web ? [line("Its name", got.id, "the name"), line("The assistant’s address", got.core_address, "the address")] : null,
    web ? h("p", {}, "Type the name and the key into the page of the assistant, under Device.") : h("ol.steps", {}, h("li", {}, "Save the settings file as ", h("code", {}, got.kind === "voice" ? "~/.config/onmysayso/esphome-satellite.toml" : "~/.config/onmysayso/satellite.toml"), "."),
      h("li", {}, "Put the key into the variable ", h("code", {}, got.key_name), " on this computer."), h("li", {}, "Restart the assistant, then start the satellite: ", h("code", {}, got.kind === "voice" ? "esphome-satellite run" : "local-satellite run"), ".")),
    !web && h("div.actions", {}, button("Save the settings file", () => save(`${got.id}.toml`, got.settings))),
    web && h("p.small", {}, "It works after the next restart of the assistant."))));
}

export function enter(app) {
  const code = input({ value: decodeURIComponent(location.hash.slice(1)), autocapitalize: "characters", placeholder: "ABCD-EFGH" });
  if (location.hash) window.history.replaceState({}, "", location.pathname);
  const wrong = h("p.wrong", { role: "alert", hidden: true });
  app.replaceChildren(h("main.entrance", { id: "main" }, h("p.mark.big", {}, "On My ", h("span", {}, "Say-So")), h("div", {}, h("h1.big", {}, "A new voice in the house."),
    h("p.lead", {}, "Type the code from the page where you added this device. It works once."), form([field("One-time code", code), wrong], async () => {
      try {
        given(app, (await call("satellites.redeem", { code: code.value })).result);
      } catch (error) {
        wrong.replaceChildren(h("span.sign", { "aria-hidden": "true" }, "✕"), `${error.message} ${error.hint}`);
        wrong.hidden = false;
      }
    }, "Let it in"))));
  code.focus();
}
