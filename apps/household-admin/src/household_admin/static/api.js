// The only file that talks to the server. Everything goes through an operation of the registry, by its name.

let csrf = "";
const listeners = { offline: () => {}, back: () => {}, signedOut: () => {} };

// While something was out of reach the page may have missed what changed, its own changes included. When it is there again, by whatever road
// that shows, it says so once.
const ASK_EVERY_MS = 3000;
let missed = false, asking = 0, drawn = -ASK_EVERY_MS;
const ask = () => { if (document.visibilityState !== "hidden") send("GET", "/api/v1/session").catch(() => {}); };

function lost() {
  missed = true;
  listeners.offline(true);
  asking ||= setInterval(ask, ASK_EVERY_MS);
  return new Refused(0, { code: "offline", message: "SaySo cannot be reached." });
}

function here() {
  // One read that never arrives beside others that do would make this go round as fast as the line can: not sooner than the next asking.
  if (missed && performance.now() - drawn < ASK_EVERY_MS - 100) {
    asking ||= setInterval(ask, ASK_EVERY_MS);
    return;
  }
  clearInterval(asking);
  asking = 0;
  if (missed) {
    missed = false;
    drawn = performance.now();
    listeners.back();
  }
  listeners.offline(false);
}

export class Refused extends Error {
  constructor(status, error) {
    super(error.message || "Something went wrong.");
    this.status = status;
    this.code = error.code || "broken";
    this.hint = error.hint || "";
  }
}

export function onTrouble(more) {
  Object.assign(listeners, more);
}

async function send(method, path, body) {
  const options = { method, credentials: "same-origin", cache: "no-store", headers: {} };
  if (method === "POST") {
    options.headers = { "Content-Type": "application/json", "X-CSRF-Token": csrf };
    options.body = JSON.stringify(body || {});
  }
  let answer;
  try {
    answer = await fetch(path, options);
  } catch {
    throw lost();
  }
  const data = await answer.json().catch(() => null);
  if (answer.ok && data === null) throw lost(); // cut off in the middle
  here();
  if (!answer.ok) {
    const error = new Refused(answer.status, data?.error || {});
    if (["sign_in", "wrong_csrf", "set_up_first"].includes(error.code)) listeners.signedOut(error);
    throw error;
  }
  return data;
}

function address(name) {
  return `/api/v1/${name.replace(".", "/")}`;
}

/** Read something. `long`: its input does not fit in an address. */
export async function read(name, args = {}, { long = false } = {}) {
  if (long) return (await send("POST", address(name), args)).result;
  const given = Object.entries(args).filter(([, v]) => v !== undefined && v !== "");
  const query = new URLSearchParams(given.map(([k, v]) => [k, String(v)])).toString();
  return (await send("GET", address(name) + (query ? `?${query}` : ""))).result;
}

/** Call an operation that changes something. Gives {status: "done", result} or {status: "ask", question}. */
export function call(name, args = {}, { confirm = "", look = false } = {}) {
  return send("POST", address(name), { ...args, ...(confirm ? { confirm } : {}), ...(look ? { look } : {}) });
}

export async function session() {
  return remember(await send("GET", "/api/v1/session"));
}

export async function door(which, body = {}) {
  return remember(await send("POST", `/api/v1/session/${which}`, body));
}

function remember(state) {
  csrf = state.csrf;
  return state;
}

/** Hear what changes, by whatever road it was changed. Gives a function that stops it.
 *
 * Over plain http a browser opens six connections to one address, for all its tabs together, and an open stream uses one up. So only a page
 * that is looked at has one: it ends when the page is left or hidden, and when the page comes back it starts again, with one look at what
 * changed meanwhile. */
export function listen({ change, apply, beat, bye }) {
  let source = null;
  const end = () => { source?.close(); source = null; };
  const begin = () => {
    if (source || document.visibilityState === "hidden") return;
    const mine = new EventSource("/api/v1/events");
    source = mine;
    mine.addEventListener("change", (e) => change(JSON.parse(e.data)));
    mine.addEventListener("apply", () => apply());
    mine.addEventListener("beat", () => beat());
    mine.addEventListener("bye", () => { stop(); bye(); });
    mine.onopen = here;
    mine.onerror = () => { missed = true; if (mine.readyState === EventSource.CLOSED) setTimeout(() => { if (source === mine) { stop(); bye(); } }, 3000); };
  };
  const look = () => {
    if (document.visibilityState === "hidden") return end();
    if (source) return;
    begin();
    change({});
  };
  const stop = () => {
    end();
    document.removeEventListener("visibilitychange", look);
    window.removeEventListener("pagehide", end);
    window.removeEventListener("pageshow", look);
  };
  document.addEventListener("visibilitychange", look);
  window.addEventListener("pagehide", end);
  window.addEventListener("pageshow", look);
  begin();
  return stop;
}
