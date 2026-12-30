// Keeps the shell of the page, so that it opens without the assistant and can say so. It never touches an answer of the API:
// what is in there belongs to the household and is not left behind on a phone.
const SHELL = "sayso-shell-1";
const FILES = [
  "/", "/manifest.webmanifest", "/static/tokens.css", "/static/style.css", "/static/app.js", "/static/api.js", "/static/ui.js", "/static/change.js", "/static/shell.js",
  "/static/screens/overview.js", "/static/screens/rooms.js", "/static/screens/people.js", "/static/screens/skills.js", "/static/screens/privacy.js", "/static/screens/models.js",
  "/static/screens/behaviour.js", "/static/screens/activity.js", "/static/screens/devices.js", "/static/screens/settings.js", "/static/screens/history.js", "/static/screens/pair.js",
  "/static/screens/door.js",
  "/static/icons/icon.svg", "/static/icons/icon-180.png", "/static/icons/icon-192.png", "/static/icons/icon-512.png", "/static/icons/icon-maskable-512.png",
];

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(SHELL).then((cache) => cache.addAll(FILES)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(caches.keys().then((names) => Promise.all(names.filter((n) => n !== SHELL).map((n) => caches.delete(n)))).then(() => self.clients.claim()));
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  if (event.request.method !== "GET" || url.origin !== location.origin || url.pathname.startsWith("/api/")) return; // the browser asks the assistant itself
  const kept = event.request.mode === "navigate" ? "/" : url.pathname;
  if (!FILES.includes(kept)) return;
  // The newest from the assistant while it is there, and what was kept when it is not.
  event.respondWith(fetch(event.request).then((answer) => {
    if (answer.ok) {
      const copy = answer.clone();
      event.waitUntil(caches.open(SHELL).then((cache) => cache.put(kept, copy)));
    }
    return answer;
  }).catch(async () => (await caches.match(kept)) || Response.error()));
});
