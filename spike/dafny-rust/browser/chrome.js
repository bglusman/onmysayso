// Opens one page in a headless Chrome with a throwaway profile, waits for its #r element, prints it, and stops that
// Chrome. Usage: node chrome.js <chrome binary> <profile directory> <page url>
const { spawn } = require("child_process");
const fs = require("fs");
const [binary, profile, url] = process.argv.slice(2);
fs.rmSync(profile, { recursive: true, force: true });
const chrome = spawn(binary, ["--headless=new", "--disable-gpu", "--mute-audio", "--no-first-run",
  "--remote-debugging-port=0", `--user-data-dir=${profile}`, url], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function main() {
  const deadline = Date.now() + 120000;
  let socket;
  while (!socket && Date.now() < deadline) {
    await sleep(200);
    try {
      const port = fs.readFileSync(`${profile}/DevToolsActivePort`, "utf8").split("\n")[0];
      const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      const page = pages.find((p) => p.type === "page" && p.url === url);
      if (page) socket = new WebSocket(page.webSocketDebuggerUrl);
    } catch { /* not listening yet */ }
  }
  if (!socket) throw new Error("Chrome did not open the page");
  await new Promise((ok, no) => { socket.onopen = ok; socket.onerror = no; });
  let id = 0;
  const evaluate = (expression) => new Promise((ok) => {
    const mine = ++id;
    socket.addEventListener("message", function on(m) {
      const reply = JSON.parse(m.data);
      if (reply.id === mine) { socket.removeEventListener("message", on); ok(reply.result?.result?.value); }
    });
    socket.send(JSON.stringify({ id: mine, method: "Runtime.evaluate", params: { expression, returnByValue: true } }));
  });
  while (Date.now() < deadline) {
    const text = await evaluate('document.getElementById("r")?.textContent');
    if (text && text !== "running") { socket.close(); console.log(text); return; }
    await sleep(300);
  }
  throw new Error("the page did not finish");
}

main().catch((e) => { console.error(e.message); process.exitCode = 1; }).finally(() => chrome.kill());
