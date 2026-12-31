# household-admin

Look at and set up the assistant of a home: a page for the phone and the computer, and the API behind it. The API, how to get in, MCP and
how an app can show the page: [`docs/interfaces/admin-api.md`](../../docs/interfaces/admin-api.md).

## Look around

```
uv run household-admin --demo
```

It prints an address with a one-time code. Open it and choose any password. The household is made up and gone when the program stops;
its settings are real files in a temporary folder, so changing, checking and undoing run the same code as at home.

## With real settings

```
uv run household-admin --folder ~/my-household
```

| In the folder | What |
|---|---|
| `household.json` | the settings of the core (`core-py/README.md`) |
| `satellites/<device id>.toml` | the settings of each satellite, as far as they are here |
| `policies/*.lua` | scripts; a change writes a new file, and the household then points to it |
| `secrets.env` | keys as `NAME=value`, the file the core's service reads. Keys only the core can see are named, not refused |
| `admin/` | made by this app, private: names, history, notes, backups, which key may go where, the digest of the password. History and backups hold the settings as they were, so a key that was written into `household.json` itself is in them: put keys in `secrets.env` |

**Work on a copy first.** Changes count after a restart of the core or the satellite, which this app cannot do: it says what waits. A satellite
reads its own file on its own computer, so carry a changed file over.

## Not there yet

Applying settings directly from the web page is not there yet. The page only saves drafts in its own folder; **type** `sudo onmysayso-admin-apply` yourself on the machine (do not copy or paste it from the page, because a compromised page could offer another command) to review every difference, validate, apply, undo (`--undo`), or pull current `/etc/onmysayso` state into the page (`--refresh-page`).

To reach it on your home network like Home Assistant (`https://sayso.local` and `https://onmysayso.local`), TLS is required:

```
uv run household-admin --folder ~/my-household --host 0.0.0.0 --auto-port --self-signed
```

Plain HTTP beyond loopback is refused (`--plain-lan` is rejected). On port 80, only a static HTTPS guide page is served (no session or cookies). Pass `--name <label>` to choose another `.local` name, or `--name off` to disable mDNS. Run `household-admin check` to see reachable names, addresses, port choices, and firewall status, and `household-admin code --folder ~/my-household` on the host to print the one-time pairing code (add `--new` to rotate it) and the SHA-256 certificate fingerprint. See [`SECURITY.md`](SECURITY.md) for details.

To reach it from outside the home, put a TLS proxy in front (`tailscale serve 8790`) and add `--allow-origin https://<that name>`, or give
`--host`, `--tls-cert` and `--tls-key`. Forgotten password: `--reset-password`, also while another copy runs: it ends every session there.

## Where it runs, and why

Beside the core, as a program of its own, and not inside it. No spoken turn and no satellite can then reach it, because the core has
no way to it. It is there when the core does not start, which is when it is needed most. And the core stays free of it: this app
imports the core's parser, rules and policy engine (`core.py`), never the reverse. The price: what goes on right now can only be seen
from outside. `live.py` names what the core cannot tell or do yet (`GAPS`), and the page shows those words where a button would be.

## Tried in a browser

`tests/browser` uses the page from start to end, in a real browser and against the real server with a made-up household on the disk: what people do, what
once went wrong, and every screen and sheet for the keyboard and for axe-core (WCAG 2.2 A and AA). CI runs the core flows (marked `everywhere`) in
Chromium, Firefox and WebKit, and the full screen-and-sheet accessibility sweep in Chromium.

```
uv sync --package household-admin --group browser && uv run --no-sync playwright install chromium
ADMIN_BROWSERS=chromium uv run --no-sync pytest apps/household-admin/tests/browser
```

`uv sync` alone puts the usual environment back. With `ADMIN_BROWSER_SLOW=6` the page has a sixth of its speed in Chromium, as on a busy machine; the tests
have to hold there too. A test that fails leaves a trace and says where: `uv run --no-sync playwright show-trace <file>`.

## Inside

| File | What |
|---|---|
| `registry.py`, `shapes.py` | what an operation is; typed input and output |
| `operations/` | every operation, by group |
| `engine.py` | the one place that carries them out: rights, asking first, history, hiding secrets |
| `store.py`, `files.py` | the folder: draft, check by the real core, atomic write, undo; TOML edits that keep comments |
| `classes.py` | what a change of each setting means: more, less private, or neither. Every setting has to be in it |
| `destinations.py` | where words, sound and keys go, and which key the owner let go where |
| `access.py` | what somebody may do: asked of the core, with the household's scripts |
| `words.py`, `rules.py` | settings and decisions in plain words; what lets more happen |
| `server.py`, `openapi.py`, `mcp.py` | the roads to it |
| `live.py`, `demo.py` | what goes on now: from outside, or made up |
| `auth.py`, `pairing.py`, `qr.py` | password, sessions, tokens; one-time codes for satellites |
| `static/` | the page: plain modules and CSS, no build, nothing from the network. `tokens.css` is shared with the marketing page |
