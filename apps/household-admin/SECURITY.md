# Security notes for household-admin

By default after installation, the admin page listens on **loopback only** (`127.0.0.1:8790`). It is not exposed to the home network until the owner explicitly configures LAN access with TLS (or places a TLS proxy in front of loopback).

## Before first pairing

Until the owner sets a password, nothing on the API answers beyond `GET /api/v1/session` and `POST /api/v1/session/set-up`. Opening the page without the one-time code in the URL hash shows only:

> Open the one-time code on the computer it runs on

with the exact command to run on that computer (for example `sudo -u onmysayso-admin /opt/onmysayso-admin-venv/bin/household-admin code --folder /var/lib/onmysayso-admin --host 127.0.0.1 --port 8790 --name sayso --tls-mode off`).

- The one-time code is stored **only** in `admin/setup-code` (mode `0600`, inside the `0700` `admin/` directory), with its creation time in `admin/setup-code.at` (`0600`).
- It is **never** printed to stdout or the systemd journal (except in interactive `--demo` mode on a throwaway household, and when you explicitly run `household-admin code` in a shell).
- It expires after **1 hour**. Run `household-admin code --new` in a shell to rotate it explicitly.
- Wrong guesses are rate-limited per address and globally, **never** rotate the code, and the 16-character code (~79 bits from a 31-letter alphabet) is checked before throttling so strangers cannot block the owner.
- A second program started on the same folder (such as `household-admin mcp`) reuses the waiting code instead of overwriting it.
- The code files are deleted as soon as the password is set.

## Host, Origin, and CSRF protection (DNS rebinding)

- **Allowed origins** contain only the advertised mDNS names, this host's own IP addresses (`localhost`, `127.0.0.1`, and its LAN addresses when listening on the network), and any explicit `--allow-origin` entries. Nothing else is added.
- Mixing `http://<host>` and `https://<host>` for the same host is refused at startup so `Secure` cookie protection cannot be dropped silently.
- **Foreign `Host` headers** are refused with HTTP `421` (`wrong_host`), both on the main server and on the port-80 HTTPS guide server. Malformed headers or bare line breaks return `400`.
- **Cross-site requests** are blocked by `Origin` checking, `Sec-Fetch-Site` checking (for browsers that send it on HTTPS/localhost origins), and a per-session `X-CSRF-Token` required on every state-changing `POST`.
- **Content-Security-Policy** locks scripts, styles, images, connections, manifests, and workers to `'self'`, and sets `frame-ancestors 'none'`.

## No plain HTTP on the home network

Plain HTTP beyond loopback is refused (`--plain-lan` and `bind != loopback` with `tls = "off"` are rejected).

If TLS is absent on any network path (for example behind a misconfigured proxy), **anyone who can observe or tamper with traffic can act as the owner** and capture:

- the admin password when you sign in or set it,
- the session cookie while you are signed in (allowing them to act as the owner for up to 12 hours),
- any bearer token created or shown on the page,
- any satellite device key returned by `satellites.redeem`,
- API keys entered on the Models screen, and
- every household setting and activity record viewed or changed on the page.

`Sec-Fetch-Site` is **not** sent by browsers to plain-HTTP LAN names and is not relied on there.

### Cookies

- Over HTTPS (or behind a TLS-terminating proxy configured with `--allow-origin https://...` and `--proxy <ip>`), session cookies use `__Host-` and `Secure` alongside `HttpOnly`, `SameSite=Strict`, and `Path=/`.
- `__Host-` cookie values are **never** accepted over plain HTTP, and sessions opened over HTTPS are refused if presented over plain HTTP.
- Note: RFC 6265 cookies do not isolate by port, so another web service on the exact same host name or IP address receives this cookie.

## Self-signed TLS on the home network

To serve on the home network directly, configure `bind = "0.0.0.0"` and `tls = "self-signed"` (or run with `--host 0.0.0.0 --self-signed`). This generates an EC P-256 certificate in `admin/tls-cert.pem` (`0644`) and private key in `admin/tls-key.pem` (`0600`) covering the advertised names and current addresses.

- The certificate is **reused** across restarts when ephemeral addresses (DHCP, docker bridges, temporary IPv6) change, as long as the primary advertised names remain covered, the certificate is valid, and the key file is private (no group/other permission bits, not a symlink) and matches the certificate.
- A loose-mode, symlinked, expired, unreadable, or mismatched key/cert pair is regenerated.
- Because the certificate is self-signed, browsers warn ("Your connection is not private" / "Potential security risk"). **Compare the SHA-256 fingerprint shown by your browser with the fingerprint printed by `household-admin code` in a shell on the host** (also shown at startup). The web page itself **never** displays a certificate fingerprint, because an impostor server would display its own.
- When TLS listens on a port other than 443, port 80 serves **only** a static HTML guide page pointing to `https://` with no session, no cookies, and no scripts.

You can also supply your own certificate and key (`--tls-cert` and `--tls-key`) or keep `household-admin` on `127.0.0.1` behind a TLS proxy (such as `tailscale serve`) with `allow_origin = "https://<name>"` and `proxy = "127.0.0.1"`.

## Service user, isolation, and root helper

The systemd installation runs `household-admin` as its own unprivileged system user (`onmysayso-admin`, shell `/usr/sbin/nologin`):

- **`/etc/onmysayso` stays `root:root`:** `onmysayso-admin` never owns `/etc/onmysayso`, `household.json`, `secrets.env`, or `core.env`, and cannot read, unlink, rename, or plant symlinks there.
- **Working folder:** `onmysayso-admin` works inside its own `StateDirectory=onmysayso-admin` (`/var/lib/onmysayso-admin`, `StateDirectoryMode=0700`), created by systemd without `chown_tree` or path-based `chown` in the installer.
- **No applying from the page:** there is no polkit rule and no systemd unit for applying settings. Only root in a real terminal (TTY on stdin and stdout) runs `sudo /usr/local/bin/onmysayso-admin-apply` (installed from `deploy/household-admin/onmysayso-admin-apply.py`):
  - Reads all draft inputs into memory once using `dir_fd` + `O_NOFOLLOW` + `O_NONBLOCK`, refusing symlinks, pipes/non-regular files, hard links (`nlink != 1`), unexpected owners, oversized files (>1 MiB) or total size (>8 MiB), or too many policies/satellites (>128 each). Deeply nested JSON is caught cleanly without writing.
  - Merges `secrets.env` by name from a closed allowlist of documented key names (plus non-forbidden names already in root-owned `/etc/onmysayso/household.json`, never expanded by draft `household.json`). Loader/runtime/tool variables (`LD_*`, `PYTHON*`, `GIT_*`, `CURL_*`, `REQUESTS_*`, `LUA_*`, `LISTEN_*`, `PATH`, `CORE_DEVICE_TOKEN`, ...) are always refused. Key deletions in `admin/deleted-keys.json` are consumed when applied.
  - Never deletes files in `/etc/onmysayso` that the page never saw; only files recorded in `admin/deleted-files.json` (or previously synced base hashes) with a matching content hash are removed.
  - Resolves relative `policy.dir = "policies"` to `/etc/onmysayso/policies` so the core running under `LoadCredential=household.json:...` finds its scripts.
  - Runs the core's own config loader (`load_config`) as an unprivileged user (`nobody`, `extra_groups=[]`) with placeholder values instead of real keys, inside a private `0700` staging directory written as root first and handed over only after all files are written and closed (safe under `UMask=0077` and against symlink races), with `start_new_session=True`, `stdin=DEVNULL`, and a 512 MiB memory limit (`RLIMIT_AS`).
  - Compares differences by tuple path with type and value (`true` vs `1`), quotes names containing characters outside `[A-Za-z0-9_-]` with JSON escaping, refuses unknown keys at the top level and in every section where the core knows its keys before showing anything, refuses invalid UTF-8 and non-matching names when reading, prints EVERY difference old -> new in full (including MCP `env` values and unified diffs for policies and satellites), escaped to plain printable ASCII (never shortened; values/lines over 500 chars or more than 200 changed lines are refused so they are changed in smaller steps); values of secret fields are never printed (only `set`, `changed`, `removed`). Prints the number of changes first, puts addresses, commands, devices, rights, keys, satellites and policies last right above the question, and marks changes root made meanwhile (including settings root added that the page lacks) as conflicts. Then requires typing `yes`.
  - Takes an exclusive lock (`.onmysayso-apply.lock`, also for `--refresh-page`, which asks before overwriting an unapplied draft), keeps the last 10 backups in `/etc/onmysayso/.onmysayso-backups` (mode `0700`, none when nothing changed, readable up to the full escaped size of what may be applied, skipping unreadable backups when listing), writes atomically, rolls back on `BaseException` (including Ctrl-C), supports `--undo` through the same diff and confirmation prompt, refreshes the page folder by running as the page user with `start_new_session=True` (never by `chown`; reports `"Applied, but the page could not be updated: ..."` and still asks about the restart if refreshing fails), and asks before restarting `onmysayso-core.service`.
- **Drafts vs. in use:** every screen shows a banner (`Saved here, not in use yet. To use it, run this on the machine: sudo onmysayso-admin-apply`), without a copy button (a person types it: a page that was taken over could copy another command), while drafts differ from the last applied stamp (**type** the command yourself rather than pasting it from the page). "In use" requires a full 64-character SHA-256 stamp (covering household, policies, satellites, and `secrets.env`) written by the helper AND `onmysayso-core.service` having started with the same kernel boot id and a monotonic timestamp at or after the stamp (never by wall clock).
- **Capabilities and hardening:** `CapabilityBoundingSet=CAP_NET_BIND_SERVICE` and `AmbientCapabilities=CAP_NET_BIND_SERVICE` only, `NoNewPrivileges=yes`, `ProtectSystem=strict`, `ReadWritePaths=${data_dir}`, `ProtectHome=yes`, `PrivateTmp=yes`, `PrivateDevices=yes`, `ProtectKernelTunables=yes`, `ProtectKernelModules=yes`, `ProtectControlGroups=yes`, `RestrictSUIDSGID=yes`, `LockPersonality=yes`, `RestrictRealtime=yes`, `RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX AF_NETLINK`, `SystemCallFilter=@system-service`, `SystemCallErrorNumber=EPERM`, `UMask=0077`, `MemoryMax=512M`, `TasksMax=128`.
- **CLI safety:** `household-admin` never imports into `core-py`, and satellite device keys are explicitly refused by the admin API.

## mDNS discovery

When listening on the LAN with `--name` not set to `off`, `household-admin` advertises the chosen name (default `sayso.local`, falling back to `sayso-2.local` if taken) plus `onmysayso.local`, and the service `_https._tcp`. Pass `--name off` (or `mdns_name = "off"` in the site file) to disable advertising.

With `zeroconf`, existing A/AAAA address records for the hostname in the cache are checked in addition to service names so another device holding `sayso.local` triggers fallback. With `avahi`, early exit of `avahi-publish-address` / `avahi-publish-service` is detected and reported instead of silently claiming success, and non-virtual network interfaces are preferred over docker/bridge interfaces.

Note that mDNS announces the host name and port to every device on the local broadcast domain. It never broadcasts passwords, codes, tokens, or certificate keys.
