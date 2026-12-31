# deploy/livekit

Generic templates for the LiveKit voice component (server, room agent, optional LLM shim). No site values live
here: copy `apps/livekit-agent/config.example.toml` to your own site directory, fill it in, and render.

```
python deploy/livekit/render.py SITE.toml OUTDIR    # writes docker-compose.yaml and livekit.yaml
```

Then on the Docker host: put `OUTDIR` and `SITE.toml` (as `site.toml`) in one directory, create `server.env`, `agent.env` and
`shim.env` (mode 0600; `shim.env` may be empty) holding the secrets `component.toml` lists for each file (plus `CORE_GATEWAY_TOKEN` in `agent.env` when using the default `brain = "core"`; `onmysayso doctor` reads that manifest and checks the stack, read-only), and `docker compose up -d`. Build the agent image from the repo root with
`docker build -f deploy/livekit/Dockerfile -t <your agent_image> .`. Pin the LiveKit server image by digest.

## Modes

- LAN (default): clients and the agent reach the server on the LAN address; TURN is off.
- Remote (`[remote] enabled = true`): clients outside the house. The server then also needs TURN/TLS on a hostname
  and trusted certificate you control, and an edge route for signalling (HTTPS/WSS) and media (UDP range, TCP 7881 or
  TURN on 443). Those are not templated yet; the switch only changes the URL that tokens and clients carry.

## Encryption

Rooms are end-to-end encrypted by default (shared key `LIVEKIT_E2EE_KEY`, held by clients and the agent; the server
container never loads it: it gets only `server.env`). A room listed in `[e2ee] plaintext_rooms` opts out, and only identities in `plaintext_identities` are
minted tokens for it. Remote mode refuses any plaintext room. Signalling is not end-to-end encrypted either way. The shared key covers media only, so in an
encrypted room the agent turns off its transcript and text streams (`lk.transcription`); the browser page refuses to join
without a key unless you tick its plaintext box. `agent_image` is a local build tag and is not checked; `render.py`
refuses only a server image not pinned by a full digest.

Limitation: encryption is enforced only on the agent's and the probe's own joins. The server does not enforce it and a
token carries no encryption policy, so a client that joins an encrypted room without the key (the browser page needs an
explicit tick to do so) is not stopped by the server, and an unencrypted participant's own audio is not protected.

## The LLM endpoint

`[llm] base_url` must be on the house network (a loopback, private or CGNAT 100.64.0.0/10 IP, `localhost`, a `.local` name or a single-label
compose service name; names are judged by shape, with no DNS lookup). Anything else is refused at start, because every
room transcript would go to that host and bypass the shim's room rules (a room runs read-only skills, routes locally and
logs no words). Set `[llm] allow_hosted_llm = true` (or `LIVEKIT_AGENT_LLM_ALLOW_HOSTED_LLM=true`) only if you mean it.
`[deploy]` values are written into YAML unquoted, so `render.py` accepts only plain values (letters, digits and
`. _ : / @ + = ~ -`).

## Browser access

Microphone access (`getUserMedia`) and the E2EE worker need a secure context: `https://` (or `localhost`). Serve the
client page over HTTPS (for example your tailnet's certificate); plain `http://<lan-ip>` will not get the microphone.

Example with Tailscale (replace `NAME` with your node's tailnet DNS name; certificates must be enabled for the tailnet):

```
docker compose --profile client up -d client          # page on 127.0.0.1:CLIENT_PORT, SDK files in ./client
tailscale serve --bg --https=443  http://127.0.0.1:CLIENT_PORT      # https://NAME/
tailscale serve --bg --https=8443 http://127.0.0.1:7880             # wss://NAME:8443 (LiveKit signalling)
```

Then open `https://NAME/#url=wss://NAME:8443&token=...` (and `&key=...` for E2EE rooms, or enter the key on the page). Media (UDP) still goes directly to the host's LAN address, so
the browser must be on the LAN; over the tailnet it needs the remote mode (TURN) described above.

## The multi-speaker core engine (default)

`[agent] engine = "core"`, the default, runs the transport-neutral voice core instead of the LiveKit `AgentSession`: every participant is
heard (not one), replies are spoken one at a time, and the speaker's account ceiling comes from `[participants]`
(`adults`, `teens`, `children`, `shared`; an identity not listed is restricted). Other `[agent]` keys for it:
`echo_guard_ms` (default 300: the mic stays muted this long after a reply was heard) and `playout_timeout_s` (default 30: a
reply still playing after this long is cut so it cannot hold the one voice). It uses a plain energy VAD; set `engine = "session"`
(with `brain = "shim"`) for the LiveKit `AgentSession`. The default brain is the household core and needs a `[core]` section (see `apps/livekit-agent/config.example.toml` and
[docs/matrix-voice-operations.md](../../docs/matrix-voice-operations.md)). With `brain = "shim"`, a room request without a profile is `unknown` at the shim (see `apps/ha-voice-shim/README.md`).
