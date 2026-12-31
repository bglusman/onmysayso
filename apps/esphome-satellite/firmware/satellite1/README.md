# Satellite1 (FutureProofHomes)

**Not yet run on a real device.** Checked so far: these settings compile (ESPHome 2026.10.2, firmware v0.3.0), and this program passes
its tests against a simulated Satellite1. If you have one, please tell us how it goes.

## Try the firmware it comes with first

It should work as it is. You do not need anything from this folder.

1. Set the device up by [its maker's instructions](https://docs.futureproofhomes.net), and update it to v0.3.0 or newer. Get it on
   your Wi-Fi, but do not add it to Home Assistant. If you already have, delete it there while the device is on: one program at a time
   can use its voice, and Home Assistant takes away the encryption key it gave the device. (To keep both, disable it there instead. Its
   key is in Home Assistant's `.storage/esphome.encryption_keys`; put it in `VOICE_DEVICE_KEY` and uncomment `key_env` in step 2.)
2. Follow "Set up" in [this program's README](../../README.md), with `host = "satellite1-xxxxxx.local"`. Its wake words are
   `hey_jarvis` and `okay_nabu`.
3. `uv run esphome-satellite check`, then `uv run esphome-satellite run`.

Until something gives the device a key (Home Assistant does), what it hears crosses your network unencrypted.

## Or build it with a key of your own

`satellite1.yaml` is the maker's v0.3.0 firmware plus an encryption key and a password for updates over the network. It has no online updates and logs less. In this folder:

```
uv tool install esphome==2026.10.2
[ -f secrets.yaml ] || for k in api_key ota_password; do echo "$k: \"$(openssl rand -base64 32)\""; done > secrets.yaml   # keep it, and never commit it
esphome run satellite1.yaml                                       # with the device on USB
```

The first build downloads about 2 GB. Then put the value of `api_key` from `secrets.yaml` in the environment
variable `VOICE_DEVICE_KEY`, and uncomment `key_env` in this program's settings. If the device is not on your Wi-Fi
afterwards, set it up again the way its maker describes. On a Mac, if the build stops at `unknown type name 'atomic_uint'`, a
`CPATH` setting is in the way: `env -u CPATH -u CPLUS_INCLUDE_PATH esphome run satellite1.yaml`.

**Back to the original:** install the maker's own release from their site, over USB.

## What to tell us

- Does it wake, hear you, answer out loud, and listen again after an answer?
- Do "stop", the action button and the mute switch work while it speaks and while it listens?
- How far away does it still hear you, and with music playing?
- Anything after which it stops answering, with the last lines of this program's output. Leave out what was said at home.

Not used yet: its presence radar, its other sensors, and its lights beyond what the firmware does by itself.
