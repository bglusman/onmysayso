# Other people's work in and around this repository

The code is under [Apache-2.0](LICENSE). This page names what is not ours, or needs something that is not ours. The licences are as their
publishers state them, read by us and not by a lawyer; check them before you build a product on this.

## In this repository

| What | Where | From | Licence | Changes |
| --- | --- | --- | --- | --- |
| Sampled requests from **MASSIVE** en-US v1.1 | `evals/router_gate/recording.jsonl` (458 of 500 lines; the other 42 are ours), `tests/data/router_gate_made_up.jsonl` | Amazon Science, <https://github.com/alexa/massive>; FitzGerald et al., 2022 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | A sample. The wording is unchanged; the annotations were left out, and we added which skill we expect, the answers of a decision model and a hash. The sentences are the data set's, not our opinions |
| Eight example sentences from **Home Assistant `intents`** | `evals/massive_forms/ha_intents.py` | <https://github.com/home-assistant/intents> | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Picked by hand and written out from the templates; which skills they belong to was added |
| Recorded answers of model services | `libs/onmysayso-providers/tests/fixtures/` | Our own requests with made-up text | Ours | - |
| 13 short sound clips | `apps/ptt-demo/src/ptt_demo/clips/` | Spoken by the **Kokoro** speech model from the scripts beside them, made for this project; no recording of a person | Ours; the model is Apache-2.0 | - |
| Which OpenCode Go model speaks which protocol: a short list of name prefixes, and the session header | `libs/onmysayso-providers/src/onmysayso_providers/opencode_go.py` | The open-source **Hermes agent** (`hermes_cli/models.py`, `agent/opencode_affinity.py`), <https://github.com/NousResearch/hermes-agent> | MIT, Copyright (c) 2025 Nous Research | Adapted; the list of prefixes is taken over. [Licence text](#licence-text-of-the-hermes-agent) |
| The **Dafny** runtime for Rust | `libs/onmysayso-policy/generated/runtime/` | The Dafny authors, <https://github.com/dafny-lang/dafny> (release 4.11.0), copied out by `dafny translate rs` | MIT, Copyright (c) Microsoft Corporation and contributors. [Licence text](#licence-text-of-the-dafny-runtime) | None |
| Icons | `apps/household-admin/src/household_admin/static/icons/` | Drawn for this project | Ours | - |

There are no fonts in this repository: the pages use what the system has. There is no wake word model either, see below.

## Needed or downloaded when you use it

The installer and the instructions fetch these from their publishers. They are not in this repository.

| What | Used for | Licence |
| --- | --- | --- |
| sherpa-onnx and its model `kws-zipformer-gigaspeech-3.3M` | wake phrase of `local-satellite` | Apache-2.0 |
| Silero VAD | hearing that somebody speaks | MIT |
| Whisper models through `wyoming-faster-whisper` | speech to text on a processor | MIT |
| Piper voices through `wyoming-piper` | speech | Each voice has its own terms, some without commercial use: read the card of the voice |
| Qwen3-ASR, Cohere Transcribe (MLX conversions) | speech to text on Apple silicon | See the card of each model |
| Chatterbox, Chatterbox Turbo | speech | MIT |
| Qwen3-TTS | speech | Apache-2.0 |
| Kokoro | last fallback of the demo | Apache-2.0 |
| Breeze-TTS-2 | speech, only when you say `personal_use = true` | **No commercial use** |
| ReDimNet2 | telling voices apart | MIT; trained on VoxCeleb, a set of public recordings of well-known people |
| Smart Turn v3 (Pipecat) | hearing that a sentence is over; only measured so far | BSD-2-Clause |
| VoxTurn | the same, optional | **CC BY-NC 4.0: no commercial use** |
| The chat model of `deploy/llama-server` (Qwen) | a small first model | See the card of the model |
| ESPHome, Home Assistant Voice PE and Satellite1 firmware | the devices | Their own licences |
| Rust and rustup; the crates PyO3, `num`, `itertools`, `once_cell` and what they need; `maturin` | compiling the permission rules (`libs/onmysayso-policy`). Versions and checksums of the crates are in its `Cargo.lock` | MIT or Apache-2.0 (`unicode-ident` also Unicode-3.0; `target-lexicon` Apache-2.0 with the LLVM exception) |
| LiveKit server and client, Tuwunel, `lk-jwt-service` | calls | Apache-2.0, or their own |

Python packages and their exact versions are in `uv.lock`. A model that you point the assistant to, hosted or local, comes with its own terms.

## Only measured

`docs/eval/` has figures made with public recordings and texts. None of them is included: MUSAN and DEMAND (CC BY 4.0), SLURP (text
CC BY-NC 4.0), SIAK and SpeechOcean762 (see their pages).

## Left out because nobody can say where it came from

- **Three wake word models** ("Okay Say So", "Hey Say So", "On My Say So") for the ESPHome firmware: their training was not written down.
  [`deploy/voice-pe-firmware/README.md`](deploy/voice-pe-firmware/README.md) says how to get or train one.

## Licence text of the Hermes agent

For the part named in the table above:

```text
MIT License

Copyright (c) 2025 Nous Research

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Licence text of the Dafny runtime

```
Dafny

Copyright (c) Microsoft Corporation

All rights reserved.

MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the ""Software""), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED *AS IS*, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## Adding something

When you add something that is not yours, add a line here: what, where from, which licence, what you changed. If you cannot say, leave it out.
