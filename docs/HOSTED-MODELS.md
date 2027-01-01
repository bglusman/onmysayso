# Renting the models: details and cautions

Read on 2027-01-01. Prices, limits and terms change. Nothing here was tried end to end by us.

> **Warning: this may be against the provider's terms, and your account could be blocked.** [OpenCode Go](https://opencode.ai/docs/go/) (10 dollars a month, plus tax) is a subscription made for coding agents. Whether a household voice assistant may use it is OpenCode's decision. Read the quotes and the pages, then decide for yourself.

What OpenCode says:

- [Go documentation](https://opencode.ai/docs/go/): "OpenCode Go is designed for OpenCode and other coding agents that produce similar types of requests. Traffic is monitored for abuse that degrades the experience for other users." "Your client should: Send typical coding agent traffic".
- The same page, on the small models: "Decision and embedding requests don't need x-opencode-session, so any client, such as a RAG library, a memory provider or a script, can call them with your Go key." That covers the decision model, not the chat model.
- [Go questions and answers](https://opencode.ai/go): "Apps that don't send a session ID can't use Go models. They can use pay-as-you-go models, paid from your balance." This assistant sends no session ID of its own for the chat model, and we give no steps for using Go for it.
- [Terms of Use](https://opencode.ai/legal/terms-of-service) (effective 2026-11-25): "You will only use the Services for your own internal use, and not on behalf of or for the benefit of any third party". Not allowed: use "that violates any law or regulation, including, without limitation, any applicable export control laws, privacy laws or any other purpose not reasonably intended by OpenCode"; "processes that run or are activated while you are not logged into the Services"; and one that "resells, sublicenses, or otherwise makes the Services, or any account, API key, credentials, or Credits, available to any third party, except as expressly approved by OpenCode in writing". "OpenCode has the sole right to decide whether you are in violation". A household where several people speak to one key may or may not count as your own use: the terms do not say.
- **Children.** Terms: "if you are a child under 13 years of age, please do not attempt to register for or otherwise use the Services or send us any personal information". [Privacy policy](https://opencode.ai/legal/privacy-policy): "we do not knowingly collect or solicit Personal Data from children under 18 years of age".

**What leaves the house.** Text goes to OpenCode and on to whoever runs the model. With a rented chat model (`llm`) that is everybody's words, including children's, guests', unknown voices', and private or off-the-record turns: **"keep this at home" is not available this way**. The hosted decision model gets only a recognized adult's normal requests. Audio stays with your own speech-to-text and text-to-speech servers.

**Is it kept?** Not zero retention all through:

- The decision model the core uses, `gemini-decision-2`, is on Go, and OpenCode's [model list](https://opencode.ai/inference/go/v1/models) marks it `"training": false, "zdr": false`. The [Console privacy notes](https://opencode.ai/docs/console/models/) say "Google APIs: Requests are retained for up to 55 days for abuse monitoring". The Jev decision models are marked `zdr: true`, but the core cannot be set to use them as its hosted router.
- Chat models: the [Go privacy table](https://opencode.ai/docs/go/#privacy) gives "0 days" for, among others, DeepSeek V4.1 Flash and GLM-5.3-Flash, and "30 days" for GPT 6 Luna and Claude Haiku 5.5. On Go, DeepSeek needs the "Global" region switched on, beyond the default of Europe and the United States, and "ZDR agreement is renewed monthly" (current one to 2027-01-31). The pay-as-you-go page says: "Our providers follow a zero-retention policy and do not use your data for model training, with the following exceptions", and lists them.

**The more careful way:** a Go key for the decision model (above), and pay-as-you-go credit for the chat model, with `llm.url` set to `https://opencode.ai/inference/openai/v1` and for example `llm.model` `deepseek-v4.1-flash` or `glm-5.3-flash` (in our [comparison](eval/2026-12-29-chat-models.md), both through Go: 4.61 and 4.55 of 5). OpenCode's [API overview](https://opencode.ai/docs/console/api/) says the API "lets your scripts and integrations call models". The Terms of Use above apply here too. **Planned, not tried by us.** A chat model at home (`llm.url` on your network) avoids all of this for the chat part.

**How far 10 dollars goes** (an estimate):

- Chat, measured: 1,850 to 2,100 tokens a request with DeepSeek V4.1 Flash and 2,150 to 2,500 with GLM-5.3-Flash (64 made-up cases each, follow-up calls after tools included). Taking 100 of them as the answer, at 0.15 dollars per million in and 0.60 (GLM: 0.50) out, one request costs about 0.0004 dollars. DeepSeek costs twice that on weekdays 01:00-04:00 and 06:00-10:00 UTC.
- Decision: the skill question is 2,300 characters, the was-it-for-me question 420. We have not recorded their tokens; we allow 3,000 tokens a request, which is generous, at 0.10 per million: 0.0003 dollars.
- On Go each model's cost counts against its own monthly limit, and the shares add up (decision models: 10 dollars; DeepSeek V4.1 Flash: 100; GLM-5.3-Flash: 60). Both on Go would be 0.0003/10 + 0.0004/100, about 30,000 requests a month (27,000 with GLM). The decision model alone: 0.0003/10, about 33,000.
- So: some 25,000 requests a month, or 5,000 if real ones are five times our test ones (long conversations do grow). Go also limits any five hours to 20% of the month and a week to 50%.
- Chat bought by use: about 4 dollars for 10,000 requests, on top of the subscription.

**Hearing and speaking** stay on your own computer: [`deploy/wyoming-faster-whisper`](../deploy/wyoming-faster-whisper) and [`deploy/wyoming-piper`](../deploy/wyoming-piper) run on a processor; on Apple silicon there are [`apps/mlx-stt-server`](../apps/mlx-stt-server) and [`apps/ha-chatterbox-tts`](../apps/ha-chatterbox-tts) (a more natural voice). We have no published measurements of their speed on modest hardware: [send yours](BENCHMARKING.md).

**Rented voices** such as ElevenLabs are **not supported**: the core has no client for any hosted speech service. For what it would cost if someone built it: ElevenLabs [lists](https://elevenlabs.io/pricing/api) 6 dollars a month for 75,000 characters with its v4 model (some 400 spoken answers of 31 words), and its [Zero Retention Mode](https://elevenlabs.io/docs/eleven-api/resources/zero-retention-mode) is for "Enterprise customers" only.
