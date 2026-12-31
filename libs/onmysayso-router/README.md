# onmysayso-router

The fast path: decide whether a turn belongs to a skill (timer, office light, weather, ...) and extract its
parameters, or hand it to the agent. Depends on onmysayso-providers (hosted Jev decisions).

## Public API
- `onmysayso_router.route`: `decide(scores, threshold, ambiguity_gap)`, `extract_params(skill, text)`,
  `timer_intent`, `underspecified_hint`, `SoftmaxHead` (classifier head), `RouteResult`, `Router`, local routers
  `EmbedRouter`, `SmallLLMRouter`, `OpenAISmallLLMRouter`, and `JevRouter` (OpenRouter Jev).
- `onmysayso_router.hosted`: `DecisionsRouter`, `GoDecisionsRouter` (OpenCode Go `/systemone` + head),
  `StructLLMRouter`, `Budget` (spend cap).
- `onmysayso_router.hedged`: `HedgedRouter` (hosted raced against local, finals only; `route(text, private=)`),
  `Routed`, `scores_brief`.
- `onmysayso_router.factory`: `make_hosted_router()` (Jev + head, dev answers cached), `make_local_router()` and
  `FallbackRouter` (the demo's and the HA voice shim's router wiring).
- `onmysayso_router.intents`: `load()` (dev/test intents), `score`, `sweep`, `params_match`, `prefix`.
- `onmysayso_router.anyjev`, `.laya`, `.duplexjev`: experiment routers (vendor venvs or the DuplexJev server).

## Standalone
```
git clone --filter=blob:none --sparse https://github.com/bglusman/onmysayso.git && cd onmysayso
git sparse-checkout set libs/onmysayso-router libs/onmysayso-providers
uv run --package onmysayso-router pytest libs/onmysayso-router/tests
```

From a full checkout: `./scripts/check --lib onmysayso-router`.
