# Household simulation

Run `uv run python -m evals.household.run --output PATH` from a Git checkout. This starts an isolated real Python gateway and uses the Matrix agent's CoreBrain and the shared VoiceCore. The transport, speech, assistant model and Home Assistant are synthetic. The harness checks access ceilings, memory isolation, off-record persistence, timers, game and learning controls, demotion, concurrent speakers and interruption. It does not validate Matrix networking, real ASR, speaker recognition or audible playback.

For model-generated simulated users, supply `--model-url http://127.0.0.1:PORT/v1 --model MODEL` and, if needed, `--model-key-env NAME`. The local model generates utterances for adult, child and restricted visitor scenarios. The deterministic assistant fake cannot assess their semantic quality. An unlisted guest is separately checked for identification refusal. Outputs contain case results and the Git revision and dirty flag. Run before each real call from a clean checkout matching the deployed SHA. Use paced audio and the latency report for measurements.

The harness reuses the isolated core process fixture from the LiveKit agent tests. It never connects to the household's live HA or Matrix services.
The repository gate runs the scripted simulation. Model-generated users require an explicitly configured local model and are run before live calls. Redirects and proxy use are disabled for the local model endpoint.

Historical result files from the integration rehearsal were removed because they described an earlier checkout.
Generate fresh reports with `--output` outside the repository and inspect the recorded commit, dirty flag and
explicit capability overrides before comparing results.
