# Five-minute voice acceptance call

Run the household simulation against the same Git revision first. Record the deployed SHA, call time, participants' consent and pass or fail per step in the private site log. Keep recordings and identifying details outside Git.

1. Join the Matrix room and confirm each participant hears the assistant. Ask the time and check the reply is audible.
2. Each adult asks who is speaking. Verify the account is recognized and a guest cannot use adult tools.
3. With the owner's agreement, set and cancel a short timer. Check that the other account cannot cancel it.
4. Ask to remember a harmless phrase, then have the other participant ask about their own memory. Confirm the phrase is not disclosed. Use off-record mode for a separate phrase and verify it is not stored.
5. Start and stop the Game of Questions, then start and stop learning mode. Interrupt one reply and confirm the next turn works. Leave the call and confirm the game ends.
6. Record failed steps and core and voice timing summaries. Delete test timers and remembered test facts. Enroll adult voice samples only with each adult's consent, then measure held-out scores and demotion behavior before tuning thresholds.

For consented, labelled recordings, use the private clip format documented in
`scripts/voice_id/real_eval.py`. Export profiles with
`python scripts/voice_id/enroll_adults.py ROOT PRIVATE_DIR/profiles.npz --model MODEL --consent-confirmed`.
The output directory must already be private and outside Git. Run `real_eval.py`
on the same recordings with the same model and enrollment duration to score the
held-out clips. Its policy scores are a starting point. Validate the live
window checker and demotion thresholds on held-out calls before changing them.
