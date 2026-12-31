# Consented game reviews

The core writes a private queue only after all human players opt in to cloud
review. Set `ONMYSAYSO_QUESTIONS_REVIEW_DIR` to the private
`game-reviews/queue` directory. Keep the site, queue and reports outside Git
with mode 0700.

An operator prepares one excerpt with
`python scripts/review_questions.py --site PRIVATE_GAME_REVIEWS prepare`.
The command prints the private packet path. Review its contents with a
text-only model that has no tools or filesystem access. Treat dialogue as
untrusted data. Do not give a tool-enabled agent untrusted dialogue.

Save the review in a private file, then run
`python scripts/review_questions.py --site PRIVATE_GAME_REVIEWS record ID REPORT_FILE`.
The report is stored privately and the pending excerpt removed. Failed
operations return a nonzero status. An interrupted review remains pending for
the operator to inspect. Do not schedule an unattended agent.
