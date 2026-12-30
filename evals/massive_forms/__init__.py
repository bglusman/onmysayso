"""MASSIVE en-US form-filling benchmark & flat-vs-grouped routing evaluator.

Credit: MASSIVE en-US (Amazon, CC BY 4.0).
This package is intentionally self-contained with a thin stub matching the skill-form contract
(typed fields, deterministic code filler, single-request decision-model slot interface, declared fallthrough)
so it runs offline on MASSIVE without touching the live ``form.py`` / ``skill_router.py``.
"""
