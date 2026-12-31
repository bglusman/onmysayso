"""Admin API coverage for household and personal own-word lists."""

from __future__ import annotations

from admin_rig import Home, Page


def test_household_and_personal_words_roundtrip_and_hide_private_words_without_words_right(home: Home, page: Page) -> None:
    page.do("settings.set_words", {"words": ["  Pumpernickel ", "pumpernickel", "Conservatory\n"]})
    assert page.op("settings.show")["result"]["words"] == ["Pumpernickel", "Conservatory"]

    page.do("people.change", {"name": "Maya", "words": ["AxolotlDiary", "axolotldiary", "Bramblewood"]})
    maya = next(p for p in page.op("people.list")["result"]["people"] if p["name"] == "Maya")
    assert maya["words"] == ["AxolotlDiary", "Bramblewood"]

    # An app token without `words` permission must not see private speech words.
    token = page.do("admin.let_in", {"name": "Quiet reader", "words": False, "groups": []})["token"]
    reader = Page(home, token)
    maya_seen = next(p for p in reader.op("people.list")["result"]["people"] if p["name"] == "Maya")
    assert maya_seen["words"] == []

    # Clearing removes the keys cleanly and core config remains valid.
    page.do("settings.set_words", {"words": []})
    page.do("people.change", {"name": "Maya", "words": []})
    assert page.op("settings.show")["result"]["words"] == []
    assert "words" not in home.household
    assert "words" not in home.household["people"]["Maya"]
    assert home.ws.config().words == ()


def test_stt_hints_rule_choices_are_valid_in_core(page: Page) -> None:
    rules = {r["name"]: r for r in page.op("behaviour.list")["result"]["rules"]}
    assert "stt_hints" in rules
    rule = rules["stt_hints"]
    assert not rule["everyday"]  # owner-only decision
    for choice in rule["choices"]:
        res = page.op("behaviour.try", {"decision": "stt_hints", "script": choice["script"]})["result"]
        assert res["problem"] == ""
        assert all(t["error"] == "" for t in res["tries"])
