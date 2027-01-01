"""Admin API coverage for household and personal own-word lists."""

from __future__ import annotations

import json

from admin_rig import Home, Page

from household_admin.files import HIDDEN


def test_household_and_personal_words_roundtrip_and_hide_private_words_without_words_right(home: Home, page: Page) -> None:
    page.do("settings.set_words", {"words": ["  Pumpernickel ", "pumpernickel", "Conservatory\n"]})
    assert page.op("settings.show")["result"]["words"] == ["Pumpernickel", "Conservatory"]

    set_ans = page.do("people.change", {"name": "Maya", "words": ["AxolotlDiary", "axolotldiary", "Bramblewood"]})
    assert "AxolotlDiary" not in json.dumps(set_ans) and "Bramblewood" not in json.dumps(set_ans)
    assert HIDDEN in json.dumps(set_ans["changes"], ensure_ascii=False)

    maya = next(p for p in page.op("people.list")["result"]["people"] if p["name"] == "Maya")
    assert maya["words"] == ["AxolotlDiary", "Bramblewood"]

    # History hides private words even from the owner.
    hist_owner = json.dumps(page.op("history.list"), ensure_ascii=False)
    assert "AxolotlDiary" not in hist_owner and "Bramblewood" not in hist_owner
    assert HIDDEN in hist_owner

    # settings.text and settings.export hide private words; settings.write_text preserves them.
    raw_text = page.op("settings.text")["result"]["text"]
    assert "AxolotlDiary" not in raw_text and "Bramblewood" not in raw_text
    assert json.loads(raw_text)["people"]["Maya"]["words"] == HIDDEN
    exported = json.dumps(page.op("settings.export"))
    assert "AxolotlDiary" not in exported and "Bramblewood" not in exported
    edited = json.loads(raw_text)
    edited["language"] = "German"
    page.do("settings.write_text", {"text": json.dumps(edited)})
    assert home.household["people"]["Maya"]["words"] == ["AxolotlDiary", "Bramblewood"]
    assert home.household["language"] == "German"
    bad_raw = json.loads(raw_text)
    bad_raw["people"]["Maya"]["words"] = [HIDDEN]
    assert "hidden value" in page.refused("settings.write_text", {"text": json.dumps(bad_raw)})["message"]
    # Also refuse when the hidden placeholder list has the same length as the current words list.
    bad_same_len = json.loads(raw_text)
    bad_same_len["people"]["Maya"]["words"] = [HIDDEN, HIDDEN]
    assert "hidden value" in page.refused("settings.write_text", {"text": json.dumps(bad_same_len)})["message"]
    # Also refuse saving the hidden placeholder directly as a word.
    assert page.refused("people.change", {"name": "Maya", "words": [HIDDEN]})["message"]

    # An app token without `words` permission must not see private speech words anywhere.
    token = page.do("admin.let_in", {"name": "Quiet reader", "words": False, "groups": ["people"]})["token"]
    reader = Page(home, token)
    maya_seen = next(p for p in reader.op("people.list")["result"]["people"] if p["name"] == "Maya")
    assert maya_seen["words"] == []
    assert "AxolotlDiary" not in json.dumps(reader.op("history.list"))

    # Clearing via an app that may change people (without `words` right) never leaks old words in look or done answers.
    look_ans = reader.op("people.change", {"name": "Maya", "words": []}, look=True)
    assert "AxolotlDiary" not in json.dumps(look_ans) and "Bramblewood" not in json.dumps(look_ans)
    clear_ans = reader.do("people.change", {"name": "Maya", "words": []})
    assert "AxolotlDiary" not in json.dumps(clear_ans) and "Bramblewood" not in json.dumps(clear_ans)
    assert "AxolotlDiary" not in json.dumps(reader.op("history.list"))

    # Removing a person who has private words also never reveals them in the answer or history.
    page.do("people.change", {"name": "Theo", "words": ["QuokkaSecret"]})
    remove_ans = page.do("people.remove", {"name": "Theo"})
    assert "QuokkaSecret" not in json.dumps(remove_ans)
    assert "QuokkaSecret" not in json.dumps(page.op("history.list"))
    page.do("history.undo", {"id": remove_ans["id"]})

    # Clearing removes the keys cleanly and core config remains valid.
    page.do("settings.set_words", {"words": []})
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
