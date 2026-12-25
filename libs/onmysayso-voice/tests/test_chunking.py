from onmysayso_voice.chunking import clause_chunks


def _toks(s: str) -> list[str]:
    return [s[i:i + 3] for i in range(0, len(s), 3)]


def test_splits_on_clauses_and_first_chunk_is_short():
    out = list(clause_chunks(_toks("Sure, turning on the kitchen light. Anything else?")))
    assert out == ["Sure,", "turning on the kitchen light.", "Anything else?"]


def test_decimal_not_split():
    out = list(clause_chunks(_toks("It is 3.5 degrees outside today, and clear.")))
    assert out[0].startswith("It is 3.5 degrees")


def test_flushes_unterminated_tail_and_empty():
    assert list(clause_chunks(["no punctuation here"])) == ["no punctuation here"]
    assert list(clause_chunks([])) == []


def test_abbreviations_are_not_clause_ends():
    out = list(clause_chunks(_toks("Use a citrus fruit, e.g. a lemon or Dr. Smith's lime, for flavor today.")))
    assert not any(c.endswith(("e.g.", "Dr.")) for c in out)
