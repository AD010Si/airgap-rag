from airgap.answer import REFUSAL, build_prompt, parse_answer

P = [dict(cite="FM 3-08, para 4-117", chapter="Chapter 4", section="EVACUATION REQUEST", text="The 9-line ..."),
     dict(cite="FM 6-99, p. A-114", chapter="Appendix A", section="9-LINE", text="REPORT NUMBER: M030")]


def test_prompt_numbers_passages_with_citations():
    m = build_prompt("What report number?", P)
    assert m[0]["role"] == "system" and REFUSAL in m[0]["content"]
    assert "[1] (FM 3-08, para 4-117 | Chapter 4 | EVACUATION REQUEST)" in m[1]["content"]
    assert "Question: What report number?" in m[1]["content"] and m[1]["content"].endswith("Answer:")


def test_parse_answer_maps_markers_and_flags_bad_ones():
    refused, cites, bad = parse_answer("It is M030 [2]. It is also used for CASEVAC [1][2][7].", P)
    assert not refused and cites == ["FM 6-99, p. A-114", "FM 3-08, para 4-117"] and bad == [7]


def test_parse_refusal():
    assert parse_answer("NOT IN DOCUMENTS", P)[0]
    assert parse_answer("Not in documents.", P)[0]
    assert not parse_answer("The passages say ... not in documents for X, but [1] says ...", P)[0]


def test_parse_comma_lists():
    assert parse_answer("Area, mobile and retrograde [1, 2].", P)[1] == ["FM 3-08, para 4-117", "FM 6-99, p. A-114"]
