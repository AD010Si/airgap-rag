from airgap.retrieve import index_text, rrf, tokenize


def test_tokenize_keeps_codes_and_parts():
    t = tokenize("What is the 9-line MEDEVAC in FM 3-08?")
    assert "9-line" in t and "line" in t and "3-08" in t and "medevac" in t
    assert "what" not in t and "the" not in t


def test_rrf_rewards_agreement():
    a = [(1, 9.0), (2, 8.0), (3, 7.0)]
    b = [(3, 0.9), (1, 0.8), (4, 0.7)]
    fused = [i for i, _ in rrf(a, b)]
    assert fused[0] == 1 and set(fused) == {1, 2, 3, 4}
    assert fused.index(3) < fused.index(2)     # in both lists beats ranked once


def test_index_text_header():
    c = dict(doc="FM 3-08", chapter="Chapter 4", section="EVACUATION REQUEST", term=None, text="Body.")
    assert index_text(c) == "FM 3-08 | Chapter 4 | EVACUATION REQUEST\nBody."
    assert index_text(c, header=False) == "Body."
