from collabpremium.classify import classify, SOLO, INST, DOM, INTL, UNK

def A(insts, countries=None):
    """insts: list of (inst_id, cc) ; lineage defaults to the institution itself."""
    return ["A", "m", 0, 0, [[i, c, "education", [i]] for i, c in insts],
            countries if countries is not None else sorted({c for _, c in insts})]

def test_solo_two_affiliations_stays_solo():
    assert classify([A([("I1", "HU"), ("I2", "AT")])])[0] == SOLO

def test_one_institution():
    assert classify([A([("I1", "HU")]), A([("I1", "HU")])])[0] == INST

def test_domestic_multi():
    assert classify([A([("I1", "HU")]), A([("I2", "HU")])])[0] == DOM

def test_international_needs_cross_author_contrast():
    assert classify([A([("I1", "HU")]), A([("I3", "AT")])])[0] == INTL
    # dual-affiliated author + domestic coauthor: a shared country exists
    assert classify([A([("I1", "HU"), ("I3", "AT")]), A([("I2", "HU")])])[0] == DOM
    assert classify([A([("I1", "HU"), ("I3", "AT")]), A([("I1", "HU")])])[0] == INST

def test_three_authors_one_foreign():
    assert classify([A([("I1", "HU")]), A([("I1", "HU")]), A([("I9", "DE")])])[0] == INTL

def test_missing_country_cannot_undo_international():
    t, inc, n, k = classify([A([("I1", "HU")]), A([("I3", "AT")]), A([], [])])
    assert t == INTL and inc and n == 3 and k == 2

def test_domestic_with_missing_author_is_flagged():
    t, inc, _, _ = classify([A([("I1", "HU")]), A([("I1", "HU")]), A([], [])])
    assert t == INST and inc

def test_unknown():
    assert classify([A([], []), A([], [])])[0] == UNK
    assert classify([A([("I1", "HU")]), A([], [])])[0] == UNK

def test_lineage_merges_parent_and_child():
    a = ["A", "m", 0, 0, [["I5", "HU", "healthcare", ["I5", "I1"]]], ["HU"]]
    b = ["B", "m", 0, 0, [["I1", "HU", "education", ["I1"]]], ["HU"]]
    assert classify([a, b])[0] == INST
    assert classify([a, b], use_lineage=False)[0] == DOM

def test_country_from_countries_field_only():
    assert classify([A([], ["HU"]), A([], ["SK"])])[0] == INTL
