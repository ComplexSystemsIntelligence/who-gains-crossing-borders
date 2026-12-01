"""Collaboration-type coding of a work from its compact authorship list.

Types (mutually exclusive):
  SOLO  one byline author (whatever the number of affiliations);
  INST  two or more authors and one institution shared by every affiliated author;
  DOM   two or more authors, no shared institution, one country shared by all;
  INTL  no country is shared by all authors with a known country;
  UNK   too little affiliation evidence to decide.

The strict rule for INTL needs a contrast *between* authors: a single author
with affiliations in two countries does not make a paper international.
Authors without any country are ignored for the INTL test (they cannot restore
a shared country), but a paper that looks domestic on the known authors while
other authors have no country is flagged as incomplete (`inc`).
"""
SOLO, INST, DOM, INTL, UNK = "SOLO", "INST", "DOM", "INTL", "UNK"


def author_countries(a):
    cs = set(c for c in (a[5] or []) if c)
    cs.update(i[1] for i in a[4] if i[1])
    return cs


def author_institutions(a, use_lineage=True):
    s = set()
    for i in a[4]:
        if i[0]: s.add(i[0])
        if use_lineage: s.update(l for l in (i[3] or []) if l)
    return s


def classify(au, use_lineage=True):
    """Return (type, incomplete_flag, n_authors, n_known_country_authors)."""
    n = len(au)
    if n == 0:
        return UNK, True, 0, 0
    if n == 1:
        return SOLO, False, 1, int(bool(author_countries(au[0])))
    csets = [author_countries(a) for a in au]
    known = [c for c in csets if c]
    if not known:
        return UNK, True, n, 0
    shared_c = set.intersection(*known)
    if not shared_c and len(known) >= 2:
        return INTL, len(known) < n, n, len(known)
    inc = len(known) < n
    if len(known) < 2 and inc:
        return UNK, True, n, len(known)
    isets = [author_institutions(a, use_lineage) for a, c in zip(au, csets) if c]
    isets = [s for s in isets if s]
    if isets and len(isets) == len(known) and set.intersection(*isets):
        return INST, inc, n, len(known)
    return DOM, inc, n, len(known)


def inclusive_international(ncountry):
    """Database-style rule: more than one country anywhere on the paper."""
    return bool(ncountry and ncountry > 1)
