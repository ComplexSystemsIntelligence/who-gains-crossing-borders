"""Canonical tables from the cached OpenAlex pages.

works        one row per distinct work, with collaboration type and outcomes
author_works one row per (focal author, work): the author's own affiliation on
             that paper lies in one of the six focal countries
"""
import glob, gzip, json, os
import numpy as np, pandas as pd
from .classify import classify, author_countries, inclusive_international

FOCAL = ["HU", "CZ", "SK", "SI", "HR", "AT"]
CITE_YEARS = list(range(2012, 2027))


def iter_works(cache_dir, full_dir=None):
    """Yield each distinct work once; truncated bylines are replaced by the
    full byline from the single-work cache when it is available."""
    seen = set()
    for p in sorted(glob.glob(os.path.join(cache_dir, "*_*", "p*.jsonl.gz"))):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                w = json.loads(line)
                if w["id"] in seen:
                    continue
                seen.add(w["id"])
                w["full"] = not w["trunc"]
                if w["trunc"] and full_dir:
                    fp = os.path.join(full_dir, w["id"] + ".json.gz")
                    if os.path.exists(fp):
                        with gzip.open(fp, "rt", encoding="utf-8") as g:
                            r = json.load(g)
                        if not r.get("trunc"):
                            w["au"] = r["au"]; w["full"] = True
                yield w


def build(cache_dir, full_dir=None, focal=FOCAL):
    fset = set(focal)
    W, A = [], []
    for w in iter_works(cache_dir, full_dir):
        au = w["au"]
        ctype, inc, n_auth, n_known = classify(au)
        all_c = set()
        for a in au:
            cs = author_countries(a)
            all_c |= cs
            own = sorted(cs & fset)
            if own and a[0]:
                focal_inst = next((i[0] for i in a[4] if i[1] in fset), None)
                A.append((w["id"], a[0], a[1], a[2], a[3], "|".join(own), focal_inst, len(cs)))
        cby = w["cby"]
        W.append((w["id"], w["y"], w["type"], w["lang"], w["cbc"], w["fwci"], w["pct"], w["t1"], w["t10"],
                  w["sub"], w["subn"], w["fld"], w["fldn"], w["dom"], w["domn"],
                  w["src"], w["srcn"], w["srct"], w["issn_l"], "|".join(w["issn"] or []),
                  w["ncountry"], w["ninst"], w["trunc"], w["full"], w["nref"], w["retr"],
                  n_auth, n_known, ctype, inc, inclusive_international(w["ncountry"]),
                  "|".join(sorted(all_c)), *[cby.get(str(y), 0) for y in CITE_YEARS]))
    wcols = ["wid", "year", "type", "lang", "cbc", "fwci", "pct", "t1", "t10",
             "sub", "subn", "fld", "fldn", "dom", "domn", "src", "srcn", "srct", "issn_l", "issns",
             "ncountry", "ninst", "trunc", "full_byline", "nref", "retr",
             "n_auth", "n_known", "ctype", "inc", "intl_incl", "countries"] + [f"c{y}" for y in CITE_YEARS]
    works = pd.DataFrame(W, columns=wcols)
    works["t10"] = works["t10"].astype("boolean"); works["t1"] = works["t1"].astype("boolean")
    for c in [f"c{y}" for y in CITE_YEARS]:
        works[c] = works[c].astype("int32")
    aw = pd.DataFrame(A, columns=["wid", "aid", "pos", "corr", "orcid", "own_cc", "own_inst", "n_own_countries"])
    aw = aw.drop_duplicates(["wid", "aid"])
    return works, aw


def assign_home(aw):
    """Home country = the focal country in which the author has most papers;
    only the author's papers written under that affiliation are kept."""
    x = aw[["aid", "own_cc"]].assign(cc=aw["own_cc"].str.split("|")).explode("cc")
    cnt = x.groupby(["aid", "cc"]).size().rename("n").reset_index()
    cnt = cnt.sort_values(["aid", "n", "cc"], ascending=[True, False, True])
    home = cnt.drop_duplicates("aid").set_index("aid")["cc"].rename("home")
    aw = aw.join(home, on="aid")
    keep = [h in o.split("|") for h, o in zip(aw["home"], aw["own_cc"])]
    return aw[keep].reset_index(drop=True), home


def cites_until(works, year):
    """Citations received up to and including `year` (time-valid as of year end)."""
    cols = [f"c{y}" for y in CITE_YEARS if y <= year]
    return works[cols].sum(axis=1)


def truncated_ids(cache_dir):
    """Identifiers of works whose byline was cut at 100 authors in list responses."""
    ids, seen = [], set()
    for p in sorted(glob.glob(os.path.join(cache_dir, "*_*", "p*.jsonl.gz"))):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                w = json.loads(line)
                if w["trunc"] and w["id"] not in seen:
                    seen.add(w["id"]); ids.append(w["id"])
    return ids
