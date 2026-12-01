"""Year-matched SCImago journal quartiles.

Source: SCImago Journal & Country Rank (https://www.scimagojr.com), annual
journal tables as archived in the open `sjrdata` collection (I. Kashnitsky,
github.com/ikashnitsky/sjrdata, commit f7ed827). The table is downloaded by the
user of this code; it is not redistributed with the analysis data.
"""
import re
import numpy as np, pandas as pd

SJR_URL = ("https://raw.githubusercontent.com/ikashnitsky/sjrdata/f7ed827/"
           "data-raw/sjr-journal/sjr_journals-2026.parquet")
_Q = re.compile(r"\((Q[1-4])\)")


def quartile_range(categories):
    """Best and worst category quartile and the number of ranked categories."""
    qs = [int(q[1]) for q in _Q.findall(categories or "")]
    return (min(qs), max(qs), len(qs)) if qs else (np.nan, np.nan, 0)


def build_lookup(sjr, y0=2012, y1=2023):
    """One row per (year, 8-character ISSN) with best/worst quartile.

    ISSNs that point to more than one SCImago source in a year are dropped and
    counted, never resolved by an arbitrary choice."""
    s = sjr[(sjr["year"] >= y0) & (sjr["year"] <= y1)].copy()
    s["year"] = s["year"].astype(int)
    s["q_best"] = pd.to_numeric(s["sjr_best_quartile"].str[1:], errors="coerce")
    qr = s["categories"].map(quartile_range)
    s["q_worst"] = [r[1] for r in qr]; s["n_cat"] = [r[2] for r in qr]
    s["tok"] = s["issn"].fillna("").str.split(",")
    t = s[["year", "sourceid", "type", "q_best", "q_worst", "n_cat", "sjr", "tok"]].explode("tok")
    t["issn8"] = t["tok"].str.strip().str.upper()
    t = t[t["issn8"].str.len() == 8].drop(columns="tok")
    nsrc = t.groupby(["year", "issn8"])["sourceid"].transform("nunique")
    n_amb = int((nsrc > 1).sum())
    t = t[nsrc == 1].drop_duplicates(["year", "issn8"])
    return t.rename(columns={"type": "sjr_type", "sourceid": "sjr_sourceid"}), n_amb


def attach(works, lookup):
    """Add q_best, q_worst, n_cat, sjr_match to the work table.

    Match order: linking ISSN, then any other ISSN of the source; the SCImago
    year must equal the publication year. sjr_match records the route."""
    w = works[["wid", "year", "issn_l", "issns"]].copy()
    norm = lambda x: x.replace("-", "").upper() if isinstance(x, str) else None
    w["k"] = w["issn_l"].map(norm)
    m1 = w.merge(lookup, left_on=["year", "k"], right_on=["year", "issn8"], how="left")
    m1["sjr_match"] = np.where(m1["sjr_sourceid"].notna(), "issn_l", "")
    need = m1["sjr_sourceid"].isna() & m1["issns"].fillna("").ne("")
    alt = m1.loc[need, ["wid", "year", "issns"]].copy()
    alt["k2"] = alt["issns"].str.split("|")
    alt = alt.explode("k2"); alt["k2"] = alt["k2"].map(norm)
    alt = alt.merge(lookup, left_on=["year", "k2"], right_on=["year", "issn8"], how="inner")
    amb = alt.groupby("wid")["sjr_sourceid"].transform("nunique") > 1
    alt = alt[~amb].drop_duplicates("wid").set_index("wid")
    cols = ["sjr_sourceid", "sjr_type", "q_best", "q_worst", "n_cat", "sjr"]
    m1 = m1.set_index("wid")
    hit = m1.index.isin(alt.index) & m1["sjr_sourceid"].isna().values
    m1.loc[hit, cols] = alt.loc[m1.index[hit], cols].values
    m1.loc[hit, "sjr_match"] = "issn_any"
    out = works.merge(m1[cols + ["sjr_match"]].reset_index(), on="wid", how="left")
    for c in ("q_best", "q_worst", "n_cat", "sjr", "sjr_sourceid"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out
