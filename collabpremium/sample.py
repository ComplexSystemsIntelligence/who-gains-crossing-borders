"""Analysis sample: eligibility rules, windows and time-valid baselines.

The rules below were fixed before any premium was computed.
"""
import numpy as np, pandas as pd
from .build import cites_until

P0 = (2012, 2016)      # baseline window
P1 = (2017, 2021)      # main publication cohort
MAX_AUTHORS = 100      # bylines above this are consortium papers
MIN_PAPERS = 5         # eligible researcher: at least this many papers in P1
MIN_BASE = 3           # baseline needs at least this many P0 papers


def eligible_works(works, max_authors=MAX_AUTHORS, journal_only=True, drop_incomplete=False):
    m = (~works["retr"]) & works["ctype"].ne("UNK") & works["t10"].notna() & (works["n_auth"] <= max_authors)
    if journal_only:
        m &= works["srct"].eq("journal")
    if drop_incomplete:
        m &= ~(works["inc"] & works["ctype"].isin(["INST", "DOM"]))
    return works[m]


def observations(works, aw, window, intl="strict", **kw):
    """Author-paper observations in a window, with outcomes and paper type."""
    w = eligible_works(works, **kw)
    w = w[(w["year"] >= window[0]) & (w["year"] <= window[1])]
    cols = ["wid", "year", "ctype", "t10", "t1", "fwci", "pct", "n_auth", "sub", "fld", "fldn", "dom", "domn",
            "q_best", "q_worst", "intl_incl", "lang", "ncountry", "ninst"]
    o = aw[["wid", "aid", "home", "pos", "corr", "orcid"]].merge(w[cols], on="wid", how="inner")
    o["intl"] = (o["ctype"].eq("INTL") if intl == "strict" else o["intl_incl"]).astype(int)
    o["y"] = o["t10"].astype(int)
    return o


def main_field(obs):
    """Modal OpenAlex field of a researcher's papers (ties: smaller id)."""
    c = obs.groupby(["aid", "fld", "fldn", "domn"]).size().rename("n").reset_index()
    c = c.sort_values(["aid", "n", "fld"], ascending=[True, False, True]).drop_duplicates("aid")
    return c.set_index("aid")[["fld", "fldn", "domn"]]


def baseline(works, aw, window=P0, min_papers=MIN_BASE, domestic_only=False, max_authors=MAX_AUTHORS):
    """Prior performance observable at the end of the baseline window.

    Each baseline paper is ranked by the citations it had received by the end
    of the window among the sample's papers of the same field and year
    (mid-rank percentile in [0,1]); a researcher's baseline is the mean rank of
    his or her baseline papers. Nothing after the window enters."""
    w = works[(works["year"] >= window[0]) & (works["year"] <= window[1]) & (~works["retr"])
              & works["srct"].eq("journal") & works["ctype"].ne("UNK") & (works["n_auth"] <= max_authors)
              & works["fld"].notna()].copy()
    w["c_cut"] = cites_until(w, window[1])
    w["rank0"] = w.groupby(["fld", "year"])["c_cut"].rank(pct=True, method="average")
    w["frac"] = 1.0 / w["n_auth"]
    if domestic_only:
        w = w[w["ctype"].ne("INTL")]
    o = aw[["wid", "aid"]].merge(w[["wid", "rank0", "frac", "ctype"]], on="wid")
    g = o.groupby("aid").agg(base_rank=("rank0", "mean"), base_n=("wid", "size"), base_frac=("frac", "sum"),
                             base_q=("ctype", lambda s: (s == "INTL").mean()))
    return g[g["base_n"] >= min_papers]


def quantile_groups(x, by, k=5):
    """Within-stratum quantile group 1..k (stratum = e.g. the main field)."""
    r = x.groupby(by).rank(pct=True, method="average")
    return np.minimum((r * k).apply(np.ceil).astype(int), k).clip(lower=1)
