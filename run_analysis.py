# %% [md]
# # Who gains from crossing borders? Reproduction of all results
# This script recomputes every number, table and figure of the paper from the
# two analysis tables (`works.parquet`, `author_works.parquet`).

# %% Setup
import os, sys, json, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd())      # find the collabpremium package next to this file
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
import pyfixest as pf
from collabpremium import estimands as E, sample as sm, validation as V
warnings.filterwarnings("ignore")

DATA = os.environ.get("CP_DATA", "data/derived")
OUT = os.environ.get("CP_OUT", ".")
RES, FIG, PAPER = (os.path.join(OUT, d) for d in ("results", "figures", "paper"))
for d in (RES, FIG, PAPER):
    os.makedirs(d, exist_ok=True)
B = int(os.environ.get("CP_BOOT", 500))          # bootstrap replicates (researchers and papers resampled)
VC = {"CRV1": "aid + wid"}                       # two-way clustering: researcher and paper
COUNTRY = {"AT": "Austria", "CZ": "Czechia", "HR": "Croatia", "HU": "Hungary", "SI": "Slovenia", "SK": "Slovakia"}
C_INTL, C_DOM, C_GREY, C_Q1 = "#1D637C", "#C8862A", "#8A8F94", "#6B4E9B"
NUM = {}                                         # every number quoted in the paper


def num(name, value, fmt="{:.1f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value
    return NUM[name]


def pp(x):
    return 100 * x


TYPES = ["SOLO", "INST", "DOM", "INTL"]


def two_way(o, stat, ys=("y",), seed=20261119):
    """Researcher-by-paper bootstrap. A paper shared by several researchers of the sample
    links their outcomes, so researchers and papers are resampled independently and an
    observation is weighted by the product of the two multiplicities (Owen, 2007).
    `stat(n4, h4, m)` receives the weighted number of papers (n4) and of successes (h4[y])
    per researcher and collaboration type, and the researcher multiplicities m; researchers
    are in the order of the sorted identifiers. Eligibility and groupings stay as in the data."""
    a, ids = pd.factorize(o["aid"], sort=True); p = pd.factorize(o["wid"])[0]; N = len(ids)
    k = a * 4 + o["ctype"].map({t_: j for j, t_ in enumerate(TYPES)}).to_numpy()
    yv = {y: o[y].to_numpy(float) for y in ys}; out = []
    for ma, mw in E.pigeonhole(N, p.max() + 1, B, seed):
        wt = ma[a] * mw[p]
        n4 = np.bincount(k, weights=wt, minlength=4 * N).reshape(N, 4)
        out.append(stat(n4, {y: np.bincount(k, weights=wt * v_, minlength=4 * N).reshape(N, 4) for y, v_ in yv.items()}, ma))
    return pd.DataFrame(out)


def cells4(n4, h4):
    """International against the three other types combined."""
    return {"nI": n4[:, 3], "hI": h4[:, 3], "nD": n4[:, :3].sum(axis=1), "hD": h4[:, :3].sum(axis=1)}


def rates_of(c):
    both = (c["nI"] > 0) & (c["nD"] > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return both, c["hI"] / c["nI"], c["hD"] / c["nD"]


def wm(x, w):
    return float(np.sum(x * w) / np.sum(w))


def iv(estimate, replicates):
    """95% interval: estimate +/- 1.96 bootstrap standard errors -> (lo, hi, se)."""
    return E.se_interval(estimate, replicates)


SPLIT = ["G", "support", "G_common", "within", "sorting", "within_refD", "sorting_refD", "within_refI", "sorting_refI"]


def style():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300,
                         "xtick.direction": "out", "ytick.direction": "out", "axes.titlelocation": "left",
                         "font.family": "DejaVu Sans", "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def letter(ax, s):
    ax.text(-0.02, 1.06, s, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")


style()

# %% Load the analysis tables and document the sample flow
works = pd.read_parquet(os.path.join(DATA, "works.parquet"))
aw = pd.read_parquet(os.path.join(DATA, "author_works.parquet"))
home = aw.drop_duplicates("aid").set_index("aid")["home"]

flow = [("Distinct works (type article, 2012--2023)", len(works))]
m = works["srct"].eq("journal"); flow.append(("published in a journal source", int(m.sum())))
m &= ~works["retr"]; m &= works["ctype"].ne("UNK"); flow.append(("classifiable collaboration type, not retracted", int(m.sum())))
m &= works["n_auth"] <= sm.MAX_AUTHORS; flow.append((f"at most {sm.MAX_AUTHORS} authors", int(m.sum())))
m &= works["t10"].notna(); flow.append(("normalized citation percentile observed", int(m.sum())))
m1 = m & works["year"].between(*sm.P1); flow.append((f"main cohort {sm.P1[0]}--{sm.P1[1]}", int(m1.sum())))

num("nWorksAll", len(works), "{:,.0f}"); num("nAuthorsAll", aw["aid"].nunique(), "{:,.0f}"); num("nRowsAll", len(aw), "{:,.0f}")
num("nTrunc", int(works["trunc"].sum()), "{:,.0f}"); num("nUnk", int(works["ctype"].eq("UNK").sum()), "{:,.0f}")
num("shareUnk", pp(works["ctype"].eq("UNK").mean())); num("nInclOnly", int((works["intl_incl"] & works["ctype"].ne("INTL")).sum()), "{:,.0f}")
num("shareTmiss", pp(works["t10"].isna().mean()), "{:.2f}")
cy = works[[c for c in works.columns if c[0] == "c" and c[1:].isdigit()]].sum(axis=1)
num("cbyShare", pp(cy.sum() / works["cbc"].sum())); num("cbyExact", pp((cy == works["cbc"]).mean()))
num("sjrMatch", pp(works.loc[works["srct"].eq("journal"), "q_best"].notna().mean())); num("B", B, "{:.0f}")
num("shareIncDom", pp((works["inc"] & works["ctype"].isin(["INST", "DOM"])).sum() / works["ctype"].isin(["INST", "DOM"]).sum()))

# %% Measurement audit: the citation window of the outcome and citations received by the end of 2016
# (a) Which citations does the top-10% indicator use? Within subfield-year cells the percentile is
#     compared with the citations of the publication year and the three following years, and with
#     the total citation count.
YC = [c for c in works.columns if c[0] == "c" and c[1:].isdigit()]
wa = works[works["year"].between(*sm.P1) & works["pct"].notna() & works["srct"].eq("journal")].copy()
Cm = wa[YC].to_numpy(); j0 = (wa["year"] - int(YC[0][1:])).to_numpy()
wa["cwin"] = sum(Cm[np.arange(len(wa)), j0 + j] for j in range(4))
rho = [(g_["pct"].corr(g_["cwin"], method="spearman"), g_["pct"].corr(g_["cbc"], method="spearman"))
       for _, g_ in wa.groupby(["sub", "year"]) if len(g_) >= 200 and g_["cwin"].nunique() > 5]
num("audCells", len(rho), "{:,.0f}"); num("audRhoWindow", np.mean([r_[0] for r_ in rho]), "{:.3f}"); num("audRhoTotal", np.mean([r_[1] for r_ in rho]), "{:.3f}")
num("audTopUncited", int((wa["t10"].fillna(False).astype(bool) & (wa["cwin"] == 0)).sum()), "{:,.0f}")
print("cells", len(rho), "| mean Spearman of the percentile with 4-year-window citations", NUM["audRhoWindow"], "| with total citations", NUM["audRhoTotal"],
      "| top-10% papers without a citation in the window:", NUM["audTopUncited"])

# (c) An outcome built without the OpenAlex reference set: a journal article is successful if its citations in the
#     four-year window exceed the 90th percentile of the six-country sample in the same subfield and year.
wo = works[works["srct"].eq("journal") & ~works["retr"] & works["sub"].notna() & (works["year"] <= 2022)].copy()
Co = wo[YC].to_numpy(); jo = (wo["year"] - int(YC[0][1:])).to_numpy()
wo["cwin"] = sum(Co[np.arange(len(wo)), jo + j] for j in range(4))
go = wo.groupby(["sub", "year"])["cwin"]
OWN = (wo["cwin"] > go.transform(lambda x: x.quantile(0.9))).astype(float).where(go.transform("size") >= 20)
OWN.index = wo["wid"].to_numpy(); OWN = OWN.dropna()
print("outcome ranked within the sample: defined for", len(OWN), "journal articles of 2012-2022; share successful", round(pp(OWN.mean()), 2), "%")

# (b) Can citations received by the end of 2016 be reconstructed from the annual counts?
wb0 = works[works["year"].between(*sm.P0)]
ann = wb0[YC].sum(axis=1); direct = wb0[[c for c in YC if int(c[1:]) <= sm.P0[1]]].sum(axis=1); subtr = wb0["cbc"] - wb0[[c for c in YC if int(c[1:]) > sm.P0[1]]].sum(axis=1)
num("audBaseN", len(wb0), "{:,.0f}"); num("audBaseShare", pp(ann.sum() / wb0["cbc"].sum()), "{:.2f}"); num("audBaseExact", pp((ann == wb0["cbc"]).mean()))
num("audBaseOver", int((ann > wb0["cbc"]).sum()), "{:,.0f}"); num("audSubRho", direct.corr(subtr, method="spearman"), "{:.3f}")
num("audEarlyCites", direct.sum() / 1e6, "{:.2f}"); num("audBaseZero", pp((direct[wb0["srct"].eq("journal")] == 0).mean()))
val = V.summary(V.frozen())
num("valN", val["n"], "{:.0f}"); num("valRho", val["spearman"], "{:.3f}"); num("valExact", pp(val["exact"])); num("valWithinOne", pp(val["within_one"]))
num("valSumSeries", val["sum_series"], "{:,.0f}"); num("valSumLinks", val["sum_links"], "{:,.0f}")
print("baseline works", NUM["audBaseN"], "| annual counts cover", NUM["audBaseShare"], "% of citations, exact for", NUM["audBaseExact"], "% | never above the total:", NUM["audBaseOver"] == "0",
      "| direct vs subtraction Spearman", NUM["audSubRho"], "| citing-link check", val)

# %% Main cohort: author-paper observations, eligible and comparable researchers
o1 = sm.observations(works, aw, sm.P1)
npap = o1.groupby("aid").size()
o1e = o1[o1["aid"].isin(npap[npap >= sm.MIN_PAPERS].index)].copy()
c1 = E.cells(o1e); p1 = E.premiums(c1); comp = p1["RD"].notna(); pc = p1[comp]
w1 = o1.drop_duplicates("wid")
print("eligible works", len(w1), "| eligible researchers", len(c1), "| comparable", int(comp.sum()))
flow.append(("with a focal researcher publishing under the home-country affiliation", len(w1)))
FLOW = pd.DataFrame(flow, columns=["step", "works"]); FLOW.to_csv(os.path.join(RES, "sample_flow.csv"), index=False)
print(FLOW.to_string(index=False))
for k_, v_ in zip(("flowJournal", "flowClass", "flowCap", "flowOutcome", "flowCohort"), FLOW.works[1:6]):
    num(k_, v_, "{:,.0f}")

num("nWorksMain", len(w1), "{:,.0f}"); num("nObsMain", len(o1e), "{:,.0f}"); num("nElig", len(c1), "{:,.0f}")
num("nComp", int(comp.sum()), "{:,.0f}"); num("shareComp", pp(comp.mean())); num("nIntlOnly", int((c1.nD == 0).sum()), "{:,.0f}")
num("nDomOnly", int((c1.nI == 0).sum()), "{:,.0f}"); num("shareAnyIntl", pp((c1.nI > 0).mean()))
for t in ("SOLO", "INST", "DOM", "INTL"):
    num("shareType" + t.title(), pp((w1["ctype"] == t).mean())); num("topType" + t.title(), pp(w1.loc[w1["ctype"] == t, "y"].mean()))
num("workGap", pp(w1.loc[w1.intl == 1, "y"].mean() - w1.loc[w1.intl == 0, "y"].mean()))
num("workTopIntl", pp(w1.loc[w1.intl == 1, "y"].mean())); num("workTopDom", pp(w1.loc[w1.intl == 0, "y"].mean()))

# how far does the top-10% rate exceed its nominal level, and does the excess depend on year, domain or type of paper?
def prev_rows(col):
    return [(str(k), len(gk), pp(gk["intl"].mean()), pp(gk["y"].mean()), pp(gk.loc[gk.intl == 0, "y"].mean()), pp(gk.loc[gk.intl == 1, "y"].mean()), pp(gk["wid"].map(OWN).mean()))
            for k, gk in w1.groupby(col)]


T_PREV = pd.DataFrame([("year",) + r_ for r_ in prev_rows("year")] + [("domain",) + r_ for r_ in prev_rows("domn")]
                      + [("all", "All papers", len(w1), pp(w1["intl"].mean()), pp(w1["y"].mean()), pp(w1.loc[w1.intl == 0, "y"].mean()), pp(w1.loc[w1.intl == 1, "y"].mean()), pp(w1["wid"].map(OWN).mean()))],
                      columns=["by", "group", "papers", "intl_share", "top", "top_dom", "top_intl", "top_own"])
T_PREV["diff"] = T_PREV["top_intl"] - T_PREV["top_dom"]; T_PREV.to_csv(os.path.join(RES, "prevalence.csv"), index=False); print(T_PREV.round(1).to_string(index=False))
sb = w1.groupby("sub").agg(n=("y", "size"), top=("y", "mean")); sb = sb[sb.n >= 200]
py_, pd_ = T_PREV[T_PREV.by == "year"], T_PREV[T_PREV.by == "domain"]
num("prevYearMin", py_.top.min()); num("prevYearMax", py_.top.max()); num("prevDomMin", pd_.top.min()); num("prevDomMax", pd_.top.max())
num("prevDomMinName", pd_.loc[pd_.top.idxmin(), "group"].lower()); num("prevDomMaxName", pd_.loc[pd_.top.idxmax(), "group"].lower())
num("prevSubN", len(sb), "{:.0f}"); num("prevSubLo", pp(sb.top.quantile(0.25))); num("prevSubHi", pp(sb.top.quantile(0.75))); num("prevSubBelow", int((sb.top < 0.10).sum()), "{:.0f}")
num("prevDiffMin", T_PREV["diff"][:-1].min()); num("prevDiffMax", T_PREV["diff"][:-1].max()); num("prevDomLowMin", T_PREV.top_dom[:-1].min())
num("ownRate", pp(w1["wid"].map(OWN).mean())); num("ownN", int(w1["wid"].map(OWN).notna().sum()), "{:,.0f}")
num("ownAgree", pp((w1["wid"].map(OWN) == w1["y"])[w1["wid"].map(OWN).notna()].mean()))

rows = []
for cc_, g in o1.groupby("home"):
    ge = o1e[o1e["home"] == cc_]; wk = g.drop_duplicates("wid"); pe = p1[home.reindex(p1.index) == cc_]
    rows.append((COUNTRY[cc_], len(wk), pp(wk["intl"].mean()), pp(wk.loc[wk.intl == 0, "y"].mean()), pp(wk.loc[wk.intl == 1, "y"].mean()),
                 len(pe), int(pe["RD"].notna().sum()), pp(pe["q"].mean())))
wk = w1; rows.append(("All six countries", len(wk), pp(wk["intl"].mean()), pp(wk.loc[wk.intl == 0, "y"].mean()), pp(wk.loc[wk.intl == 1, "y"].mean()),
                      len(p1), int(comp.sum()), pp(p1["q"].mean())))
T_SAMPLE = pd.DataFrame(rows, columns=["country", "works", "intl_share", "top_dom", "top_intl", "researchers", "comparable", "mean_q"])
T_SAMPLE.to_csv(os.path.join(RES, "sample_by_country.csv"), index=False); print(T_SAMPLE.round(1).to_string(index=False))

# %% Question 1: how large is the within-researcher premium?
g = E.gap_split(c1)
assert g["residual"] < 1e-10 and E.portfolio_identity_residual(c1) < 1e-10
LADDER = [("INST", "SOLO"), ("DOM", "INST"), ("INTL", "DOM"), ("INTL", "INST"), ("INTL", "SOLO")]
ti = {t_: j for j, t_ in enumerate(TYPES)}


def ladder(n4, h4, m, need, pairs):
    """Mean within-researcher difference between two types among researchers with all types in `need`."""
    ok = np.all(n4[:, [ti[t_] for t_ in need]] > 0, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        P = h4 / n4
    return {f"{a_}_{b_}": wm((P[:, ti[a_]] - P[:, ti[b_]])[ok], m[ok]) for a_, b_ in pairs}, int(ok.sum()), P, ok


def stat_main(n4, h4, m):
    c = cells4(n4, h4["y"]); s = E.gap_split(c); both, pI, pD = rates_of(c)
    out = {k: s[k] for k in SPLIT}
    out.update(share=s["within"] / s["G"], share_refD=s["within_refD"] / s["G"], share_refI=s["within_refI"] / s["G"],
               RD=wm((pI - pD)[both], m[both]), pI=wm(pI[both], m[both]), pD=wm(pD[both], m[both]))
    for a_, b_ in LADDER:
        out["lad_" + a_ + "_" + b_] = ladder(n4, h4["y"], m, (a_, b_), [(a_, b_)])[0][f"{a_}_{b_}"]
    out.update({"lad3_" + k: v_ for k, v_ in ladder(n4, h4["y"], m, ("INST", "DOM", "INTL"), LADDER[1:3])[0].items()})
    out.update({"lad4_" + k: v_ for k, v_ in ladder(n4, h4["y"], m, TYPES, LADDER[:3])[0].items()})
    return out


BS1 = two_way(o1e, stat_main)
GAP = pd.DataFrame({"term": SPLIT}); GAP["estimate"] = [g[k] for k in SPLIT]
GAP[["lo", "hi", "se"]] = [iv(g[k], BS1[k]) for k in SPLIT]; GAP["share"] = GAP["estimate"] / g["G"]
GAP.to_csv(os.path.join(RES, "pooled_gap.csv"), index=False); print(GAP.round(4).to_string(index=False))
mRD = float(pc["RD"].mean()); ciRD = iv(mRD, BS1["RD"]); ciSh = iv(g["within"] / g["G"], BS1["share"])
se1 = pd.DataFrame([E.gap_split(c1, w_) for w_ in E.boot_weights(len(c1), B=200)])       # researchers only, for comparison

num("RD", pp(mRD)); num("RDlo", pp(ciRD[0])); num("RDhi", pp(ciRD[1])); num("RDmedian", pp(pc["RD"].median()))
num("pD", pp(pc["pD"].mean())); num("pI", pp(pc["pI"].mean())); num("RRmeans", pc["pI"].mean() / pc["pD"].mean(), "{:.2f}")
num("sharePos", pp((pc.RD > 0).mean())); num("shareZero", pp((pc.RD == 0).mean())); num("shareNeg", pp((pc.RD < 0).mean()))
num("gapG", pp(g["G"])); num("gapCommon", pp(g["G_common"])); num("gapSupport", pp(g["support"])); num("gapWithin", pp(g["within"])); num("gapSorting", pp(g["sorting"]))
num("gapWithinD", pp(g["within_refD"])); num("gapSortingD", pp(g["sorting_refD"])); num("gapWithinI", pp(g["within_refI"])); num("gapSortingI", pp(g["sorting_refI"]))
num("gapPI", pp(g["mu_I"])); num("gapPD", pp(g["mu_D"])); num("gapPiI", pp(g["pi_I"])); num("gapPiD", pp(g["pi_D"]))
num("gapMuDO", pp(g["mu_DO"])); num("gapMuDC", pp(g["mu_DC"])); num("gapMuIO", pp(g["mu_IO"])); num("gapMuIC", pp(g["mu_IC"]))
num("withinShare", pp(g["within"] / g["G"]), "{:.0f}"); num("withinShareLo", pp(ciSh[0]), "{:.0f}"); num("withinShareHi", pp(ciSh[1]), "{:.0f}")
num("withinShareD", pp(g["within_refD"] / g["G"]), "{:.0f}"); num("withinShareI", pp(g["within_refI"] / g["G"]), "{:.0f}")
num("withinShareCommon", pp(g["within"] / g["G_common"]), "{:.0f}"); num("sortingShare", pp(g["sorting"] / g["G"]), "{:.0f}"); num("supportShare", pp(g["support"] / g["G"]), "{:.0f}")
num("gapGlo", pp(GAP.lo[0])); num("gapGhi", pp(GAP.hi[0])); num("gapWithinLo", pp(GAP.lo[3])); num("gapWithinHi", pp(GAP.hi[3]))
num("bootRatio", GAP.se[3] / se1["within"].std(ddof=1), "{:.1f}")

# true dispersion of individual premiums: observed variance minus mean sampling variance
ds = E.dispersion(c1); tau = ds["tau"]
cc2 = c1[(c1.nI >= 2) & (c1.nD >= 2)]; p2 = E.premiums(cc2)
num("nDisp", ds["n"], "{:,.0f}"); num("dispMean", pp(ds["mean"])); num("dispObsSD", pp(ds["obs_sd"])); num("dispNoiseSD", pp(ds["noise_sd"]))
num("dispTau", pp(tau)); num("dispSharePos", pp(norm.cdf(ds["mean"] / tau)), "{:.0f}"); num("dispObsPos", pp((p2.RD > 0).mean()), "{:.0f}")
num("dispLower", pp(ds["lower_bound_positive"]), "{:.0f}")
for k_, nm in ((5, "Five"), (10, "Ten"), (20, "Twenty")):          # researchers whose premium is measured on many papers
    pk = E.premiums(c1[(c1.nI >= k_) & (c1.nD >= k_)])
    num("dispN" + nm, len(pk), "{:,.0f}"); num("dispPos" + nm, pp((pk.RD > 0).mean()), "{:.0f}"); num("dispNeg" + nm, pp((pk.RD < 0).mean()), "{:.0f}")
    print(f"at least {k_} papers of each kind: n={len(pk)}, positive {NUM['dispPos' + nm]}%, negative {NUM['dispNeg' + nm]}%")

# the ladder of collaboration types, within researcher
t4 = o1e.groupby(["aid", "ctype"])["y"].agg(["size", "sum"]).unstack("ctype")
n4d, h4d = t4["size"][TYPES].fillna(0).to_numpy(), t4["sum"][TYPES].fillna(0).to_numpy(); one = np.ones(len(t4))
rows = []
for lab, need, pairs, pre in [("pairwise", None, LADDER, "lad_"), ("three types", ("INST", "DOM", "INTL"), LADDER[1:3], "lad3_"), ("four types", TYPES, LADDER[:3], "lad4_")]:
    for a_, b_ in pairs:
        est, n_ok, P, ok = ladder(n4d, h4d, one, need or (a_, b_), [(a_, b_)])
        lo, hi, _ = iv(est[f"{a_}_{b_}"], BS1[pre + a_ + "_" + b_])
        rows.append((lab, a_, b_, n_ok, pp(P[ok, ti[b_]].mean()), pp(P[ok, ti[a_]].mean()), pp(est[f"{a_}_{b_}"]), pp(lo), pp(hi)))
T_TYPES = pd.DataFrame(rows, columns=["sample", "type", "reference", "researchers", "p_ref", "p_type", "RD", "lo", "hi"])
T_TYPES.to_csv(os.path.join(RES, "type_contrasts.csv"), index=False); print(T_TYPES.round(2).to_string(index=False))
for r in T_TYPES.itertuples():
    num({"pairwise": "lad", "three types": "ladThree", "four types": "ladFour"}[r.sample] + r.type.title() + r.reference.title(), r.RD)
num("ladThreeN", int(T_TYPES[T_TYPES["sample"] == "three types"].researchers.iloc[0]), "{:,.0f}"); num("ladFourN", int(T_TYPES[T_TYPES["sample"] == "four types"].researchers.iloc[0]), "{:,.0f}")

# %% Fixed-effects models: what survives field, year and team size?
d = o1e[["aid", "wid", "y", "intl", "ctype", "n_auth", "sub", "year", "q_best", "q_worst", "home", "ncountry", "pos", "corr", "domn"]].copy()
d["subyear"] = d["sub"].fillna("NA") + "_" + d["year"].astype(str)
d["ln_team"] = np.log(d["n_auth"])
d["tb"] = pd.cut(d["n_auth"], [0, 1, 2, 3, 5, 10, 20, 100]).astype(str)
SPECS = [("Pooled, no controls", "y ~ intl"), ("Subfield-year effects", "y ~ intl | subyear"),
         ("Researcher effects", "y ~ intl | aid"), ("Researcher and subfield-year effects", "y ~ intl | aid + subyear"),
         ("+ log team size", "y ~ intl + ln_team | aid + subyear"), ("+ team-size bands", "y ~ intl | aid + subyear + tb"),
         ("Researcher-by-band and subfield-year effects", "y ~ intl | aid^tb + subyear")]
rows = []
for name, f in SPECS:
    co = pf.feols(f, d, vcov=VC).tidy().loc["intl"]
    rows.append((name, pp(co["Estimate"]), pp(co["Std. Error"]), pp(co["2.5%"]), pp(co["97.5%"])))
T_FE = pd.DataFrame(rows, columns=["model", "beta", "se", "lo", "hi"]); T_FE.to_csv(os.path.join(RES, "fe_models.csv"), index=False)
print(T_FE.round(2).to_string(index=False))
for k, r in zip(["fePooled", "feField", "feAuthor", "feMain", "feTeam", "feBands", "feCell"], T_FE.itertuples()):
    num(k, r.beta); num(k + "SE", r.se, "{:.2f}")
wfe = pc["n"] * pc["q"] * (1 - pc["q"])            # weights of the model with researcher effects only
assert abs(pp((wfe * pc["RD"]).sum() / wfe.sum()) - T_FE.loc[2, "beta"]) < 1e-6
for t_ in TYPES[1:]:
    d["t" + t_] = (d["ctype"] == t_).astype(int)
# one model for the ladder; with team-size bands the single-author band absorbs the reference type, so one-institution teams are the reference
rows = []
for lab, f, terms in [("types", "y ~ tINST + tDOM + tINTL | aid + subyear", TYPES[1:]), ("types+team", "y ~ tDOM + tINTL | aid + subyear + tb", TYPES[2:])]:
    td = pf.feols(f, d, vcov=VC).tidy()
    rows += [(lab, t_, pp(td.loc["t" + t_, "Estimate"]), pp(td.loc["t" + t_, "Std. Error"])) for t_ in terms]
T_LADFE = pd.DataFrame(rows, columns=["model", "type", "beta", "se"]); T_LADFE.to_csv(os.path.join(RES, "type_model.csv"), index=False); print(T_LADFE.round(2).to_string(index=False))
lf = lambda m_, t_: float(T_LADFE[(T_LADFE.model == m_) & (T_LADFE.type == t_)]["beta"].iloc[0])
num("ladFeInst", lf("types", "INST")); num("ladFeDomStep", lf("types", "DOM") - lf("types", "INST")); num("ladFeIntlStep", lf("types", "INTL") - lf("types", "DOM"))
num("ladFeDomStepTeam", lf("types+team", "DOM")); num("ladFeIntlStepTeam", lf("types+team", "INTL") - lf("types+team", "DOM"))
# overlap of team sizes: does a researcher have international and other papers in the same band of team size?
BANDS = {"(0, 1]": "1", "(1, 2]": "2", "(2, 3]": "3", "(3, 5]": "4--5", "(5, 10]": "6--10", "(10, 20]": "11--20", "(20, 100]": "21--100"}
cb = d.groupby(["aid", "tb", "intl"])["y"].agg(["size", "sum"]).unstack("intl").fillna(0)
cb = pd.DataFrame({"nD": cb[("size", 0)], "nI": cb[("size", 1)], "hD": cb[("sum", 0)], "hI": cb[("sum", 1)]}).reset_index()
cb["both"] = (cb.nI > 0) & (cb.nD > 0)
rows = []
for b_, lab in BANDS.items():
    gb = cb[cb.tb == b_]; m_ = gb[gb.both]; w_ = m_.nI * m_.nD / (m_.nI + m_.nD)      # weights of a within-cell comparison
    rows.append((lab, pp(gb.nD.sum() / cb.nD.sum()), pp(gb.nI.sum() / cb.nI.sum()), pp(gb.nI.sum() / (gb.nI.sum() + gb.nD.sum())), pp(m_.nI.sum() / gb.nI.sum()) if gb.nI.sum() else np.nan,
                 pp(m_.nD.sum() / gb.nD.sum()), len(m_), pp((w_ * (m_.hI / m_.nI - m_.hD / m_.nD)).sum() / w_.sum()) if len(m_) else np.nan))
T_OVL = pd.DataFrame(rows, columns=["band", "share_dom", "share_intl", "intl_in_band", "intl_matched", "dom_matched", "cells", "premium"])
T_OVL.to_csv(os.path.join(RES, "team_size_overlap.csv"), index=False); print(T_OVL.round(1).to_string(index=False))
mb = cb[cb.both]; wm_ = mb.nI * mb.nD / (mb.nI + mb.nD)
num("ovlIntl", pp(mb.nI.sum() / cb.nI.sum())); num("ovlDom", pp(mb.nD.sum() / cb.nD.sum())); num("ovlCells", len(mb), "{:,.0f}"); num("ovlResearchers", mb.aid.nunique(), "{:,.0f}")
num("ovlPremium", pp((wm_ * (mb.hI / mb.nI - mb.hD / mb.nD)).sum() / wm_.sum())); num("ovlPremMin", T_OVL.premium.min()); num("ovlPremMax", T_OVL.premium.max())
se_a = pf.feols("y ~ intl | aid + subyear", d, vcov={"CRV1": "aid"}).tidy().loc["intl", "Std. Error"]
num("seRatio", T_FE.loc[3, "se"] / pp(se_a), "{:.1f}"); num("teamShare", pp(1 - T_FE.loc[4, "beta"] / T_FE.loc[3, "beta"]), "{:.0f}")
num("teamMedIntl", w1.loc[w1.ctype == "INTL", "n_auth"].median(), "{:.0f}"); num("teamMedDom", w1.loc[w1.ctype == "DOM", "n_auth"].median(), "{:.0f}")
num("teamMedInst", w1.loc[w1.ctype == "INST", "n_auth"].median(), "{:.0f}")

# dose: number of countries on the byline; role of the focal researcher
d["I2"] = ((d.intl == 1) & (d.ncountry <= 2)).astype(int); d["I3"] = ((d.intl == 1) & (d.ncountry == 3)).astype(int); d["I4"] = ((d.intl == 1) & (d.ncountry >= 4)).astype(int)
d["lead"] = (d["pos"].isin(["f", "l"]) | (d["corr"] == 1)).astype(int)
d["intl_lead"] = d.intl * d.lead; d["intl_sup"] = d.intl * (1 - d.lead)
rows = []
for lab, f, terms in [("countries", "y ~ I2 + I3 + I4 | aid + subyear", ["I2", "I3", "I4"]), ("countries+team", "y ~ I2 + I3 + I4 + ln_team | aid + subyear", ["I2", "I3", "I4"]),
                      ("role", "y ~ intl_lead + intl_sup + lead | aid + subyear", ["intl_lead", "intl_sup"]), ("role+team", "y ~ intl_lead + intl_sup + lead + ln_team | aid + subyear", ["intl_lead", "intl_sup"])]:
    td = pf.feols(f, d, vcov=VC).tidy()
    rows += [(lab, t, pp(td.loc[t, "Estimate"]), pp(td.loc[t, "Std. Error"])) for t in terms]
T_DOSE = pd.DataFrame(rows, columns=["model", "term", "beta", "se"]); T_DOSE.to_csv(os.path.join(RES, "dose_role.csv"), index=False); print(T_DOSE.round(2).to_string(index=False))
gd = lambda m_, t_: float(T_DOSE[(T_DOSE.model == m_) & (T_DOSE.term == t_)]["beta"].iloc[0])
for t_, k in (("I2", "Two"), ("I3", "Three"), ("I4", "Four")):
    num("dose" + k, gd("countries", t_)); num("dose" + k + "Team", gd("countries+team", t_))
num("roleLead", gd("role", "intl_lead")); num("roleSup", gd("role", "intl_sup")); num("roleLeadTeam", gd("role+team", "intl_lead")); num("roleSupTeam", gd("role+team", "intl_sup"))
# first, last, corresponding (middle position) and other authors separately; byline position alone as a check
ROLES = {"first": "First author", "last": "Last author", "corr": "Corresponding author in a middle position", "other": "Other author"}
d["role"] = np.select([d["pos"].eq("f"), d["pos"].eq("l"), d["corr"].eq(1)], ["first", "last", "corr"], "other")
for r_ in ROLES:
    d["i_" + r_] = d.intl * (d.role == r_); d["r_" + r_] = (d.role == r_).astype(int)
fr = "y ~ i_first + i_last + i_corr + i_other + r_first + r_last + r_corr"
ta, tb_ = pf.feols(fr + " | aid + subyear", d, vcov=VC).tidy(), pf.feols(fr + " + ln_team | aid + subyear", d, vcov=VC).tidy()
T_ROLE = pd.DataFrame([(ROLES[r_], pp((d.role == r_)[d.intl == 0].mean()), pp((d.role == r_)[d.intl == 1].mean()), pp(ta.loc["i_" + r_, "Estimate"]), pp(ta.loc["i_" + r_, "Std. Error"]),
                        pp(tb_.loc["i_" + r_, "Estimate"]), pp(tb_.loc["i_" + r_, "Std. Error"])) for r_ in ROLES], columns=["role", "share_dom", "share_intl", "beta", "se", "beta_team", "se_team"])
T_ROLE.to_csv(os.path.join(RES, "role_split.csv"), index=False); print(T_ROLE.round(2).to_string(index=False))
for r_, row in zip(ROLES, T_ROLE.itertuples()):
    num("role" + r_.title(), row.beta); num("role" + r_.title() + "Team", row.beta_team); num("role" + r_.title() + "ShareIntl", row.share_intl, "{:.0f}")
d["fl"] = d["pos"].isin(["f", "l"]).astype(int); d["i_fl"] = d.intl * d.fl; d["i_mid"] = d.intl * (1 - d.fl)
tp, tq = pf.feols("y ~ i_fl + i_mid + fl | aid + subyear", d, vcov=VC).tidy(), pf.feols("y ~ i_fl + i_mid + fl + ln_team | aid + subyear", d, vcov=VC).tidy()
num("rolePosLead", pp(tp.loc["i_fl", "Estimate"])); num("rolePosSup", pp(tp.loc["i_mid", "Estimate"])); num("rolePosLeadTeam", pp(tq.loc["i_fl", "Estimate"])); num("rolePosSupTeam", pp(tq.loc["i_mid", "Estimate"]))
num("corrFlagged", pp(d["corr"].mean())); num("corrFirst", pp(d.loc[d.pos == "f", "corr"].mean()), "{:.0f}")
rd_ = {}
for k_, gk in d.groupby("domn"):                       # the same contrast within each domain, where byline conventions differ
    tk = pf.feols("y ~ intl_lead + intl_sup + lead | aid + subyear", gk, vcov=VC).tidy(); rd_[k_] = (pp(tk.loc["intl_lead", "Estimate"]), pp(tk.loc["intl_sup", "Estimate"]))
T_ROLEDOM = pd.DataFrame(rd_, index=["lead", "supporting"]).T; T_ROLEDOM.to_csv(os.path.join(RES, "role_by_domain.csv")); print(T_ROLEDOM.round(2).to_string())
num("roleDomN", int((T_ROLEDOM.supporting > T_ROLEDOM.lead).sum()), "{:.0f}")
num("shareBilateral", pp((d[d.intl == 1].ncountry <= 2).mean()), "{:.0f}"); num("leadShareIntl", pp(d[d.intl == 1].lead.mean()), "{:.0f}"); num("leadShareDom", pp(d[d.intl == 0].lead.mean()), "{:.0f}")

# %% Question 2: who crosses borders? Selection on time-valid prior performance
base = sm.baseline(works, aw)                      # citations counted up to the end of 2016 only
mf = sm.main_field(o1e)
A = p1.join(base, how="inner").join(mf).join(home.rename("home"))
A["any_intl"] = (c1.loc[A.index, "nI"] > 0).astype(int)
A["bq"] = sm.quantile_groups(A["base_rank"], [A["fld"]], k=5)
Ac = A[A["RD"].notna()]
ids1 = np.sort(o1e["aid"].unique()); bq1 = A["bq"].reindex(ids1).fillna(0).to_numpy(int)
odds = lambda x: x / (1 - x)


def stat_sel(n4, h4, m):
    c = cells4(n4, h4["y"]); both, pI, pD = rates_of(c); n = c["nI"] + c["nD"]
    with np.errstate(invalid="ignore", divide="ignore"):
        q = c["nI"] / n; S = (c["hI"] + c["hD"]) / n
    out = {}
    for k in range(1, 6):
        a_ = (bq1 == k) & (n > 0); b_ = (bq1 == k) & both
        mI, mD = wm(pI[b_], m[b_]), wm(pD[b_], m[b_])
        out.update({f"q{k}": wm(q[a_], m[a_]), f"RD{k}": mI - mD, f"RR{k}": mI / mD, f"OR{k}": odds(mI) / odds(mD)})
    H, L = (bq1 == 5) & both, (bq1 == 1) & both
    grp = lambda s: {"pD": pD[s], "q": q[s], "RD": (pI - pD)[s], "S": S[s]}
    out.update({"gg_" + k: v_ for k, v_ in E.group_gap(grp(H), grp(L), m[H], m[L])[0].items()})
    return out


BS2 = two_way(o1e, stat_sel)
rows = []
for k, gq in A.groupby("bq"):
    gc = gq[gq.RD.notna()]; rr = gc.pI.mean() / gc.pD.mean(); orr = odds(gc.pI.mean()) / odds(gc.pD.mean())
    rows.append((k, len(gq), len(gc), pp(gq.any_intl.mean()), pp(gq.q.mean()), *[pp(v) for v in iv(gq.q.mean(), BS2[f"q{k}"])[:2]], pp(gc.pD.mean()), pp(gc.pI.mean()),
                 pp(gc.RD.mean()), *[pp(v) for v in iv(gc.RD.mean(), BS2[f"RD{k}"])[:2]], rr, *iv(rr, BS2[f"RR{k}"])[:2], orr, pp((gc.RD > 0).mean())))
T_SEL = pd.DataFrame(rows, columns=["quintile", "researchers", "comparable", "any_intl", "q", "q_lo", "q_hi", "pD", "pI", "RD", "RD_lo", "RD_hi", "RR", "RR_lo", "RR_hi", "OR", "share_pos"])
T_SEL.to_csv(os.path.join(RES, "baseline_quintiles.csv"), index=False); print(T_SEL.round(2).to_string(index=False))
num("nBase", len(A), "{:,.0f}"); num("nBaseComp", len(Ac), "{:,.0f}")
for k, nm in ((1, "Low"), (5, "High")):
    r = T_SEL[T_SEL.quintile == k].iloc[0]
    num("selQ" + nm, r.q); num("selAny" + nm, r.any_intl); num("selRD" + nm, r.RD); num("selRR" + nm, r.RR, "{:.2f}"); num("selPD" + nm, r.pD); num("selPI" + nm, r.pI)
    num("selOR" + nm, r.OR, "{:.2f}"); num("selN" + nm, int(r.researchers), "{:,.0f}"); num("selNcomp" + nm, int(r.comparable), "{:,.0f}")
A2 = A.copy(); z = lambda s: (s - s.mean()) / s.std()
A2["z_base"] = z(A2["base_rank"]); A2["z_vol"] = z(np.log(A2["base_frac"])); A2["fh"] = A2["fld"].astype(str) + "_" + A2["home"]
rows = []
for lab, f, dat in [("International share", "q ~ z_base + z_vol | fh", A2), ("Any international paper", "any_intl ~ z_base + z_vol | fh", A2),
                    ("International share, given prior share", "q ~ z_base + z_vol + base_q | fh", A2), ("Individual premium", "RD ~ z_base + z_vol | fh", A2[A2.RD.notna()])]:
    td = pf.feols(f, dat, vcov="hetero").tidy()
    rows.append((lab, pp(td.loc["z_base", "Estimate"]), pp(td.loc["z_base", "Std. Error"]), pp(td.loc["z_vol", "Estimate"]), pp(td.loc["z_vol", "Std. Error"]), len(dat)))
T_SELREG = pd.DataFrame(rows, columns=["outcome", "b_rank", "se_rank", "b_volume", "se_volume", "n"]); T_SELREG.to_csv(os.path.join(RES, "selection_regressions.csv"), index=False)
print(T_SELREG.round(2).to_string(index=False))
num("selRegQ", T_SELREG.b_rank[0]); num("selRegAny", T_SELREG.b_rank[1]); num("selRegQprior", T_SELREG.b_rank[2]); num("selRegRD", T_SELREG.b_rank[3])
bd_ = sm.baseline(works, aw, domestic_only=True); Ad = p1.join(bd_, how="inner").join(mf); Ad["bq"] = sm.quantile_groups(Ad["base_rank"], [Ad["fld"]], k=5)
num("selDomQLow", pp(Ad[Ad.bq == 1].q.mean())); num("selDomQHigh", pp(Ad[Ad.bq == 5].q.mean()))

# %% Question 3: accounting for the success gap between strong and weak prior performers
Hq, Lq = Ac[Ac.bq == 5], Ac[Ac.bq == 1]
gg, Hh, Ll = E.group_gap(Hq, Lq); assert abs(gg["residual"]) < 1e-10
T_GG = pd.DataFrame([(k, pp(gg[k]), *[pp(v) for v in iv(gg[k], BS2["gg_" + k])[:2]], pp(gg[k] / gg["gap"])) for k in ("gap", "baseline", "participation", "premium", "sorting")],
                    columns=["term", "estimate", "lo", "hi", "share"])
T_GG.to_csv(os.path.join(RES, "group_gap.csv"), index=False); print(T_GG.round(2).to_string(index=False))
T_GIN = pd.DataFrame([Hh, Ll], index=["top", "bottom"]).assign(researchers=[len(Hq), len(Lq)]); T_GIN.to_csv(os.path.join(RES, "group_terms.csv"))
for r in T_GG.itertuples():
    num("gg" + r.term.title(), r.estimate); num("gg" + r.term.title() + "Share", r.share, "{:.0f}")
num("ggSH", pp(Hh["S"])); num("ggSL", pp(Ll["S"])); num("ggCovH", pp(Hh["cov"]), "{:.2f}"); num("ggCovL", pp(Ll["cov"]), "{:.2f}")

# two-window Bennet split, 2012-2016 -> 2017-2021
o0 = sm.observations(works, aw, sm.P0); n0 = o0.groupby("aid").size()
c0 = E.cells(o0[o0["aid"].isin(n0[n0 >= sm.MIN_PAPERS].index)])
bn = E.bennet(c0, c1); assert bn["residual"].abs().max() < 1e-10
bn["dq"] = bn.q1 - bn.q0
bn["grp"] = pd.cut(bn.dq, [-1, -0.1, 0.1, 1], labels=["fell by $>10$ points", "changed by $\\leq 10$ points", "rose by $>10$ points"])
rows = [("All supported researchers", len(bn), pp(bn.q0.mean()), pp(bn.q1.mean()), pp(bn.dS.mean()), pp(bn.M.mean()), pp(bn.W.mean()))]
rows += [(f"Intl. share {k}", len(gk), pp(gk.q0.mean()), pp(gk.q1.mean()), pp(gk.dS.mean()), pp(gk.M.mean()), pp(gk.W.mean())) for k, gk in bn.groupby("grp", observed=True)]
T_BEN = pd.DataFrame(rows, columns=["group", "researchers", "q0", "q1", "dS", "M", "W"]); T_BEN.to_csv(os.path.join(RES, "bennet.csv"), index=False); print(T_BEN.round(2).to_string(index=False))
num("benN", len(bn), "{:,.0f}"); num("benBothWindows", len(c0.index.intersection(c1.index)), "{:,.0f}"); num("benDS", pp(bn.dS.mean())); num("benM", pp(bn.M.mean())); num("benW", pp(bn.W.mean()))
num("benQzero", pp(bn.q0.mean())); num("benQone", pp(bn.q1.mean())); vM, vW, cMW, vS = bn.M.var(), bn.W.var(), np.cov(bn.M, bn.W)[0, 1], bn.dS.var()        # Var(dS) = Var(M) + Var(W) + 2 Cov(M, W)
assert abs(vM + vW + 2 * cMW - vS) < 1e-12
num("benVarM", pp((vM + cMW) / vS)); num("benVarMown", pp(vM / vS)); num("benVarWown", pp(vW / vS)); num("benCovShare", pp(2 * cMW / vS)); num("benMrose", T_BEN.M.iloc[3]); num("benMfell", T_BEN.M.iloc[1])
num("benTopZero", pp(o0.drop_duplicates("wid").y.mean())); num("benTopOne", pp(w1.y.mean())); num("benResid", "{:.0e}".format(bn["residual"].abs().max()))

# %% Question 4a: heterogeneity by country, field and career cohort
first = aw.merge(works[["wid", "year"]], on="wid").groupby("aid")["year"].min()
P = p1.join(home.rename("home")).join(mf); P["first"] = first.reindex(P.index)
P["cohort"] = pd.cut(P["first"], [0, 2012, 2016, 2021], labels=["Active by 2012", "Entered 2013--2016", "Entered 2017--2021"])
d = d.join(mf[["fldn", "domn"]].rename(columns={"fldn": "mfld", "domn": "mdom"}), on="aid"); d["cohort"] = d["aid"].map(P["cohort"])


def het(col_p, col_d, min_auth=200):
    rows = []
    for k, gp in P.groupby(col_p, observed=True):
        gc = gp[gp.RD.notna()]; gd_ = d[d[col_d] == k]
        if len(gp) < min_auth: continue
        a_ = pf.feols("y ~ intl | aid + subyear", gd_, vcov=VC).tidy().loc["intl"]; b_ = pf.feols("y ~ intl + ln_team | aid + subyear", gd_, vcov=VC).tidy().loc["intl"]
        rows.append((k, len(gp), len(gc), pp(gp.q.mean()), pp(gc.pD.mean()), pp(gc.pI.mean()), pp(gc.RD.mean()), gc.pI.mean() / gc.pD.mean(),
                     pp(a_["Estimate"]), pp(a_["Std. Error"]), pp(b_["Estimate"]), pp(b_["Std. Error"])))
    return pd.DataFrame(rows, columns=["group", "researchers", "comparable", "q", "pD", "pI", "RD", "RR", "beta", "se", "beta_team", "se_team"])


H_COUNTRY = het("home", "home"); H_COUNTRY["group"] = H_COUNTRY["group"].map(COUNTRY)
H_FIELD = het("fldn", "mfld"); H_DOMAIN = het("domn", "mdom"); H_COHORT = het("cohort", "cohort")
for nm, T in (("country", H_COUNTRY), ("field", H_FIELD), ("domain", H_DOMAIN), ("cohort", H_COHORT)):
    T.to_csv(os.path.join(RES, f"heterogeneity_{nm}.csv"), index=False)
print(H_COUNTRY.round(2).to_string(index=False)); print(H_COHORT.round(2).to_string(index=False)); print(H_FIELD.sort_values("beta").round(2).to_string(index=False))
num("hetCountryMin", H_COUNTRY.RD.min()); num("hetCountryMax", H_COUNTRY.RD.max()); num("hetCountryMinName", H_COUNTRY.loc[H_COUNTRY.RD.idxmin(), "group"]); num("hetCountryMaxName", H_COUNTRY.loc[H_COUNTRY.RD.idxmax(), "group"])
num("hetFieldMin", H_FIELD.beta.min()); num("hetFieldMax", H_FIELD.beta.max()); num("hetFieldN", len(H_FIELD), "{:.0f}"); num("hetFieldPos", int((H_FIELD.beta - 1.96 * H_FIELD.se > 0).sum()), "{:.0f}")
num("hetFieldTeamPos", int((H_FIELD.beta_team - 1.96 * H_FIELD.se_team > 0).sum()), "{:.0f}")
for r in H_DOMAIN.itertuples():
    num("hetDom" + r.group.split()[0], r.RD)
for r, k in zip(H_COHORT.itertuples(), ("Old", "Mid", "New")):
    num("hetCoh" + k, r.RD); num("hetCohRR" + k, r.RR, "{:.2f}")
num("hetMedicine", float(H_FIELD[H_FIELD.group == "Medicine"].beta.iloc[0])); num("hetChemistry", float(H_FIELD[H_FIELD.group == "Chemistry"].beta.iloc[0]))
num("hetPhysTeam", float(H_FIELD[H_FIELD.group == "Physics and Astronomy"].beta_team.iloc[0]))

# %% Question 4b: journal placement (Q1) versus citation success
dj = d[d["q_best"].notna()].copy(); dj["q1"] = (dj["q_best"] == 1).astype(int)
cQ, cY = E.cells(dj, y="q1"), E.cells(dj, y="y"); pQ, pY = E.premiums(cQ), E.premiums(cY); bj = pQ["RD"].notna()
def stat_q(n4, h4, m):
    out = {}
    for y_ in ("q1", "y"):
        c = cells4(n4, h4[y_]); s = E.gap_split(c); both, pI, pD = rates_of(c)
        out.update({y_ + "_" + k: s[k] for k in SPLIT}); out[y_ + "_RD"] = wm((pI - pD)[both], m[both]); out[y_ + "_share"] = s["within"] / s["G"]
    return out


BSQ = two_way(dj, stat_q, ys=("q1", "y"))
rows = []; GQ = {}
for lab, y_, pr, cl in (("Q1 journal placement", "q1", pQ, cQ), ("Top-10% citation success", "y", pY, cY)):
    gq_ = E.gap_split(cl); GQ[y_] = gq_; assert gq_["residual"] < 1e-10
    lo, hi, _ = iv(pr.RD[bj].mean(), BSQ[y_ + "_RD"]); slo, shi, _ = iv(gq_["within"] / gq_["G"], BSQ[y_ + "_share"])
    rows.append((lab, pp(pr.pD[bj].mean()), pp(pr.pI[bj].mean()), pp(pr.RD[bj].mean()), pp(lo), pp(hi), pr.pI[bj].mean() / pr.pD[bj].mean(),
                 *[pp(gq_[k]) for k in SPLIT], pp(gq_["within"] / gq_["G"]), pp(slo), pp(shi), pp(gq_["within_refD"] / gq_["G"]), pp(gq_["within_refI"] / gq_["G"]),
                 pp(gq_["pi_I"]), pp(gq_["pi_D"]), pp(gq_["mu_IO"]), pp(gq_["mu_IC"]), pp(gq_["mu_DO"]), pp(gq_["mu_DC"])))
T_Q = pd.DataFrame(rows, columns=["outcome", "pD", "pI", "RD", "lo", "hi", "RR"] + SPLIT + ["within_share", "share_lo", "share_hi", "share_refD", "share_refI",
                                  "pi_I", "pi_D", "mu_IO", "mu_IC", "mu_DO", "mu_DC"])
T_Q.to_csv(os.path.join(RES, "q1_vs_citation.csv"), index=False); print(T_Q.round(2).T.to_string())
rows = []
for lab, f, dat in [("Q1: researcher and subfield-year effects", "q1 ~ intl | aid + subyear", dj), ("Q1: + log team size", "q1 ~ intl + ln_team | aid + subyear", dj),
                    ("Top 10%: researcher and subfield-year effects", "y ~ intl | aid + subyear", dj), ("Top 10%: + log team size", "y ~ intl + ln_team | aid + subyear", dj),
                    ("Top 10%: + journal quartile effects", "y ~ intl | aid + subyear + q_best", dj), ("Top 10%: Q1 papers only", "y ~ intl | aid + subyear", dj[dj.q1 == 1])]:
    co = pf.feols(f, dat, vcov=VC).tidy().loc["intl"]; rows.append((lab, pp(co["Estimate"]), pp(co["Std. Error"]), len(dat)))
T_QFE = pd.DataFrame(rows, columns=["model", "beta", "se", "obs"]); T_QFE.to_csv(os.path.join(RES, "q1_models.csv"), index=False); print(T_QFE.round(2).to_string(index=False))
wj = dj.drop_duplicates("wid")
JOINT = pd.crosstab(wj["intl"], [wj["q1"], wj["y"]], normalize="index"); JOINT.to_csv(os.path.join(RES, "q1_joint_classification.csv"))
cov_t = d.assign(obs=d.q_best.notna()).groupby("ctype")["obs"].mean()
ok3 = (cQ.nI >= 3) & (cQ.nD >= 3)
num("qCov", pp(len(dj) / len(d))); num("qCovIntl", pp(cov_t["INTL"])); num("qCovSolo", pp(cov_t["SOLO"])); num("qCovSoc", pp(d[d.mdom == "Social Sciences"].q_best.notna().mean()))
num("qN", len(cQ), "{:,.0f}"); num("qNcomp", int(bj.sum()), "{:,.0f}"); num("qWorks", len(wj), "{:,.0f}")
for k, r in zip(("Q", "T"), T_Q.itertuples()):
    for f_ in ("pD", "pI", "RD", "G", "G_common", "support", "within", "sorting"):
        num(f"q{k}{f_}".replace("_", ""), getattr(r, f_))
    num(f"q{k}RR", r.RR, "{:.2f}"); num(f"q{k}share", r.within_share, "{:.0f}"); num(f"q{k}shareLo", r.share_lo, "{:.0f}"); num(f"q{k}shareHi", r.share_hi, "{:.0f}")
    num(f"q{k}shareD", r.share_refD, "{:.0f}"); num(f"q{k}shareI", r.share_refI, "{:.0f}"); num(f"q{k}compShare", 100 - r.within_share, "{:.0f}")
    num(f"q{k}muDO", r.mu_DO); num(f"q{k}muDC", r.mu_DC); num(f"q{k}piD", r.pi_D); num(f"q{k}piI", r.pi_I)
num("qCorr", pQ.RD[ok3].corr(pY.RD[ok3]), "{:.2f}"); num("qCorrN", int(ok3.sum()), "{:,.0f}")
for k_, nm in ((5, "Five"), (10, "Ten"), (20, "Twenty")):          # the correlation of two noisy premiums is attenuated
    okk = (cQ.nI >= k_) & (cQ.nD >= k_); num("qCorr" + nm, pQ.RD[okk].corr(pY.RD[okk]), "{:.2f}"); num("qCorrN" + nm, int(okk.sum()), "{:,.0f}")
T_QFLOW = pd.DataFrame([("Main cohort, papers of eligible researchers", o1e["wid"].nunique(), len(o1e), len(c1), int(comp.sum())),
                        ("\\quad of which with a journal quartile", len(wj), len(dj), len(cQ), int(bj.sum()))], columns=["sample", "papers", "pairs", "researchers", "comparable"])
T_QFLOW.to_csv(os.path.join(RES, "q1_sample_flow.csv"), index=False); print(T_QFLOW.to_string(index=False))
num("qPairs", len(dj), "{:,.0f}"); num("qWorkCov", pp(len(wj) / o1e["wid"].nunique())); num("nWorksElig", o1e["wid"].nunique(), "{:,.0f}")
for k, r in zip(("qfeQ", "qfeQteam", "qfeT", "qfeTteam", "qfeTquart", "qfeTinQ"), T_QFE.itertuples()):
    num(k, r.beta)
num("qQuartShare", pp(1 - T_QFE.beta[4] / T_QFE.beta[2]), "{:.0f}")
num("qShareQoneIntl", pp(wj[wj.intl == 1].q1.mean())); num("qShareQoneDom", pp(wj[wj.intl == 0].q1.mean()))
num("qTopInQIntl", pp(wj[(wj.intl == 1) & (wj.q1 == 1)].y.mean())); num("qTopInQDom", pp(wj[(wj.intl == 0) & (wj.q1 == 1)].y.mean()))
num("qWorstDiff", pp((works.q_best.notna() & (works.q_best != works.q_worst)).sum() / works.q_best.notna().sum()), "{:.0f}")
dj["q1w"] = (dj["q_worst"] == 1).astype(int)
num("qfeQworst", pp(pf.feols("q1w ~ intl | aid + subyear", dj, vcov=VC).tidy().loc["intl", "Estimate"]))

# %% Robustness: the sensitivity matrix
orc = aw.groupby("aid")["orcid"].max()


def run_spec(name, window=sm.P1, intl="strict", min_papers=sm.MIN_PAPERS, min_cell=1, outcome="t10", filt=None, frozen=False, recip=False, **kw):
    o = sm.observations(works, aw, window, intl=intl, **kw)
    if filt is not None: o = filt(o)
    if outcome == "t1": o = o[o.t1.notna()].copy(); o["y"] = o.t1.astype(int)
    if outcome == "fwci": o = o[o.fwci.notna()].copy(); o["y"] = np.log1p(o.fwci)
    if outcome == "own": o = o.assign(y=o["wid"].map(OWN)); o = o[o.y.notna()].copy()
    if frozen:                                                   # the researchers of the main specification, whatever remains of their papers
        o = o[o.aid.isin(c1.index)].copy()
    else:
        n = o.groupby("aid").size(); o = o[o.aid.isin(n[n >= min_papers].index)].copy()
    o["wt"] = 1.0 / o.groupby("wid")["aid"].transform("size") if recip else 1.0      # reciprocal weights: every paper counts once
    a, ids = pd.factorize(o["aid"], sort=True)
    c = pd.DataFrame(E.weighted_cells(a, o["intl"].to_numpy(float), o["y"].to_numpy(float), o["wt"].to_numpy(float), len(ids)), index=ids)
    ok = (c.nI >= min_cell) & (c.nD >= min_cell) if min_cell > 1 else (c.nI > 0) & (c.nD > 0)
    rd = (c.hI / c.nI - c.hD / c.nD)[ok]; gq_ = E.gap_split(c); rr_ = (c.hI / c.nI)[ok].mean() / (c.hD / c.nD)[ok].mean()
    o["subyear"] = o["sub"].fillna("NA") + "_" + o["year"].astype(str); o["ln_team"] = np.log(o.n_auth)
    kw_ = dict(vcov=VC, weights="wt") if recip else dict(vcov=VC)
    b1 = pf.feols("y ~ intl | aid + subyear", o, **kw_).tidy().loc["intl"]; b2 = pf.feols("y ~ intl + ln_team | aid + subyear", o, **kw_).tidy().loc["intl"]
    s = 1 if outcome == "fwci" else 100
    return dict(spec=name, researchers=len(c), comparable=int(ok.sum()), RD=s * rd.mean(), RR=rr_, pD=s * (c.hD / c.nD)[ok].mean(), G=s * gq_["G"], within_share=100 * gq_["within"] / gq_["G"],
                share_refD=100 * gq_["within_refD"] / gq_["G"], share_refI=100 * gq_["within_refI"] / gq_["G"], support=s * gq_["support"],
                beta=s * b1["Estimate"], se=s * b1["Std. Error"], beta_team=s * b2["Estimate"], se_team=s * b2["Std. Error"])


ROBSPECS = [("Main specification", {}), ("No cap on the number of authors", dict(max_authors=10**6)), ("At most 20 authors", dict(max_authors=20)),
            ("At most 10 authors", dict(max_authors=10)), ("Main researchers, papers with at most 20 authors", dict(max_authors=20, frozen=True)),
            ("Main researchers, papers with at most 10 authors", dict(max_authors=10, frozen=True)), ("Each paper counted once (reciprocal weights)", dict(recip=True)),
            ("Inclusive international coding", dict(intl="inclusive")),
            ("Incomplete domestic bylines excluded", dict(drop_incomplete=True)), ("All source types", dict(journal_only=False)),
            ("At least 3 papers per researcher", dict(min_papers=3)), ("At least 10 papers per researcher", dict(min_papers=10)),
            ("At least 3 papers of each type", dict(min_cell=3)), ("At least 5 papers of each type", dict(min_cell=5)),
            ("Cohort 2017--2022", dict(window=(2017, 2022))), ("Cohort 2012--2016", dict(window=(2012, 2016))),
            ("Researchers with an ORCID", dict(filt=lambda o: o[o.aid.map(orc).fillna(0).astype(bool)])),
            ("English-language papers", dict(filt=lambda o: o[o.lang.eq("en")])),
            ("Outcome: top 1%", dict(outcome="t1")), ("Outcome: top 10% within the sample", dict(outcome="own")), ("Outcome: log(1+FWCI)", dict(outcome="fwci"))]
ROB = pd.DataFrame([run_spec(n, **k) for n, k in ROBSPECS]); ROB.to_csv(os.path.join(RES, "robustness.csv"), index=False); print(ROB.round(2).to_string(index=False))
R_ = ROB.set_index("spec"); TEAM = list(R_.index[1:7]); OUTC = list(R_.index[-3:])
core = R_.drop(index=TEAM + OUTC)                                # coding and sampling variants, including the main specification
assert abs(R_.loc["Main specification", "RD"] - pp(mRD)) < 1e-9 and abs(R_.loc["Main specification", "within_share"] - pp(g["within"] / g["G"])) < 1e-9
num("robN", len(ROB) - 1, "{:.0f}"); num("robMin", core.RD.min()); num("robMax", core.RD.max()); num("robShareMin", core.within_share.min(), "{:.0f}"); num("robShareMax", core.within_share.max(), "{:.0f}")
num("robTeamMin", core.beta_team.min()); num("robTeamMax", core.beta_team.max())
for nm, k in (("NoCap", TEAM[0]), ("Twenty", TEAM[1]), ("Ten", TEAM[2]), ("FrozenTwenty", TEAM[3]), ("FrozenTen", TEAM[4]), ("Recip", TEAM[5])):
    num("rob" + nm, R_.loc[k, "RD"]); num("rob" + nm + "G", R_.loc[k, "G"]); num("rob" + nm + "Share", R_.loc[k, "within_share"], "{:.0f}"); num("rob" + nm + "Beta", R_.loc[k, "beta"]); num("rob" + nm + "Team", R_.loc[k, "beta_team"])
num("robNoCapSupport", R_.loc[TEAM[0], "support"]); num("robNoCapShareD", R_.loc[TEAM[0], "share_refD"], "{:.0f}"); num("robNoCapShareI", R_.loc[TEAM[0], "share_refI"], "{:.0f}"); num("robTeamShareMin", R_.loc[TEAM[1:], "within_share"].min(), "{:.0f}"); num("robTeamShareMax", R_.loc[TEAM[1:], "within_share"].max(), "{:.0f}")
num("robTopOne", R_.loc[OUTC[0], "RD"]); num("robTopOneBeta", R_.loc[OUTC[0], "beta"]); num("robFwci", R_.loc[OUTC[2], "beta"], "{:.2f}"); num("robFwciTeam", R_.loc[OUTC[2], "beta_team"], "{:.2f}")
num("robOwnRR", R_.loc[OUTC[1], "RR"], "{:.2f}"); num("robOwnPD", R_.loc[OUTC[1], "pD"]); num("robOwnTeamShare", 100 * (1 - R_.loc[OUTC[1], "beta_team"] / R_.loc[OUTC[1], "beta"]), "{:.0f}")
num("robOwn", R_.loc[OUTC[1], "RD"]); num("robOwnG", R_.loc[OUTC[1], "G"]); num("robOwnShare", R_.loc[OUTC[1], "within_share"], "{:.0f}"); num("robOwnBeta", R_.loc[OUTC[1], "beta"]); num("robOwnTeam", R_.loc[OUTC[1], "beta_team"])
num("recipFocal", len(o1e) / o1e["wid"].nunique(), "{:.1f}")

# %% Narrative guards: verbal statements of the paper must hold in the data
def check_claims():
    g_ = lambda k: float(str(NUM[k]).replace(",", ""))
    tc = T_TYPES.set_index(["type", "reference"])["RD"]
    tc = T_TYPES[T_TYPES["sample"] == "pairwise"].set_index(["type", "reference"])["RD"]; t3 = T_TYPES[T_TYPES["sample"] == "three types"].set_index(["type", "reference"])["RD"]
    C = [("identities close to machine precision", max(g["residual"], GQ["q1"]["residual"], abs(gg["residual"]), bn["residual"].abs().max()) < 1e-10),
         ("about four fifths of the paper-level citation gap is within researchers under every convention", all(76 <= g_(k) <= 86 for k in ("withinShare", "withinShareD", "withinShareI"))),
         ("sorting and unequal support together are about a fifth of the citation gap", 14 <= g_("sortingShare") + g_("supportShare") <= 24),
         ("resampling papers as well as researchers widens the intervals", g_("bootRatio") > 1.3),
         ("team size: the coefficient at a given team size is about half", 45 <= g_("teamShare") <= 55),
         ("the international step is more than four times the domestic inter-institutional step, also on a common sample",
          tc[("INTL", "DOM")] > 4 * tc[("DOM", "INST")] and t3[("INTL", "DOM")] > 4 * t3[("DOM", "INST")] and g_("ladFeIntlStep") > 4 * g_("ladFeDomStep")),
         ("premium rises with the number of countries", g_("doseTwo") < g_("doseThree") < g_("doseFour")),
         ("premium is smaller when the researcher leads", g_("roleLead") < g_("roleSup") and g_("roleLeadTeam") < g_("roleSupTeam")),
         ("positive premiums: bound below one half, normal model above three quarters, well-measured researchers in between or above", g_("dispLower") < 50 and g_("dispSharePos") > 75
          and g_("dispPosFive") < g_("dispPosTen") < g_("dispPosTwenty")),
         ("participation rises with prior performance", T_SEL.q.is_monotonic_increasing and T_SEL.any_intl.is_monotonic_increasing),
         ("absolute premium larger, ratio and odds ratio smaller in the top quintile", g_("selRDHigh") > g_("selRDLow") and g_("selRRHigh") < g_("selRRLow") and g_("selORHigh") < g_("selORLow")),
         ("weakest quintile: international papers about twice as likely to succeed", 1.9 <= g_("selRRLow") <= 2.4),
         ("participation and premium account for less than a fifth of the group gap", g_("ggParticipation") + g_("ggPremium") < 0.2 * g_("ggGap")),
         ("mix term accounts for little of the variance of the change in success", g_("benVarM") < 10 and g_("benVarMown") < 15),
         ("coefficient positive in every reported field", int(NUM["hetFieldPos"]) == int(NUM["hetFieldN"])),
         ("non-international success rates differ by more than a factor of two across countries", T_SAMPLE.top_dom[:-1].max() > 2 * T_SAMPLE.top_dom[:-1].min()),
         ("Q1 and citation premiums are similar in size", abs(g_("qQRD") - g_("qTRD")) < 1.5),
         ("within share clearly lower for Q1 than for citations under every convention", max(g_("qQshare"), g_("qQshareD"), g_("qQshareI")) + 10 < min(g_("qTshare"), g_("qTshareD"), g_("qTshareI"))),
         ("on the papers with a quartile neither within share moves by more than two points with the reference rates",
          max(abs(T_Q.share_refD - T_Q.within_share).max(), abs(T_Q.share_refI - T_Q.within_share).max()) <= 2),
         ("premium of six to eight points for papers with at most 10 or 20 authors, ten to eleven up to 100 authors",
          6 <= g_("robTen") <= g_("robTwenty") <= 8.5 and 10 <= g_("RD") <= g_("robRecip") <= 11.5),
         ("Q1: unequal support is a sizeable part of the gap, larger than for citations", g_("qQsupport") > 2 and g_("qQsupport") > 2 * g_("qTsupport")),
         ("the correlation of the two premiums is weak and rises with the number of papers", g_("qCorr") < g_("qCorrFive") < g_("qCorrTen") < g_("qCorrTwenty") < 0.5),
         ("holding the journal quartile fixed changes the citation coefficient little", g_("qQuartShare") < 25),
         ("spike at zero: mostly researchers without any top-10% paper", ((p2.pI == 0) & (p2.pD == 0))[p2.RD == 0].mean() > 0.8),
         ("the indicator follows the four-year citation window", g_("audRhoWindow") > 0.99 and g_("audRhoTotal") < 0.97 and g_("audTopUncited") == 0),
         ("citations to 2016 are recovered from the annual counts", g_("audBaseShare") > 99 and g_("valRho") > 0.99 and g_("audSubRho") > 0.99),
         ("within share between two thirds and five sixths across team-size and weighting variants", 60 <= g_("robTeamShareMin") and g_("robTeamShareMax") <= 86),
         ("every leading role has a smaller coefficient than other authors, with and without team size, by position alone and in every domain",
          max(g_("roleFirst"), g_("roleLast"), g_("roleCorr")) < g_("roleOther") and max(g_("roleFirstTeam"), g_("roleLastTeam"), g_("roleCorrTeam")) < g_("roleOtherTeam")
          and g_("rolePosLead") < g_("rolePosSup") and g_("rolePosLeadTeam") < g_("rolePosSupTeam") and g_("roleDomN") == 4),
         ("team sizes overlap: about two thirds of international observations have a matched cell, and the matched coefficient is close to the band model",
          60 <= g_("ovlIntl") <= 75 and abs(g_("feCell") - g_("feBands")) < 1),
         ("matched cells: about four points for two to five authors, largest above twenty authors", T_OVL.premium[1:4].between(3.5, 4.5).all() and T_OVL.premium.idxmax() == 6),
         ("top-10% rate above its nominal level in every year and domain", g_("prevYearMin") > 10 and g_("prevDomMin") > 10),
         ("outcome ranked within the sample: one paper in ten, smaller premium in points, similar within share and team-size attenuation",
          9 <= g_("ownRate") <= 10.5 and g_("robOwn") < g_("RD") and abs(g_("robOwnShare") - g_("withinShare")) <= 5 and abs(g_("robOwnTeamShare") - g_("teamShare")) <= 8),
         ("twenty alternative specifications", len(ROB) == 21)]
    out = pd.DataFrame(C, columns=["claim", "holds"]); out.to_csv(os.path.join(RES, "claims_check.csv"), index=False)
    print(out.to_string(index=False))
    assert out["holds"].all(), "a verbal statement of the paper no longer holds: " + "; ".join(out.loc[~out.holds, "claim"])


check_claims()

# %% Figures
# Figure: where the raw advantage comes from, and what survives the controls
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1, 1], "wspace": 1.05})
ax = axs[0]
for i, r in enumerate([g, GQ["q1"]]):
    left = 0
    for term, col in (("within", C_INTL), ("sorting", C_DOM), ("support", C_GREY)):
        v = 100 * r[term]; ax.barh(i, v, left=left if v >= 0 else 0, color=col, height=0.5, edgecolor="white")
        if abs(v) >= 1.5: ax.text((left if v >= 0 else 0) + v / 2, i, f"{v:.1f}", ha="center", va="center", color="white", fontsize=7)
        else: ax.text(left + max(v, 0) + 0.3, i + 0.02, f"{v:.1f}", ha="left", va="center", color=col, fontsize=7)
        left += max(v, 0)
    ax.plot([100 * r["G"]] * 2, [i - 0.34, i + 0.34], color="black", lw=1.2)
    ax.text(100 * r["G"], i - 0.37, f"paper-level gap {100 * r['G']:.1f}", ha="center", va="bottom", fontsize=7)
ax.set_yticks([0, 1]); ax.set_yticklabels(["Top-10% citation\nsuccess", "Q1 journal\nplacement"]); ax.set_ylim(1.5, -0.7); ax.axvline(0, color="black", lw=0.6)
ax.set_xlabel("International minus non-international,\nresearcher\u2013paper observations (percentage points)"); ax.set_xlim(0, 21)
ax.set_title("Most of the gap lies within researchers", pad=10)
hd = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (C_INTL, C_DOM, C_GREY)]
ax.legend(hd, ["within researcher", "sorting of comparable researchers", "unequal support (one-mode researchers)"], loc="upper left", bbox_to_anchor=(-0.42, -0.36), ncol=1, handlelength=1.0)
letter(ax, "a")
ax = axs[1]; yy = np.arange(len(T_FE))[::-1]
ax.errorbar(T_FE.beta, yy, xerr=[T_FE.beta - T_FE.lo, T_FE.hi - T_FE.beta], fmt="o", color=C_INTL, ms=4, capsize=2, lw=1)
for v, y_ in zip(T_FE.beta, yy):
    ax.text(v, y_ + 0.22, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
ax.set_yticks(yy); ax.set_yticklabels(["Pooled, no controls", "Subfield-year effects", "Researcher effects", "Researcher and\nsubfield-year effects", "+ log team size", "+ team-size bands", "Researcher-by-band and\nsubfield-year effects"])
ax.set_xlim(0, 18); ax.set_ylim(-0.6, len(T_FE) - 0.2)
ax.set_xlabel("Coefficient of international paper\n(percentage points)"); ax.set_title("At a given team size the coefficient halves", pad=10); letter(ax, "b")
save(fig, "fig_gap")

# Figure: distribution of individual premiums
fig, ax = plt.subplots(figsize=(3.6, 2.7))
ax.hist(100 * p2.RD, bins=np.linspace(-100, 100, 41), color=C_GREY, alpha=0.6, density=True, label="observed premiums")
xs = np.linspace(-60, 80, 400); ax.plot(xs, norm.pdf(xs, 100 * p2.RD.mean(), 100 * tau), color=C_INTL, lw=1.6, label="normal model with the estimated\nmean and noise-corrected spread")
ax.axvline(0, color="black", lw=0.6)
ax.set_xlim(-75, 100); ax.set_xlabel("International premium of a researcher\n(percentage points)"); ax.set_ylabel("Density"); ax.set_yticks([])
ax.set_title("Observed premiums are noisier than the underlying ones"); ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.3), ncol=2, handlelength=1.2, columnspacing=1.2)
save(fig, "fig_distribution")

# Figure: prior performance, participation and premium
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.2), gridspec_kw={"wspace": 0.5}); x = T_SEL.quintile
for ax, col, lo, hi, yl, tt, c_ in ((axs[0], "q", "q_lo", "q_hi", "Share of papers (%)", "International share rises", C_INTL),
                                    (axs[1], "RD", "RD_lo", "RD_hi", "Percentage points", "Absolute premium rises", C_INTL),
                                    (axs[2], "RR", "RR_lo", "RR_hi", "Ratio of success rates", "Relative premium falls", C_DOM)):
    ax.errorbar(x, T_SEL[col], yerr=[T_SEL[col] - T_SEL[lo], T_SEL[hi] - T_SEL[col]], fmt="o-", color=c_, ms=4, capsize=2, lw=1)
    ax.set_xticks(x); ax.set_xticklabels(["lowest", "2", "3", "4", "highest"]); ax.set_ylabel(yl); ax.set_title(tt); ax.margins(0.08, 0.25)
axs[1].set_xlabel("Quintile of prior performance (papers of 2012\u20132016, citations received by the end of 2016, ranked within field)")
for ax, s_ in zip(axs, "abc"): letter(ax, s_)
save(fig, "fig_baseline")

# Figure: heterogeneity across fields and countries
Hf = H_FIELD.sort_values("beta").reset_index(drop=True); Hc = H_COUNTRY.sort_values("beta").reset_index(drop=True)
fig = plt.figure(figsize=(7.2, 4.0)); gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1], height_ratios=[1, 1.2], wspace=0.5)
axa = fig.add_subplot(gs[:, 0]); axb = fig.add_subplot(gs[0, 1])
for ax, T, tt in ((axa, Hf, "Positive in every field"), (axb, Hc, "Similar across the six countries")):
    yy = np.arange(len(T))
    ax.errorbar(T.beta, yy + 0.13, xerr=1.96 * T.se, fmt="o", color=C_INTL, ms=3.5, lw=0.9, label="researcher and subfield-year effects")
    ax.errorbar(T.beta_team, yy - 0.13, xerr=1.96 * T.se_team, fmt="o", mfc="white", color=C_INTL, ms=3.5, lw=0.9, label="+ log team size")
    ax.set_yticks(yy); ax.set_yticklabels(T.group, fontsize=7.5); ax.axvline(0, color="black", lw=0.6); ax.set_title(tt); ax.set_ylim(-0.7, len(T) - 0.3)
    ax.set_xlabel("Coefficient of international paper (percentage points)")
axb.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.42), handlelength=1.2, title="Controls", alignment="left")
letter(axa, "a"); letter(axb, "b")
save(fig, "fig_heterogeneity")

# Figure: journal channel versus citation success
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.85})
ax = axs[0]; cls = [((1, 1), "Q1 and top 10%", C_INTL), ((1, 0), "Q1, not top 10%", "#8FB8C6"), ((0, 1), "Q2\u2013Q4, top 10%", C_DOM), ((0, 0), "Q2\u2013Q4, not top 10%", "#D9DBDD")]
for i, it in enumerate((1, 0)):
    left = 0
    for key, lab, col in cls:
        v = 100 * JOINT.loc[it, key]; ax.barh(i, v, left=left, color=col, edgecolor="white", height=0.55)
        if v > 6: ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if col in (C_INTL, C_DOM) else "black")
        left += v
ax.set_yticks([0, 1]); ax.set_yticklabels(["International", "Non-international"]); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("Share of distinct papers (%)")
ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in cls], [l for _, l, _ in cls], loc="upper left", bbox_to_anchor=(-0.3, -0.3), ncol=2, handlelength=1.0, columnspacing=1.0)
ax.set_title("International papers are placed higher"); letter(ax, "a")
ax = axs[1]; labs = ["Q1 placement", "Q1 placement,\nteam size held fixed", "Top 10%", "Top 10%,\nteam size held fixed", "Top 10%,\nquartile held fixed"]
vals = T_QFE.beta[[0, 1, 2, 3, 4]].values; ses = T_QFE.se[[0, 1, 2, 3, 4]].values; cols = [C_Q1, C_Q1, C_INTL, C_INTL, C_INTL]; yy = np.arange(5)[::-1]
for v, s_, c_, y_, hollow in zip(vals, ses, cols, yy, (0, 1, 0, 1, 1)):
    ax.errorbar(v, y_, xerr=1.96 * s_, fmt="o", color=c_, mfc="white" if hollow else c_, ms=4, capsize=2, lw=1); ax.text(v, y_ + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
ax.set_yticks(yy); ax.set_yticklabels(labs); ax.set_xlim(0, 14); ax.set_ylim(-0.6, 4.75); ax.set_xlabel("Coefficient of international paper,\nresearcher\u2013paper observations (percentage points)")
ax.set_title("The two premiums are similar in size"); letter(ax, "b")
save(fig, "fig_q1")

# %% LaTeX tables and the macro file read by the manuscript
def tex_table(path, header, rows, align):
    with open(os.path.join(PAPER, path), "w") as f:
        f.write("\\begin{tabular}{" + align + "}\n\\toprule\n" + header + " \\\\\n\\midrule\n")
        for r in rows:
            f.write(r if isinstance(r, str) else " & ".join(c.replace("%", "\\%") for c in r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


i0 = lambda v: f"{v:,.0f}".replace(",", "\\,"); f1 = lambda v: f"{v:.1f}".replace("-", "$-$"); f2 = lambda v: f"{v:.2f}".replace("-", "$-$")
tex_table("tab_sample.tex", "Country & Papers & Intl. & \\multicolumn{2}{c}{Top-10\\% rate (\\%)} & Researchers & Comparable & Mean intl. \\\\\n & & (\\%) & non-intl. & intl. & & & share (\\%)",
          [[r.country, i0(r.works), f1(r.intl_share), f1(r.top_dom), f1(r.top_intl), i0(r.researchers), i0(r.comparable), f1(r.mean_q)] for r in T_SAMPLE.iloc[:-1].itertuples()]
          + ["\\midrule\n"] + [[r.country, i0(r.works), f1(r.intl_share), f1(r.top_dom), f1(r.top_intl), i0(r.researchers), i0(r.comparable), f1(r.mean_q)] for r in T_SAMPLE.iloc[-1:].itertuples()], "lrrrrrrr")
TN = {"SOLO": "single author", "INST": "one-institution team", "DOM": "domestic multi-institution", "INTL": "international"}
trow = lambda r: [TN[r.type].capitalize(), TN[r.reference], i0(r.researchers), f1(r.p_ref), f1(r.p_type), f1(r.RD), f"[{f1(r.lo)}, {f1(r.hi)}]"]
sub = lambda s_: [trow(r) for r in T_TYPES[T_TYPES["sample"] == s_].itertuples()]
tex_table("tab_types.tex", "Paper type & Reference type & Researchers & \\multicolumn{2}{c}{Success rate (\\%)} & Diff. & 95\\% interval \\\\\n & & & ref. & type & (pp) &",
          ["\\multicolumn{7}{l}{\\emph{Researchers with papers of both types}} \\\\\n"] + sub("pairwise")
          + ["\\midrule\n\\multicolumn{7}{l}{\\emph{Common sample: researchers with one-institution, domestic multi-institution and international papers}} \\\\\n"] + sub("three types")
          + ["\\midrule\n\\multicolumn{7}{l}{\\emph{Common sample: researchers with papers of all four types}} \\\\\n"] + sub("four types"), "llrrrrr")
SN = {"G": "Paper-level gap $G$", "support": "\\quad unequal support, $G_{\\mathrm{supp}}$", "G_common": "\\quad gap among comparable researchers, $G_{\\mathcal C}$",
      "within": "\\quad within researcher", "sorting": "\\quad sorting", "within_refD": "\\quad within researcher", "sorting_refD": "\\quad sorting", "within_refI": "\\quad within researcher", "sorting_refI": "\\quad sorting"}
srow = lambda r: [SN[r.term], f1(pp(r.estimate)), f"[{f1(pp(r.lo))}, {f1(pp(r.hi))}]", f"{pp(r.share):.0f}"]
GT = GAP.set_index("term", drop=False)
tex_table("tab_split.tex", "Component & Percentage points & 95\\% interval & Share of $G$ (\\%)",
          [srow(GT.loc[k]) for k in ("G", "support", "G_common")]
          + ["\\midrule\n\\multicolumn{4}{l}{\\emph{Split of $G_{\\mathcal C}$, symmetric convention (reported in the text)}} \\\\\n"] + [srow(GT.loc[k]) for k in ("within", "sorting")]
          + ["\\midrule\n\\multicolumn{4}{l}{\\emph{Non-international success rates as reference}} \\\\\n"] + [srow(GT.loc[k]) for k in ("within_refD", "sorting_refD")]
          + ["\\midrule\n\\multicolumn{4}{l}{\\emph{International success rates as reference}} \\\\\n"] + [srow(GT.loc[k]) for k in ("within_refI", "sorting_refI")], "lrrr")
tex_table("tab_fe.tex", "Specification & Coefficient (pp) & Std. error & 95\\% interval", [[r.model, f1(r.beta), f2(r.se), f"[{f1(r.lo)}, {f1(r.hi)}]"] for r in T_FE.itertuples()], "lrrr")
GGN = {"gap": "Gap in mean success rate (top minus bottom quintile)", "baseline": "Non-international success", "participation": "International participation",
       "premium": "Conditional premium", "sorting": "Participation--premium covariance"}
tex_table("tab_groupgap.tex", "Component & Percentage points & 95\\% interval & Share of gap (\\%)",
          [[GGN[r.term], f1(r.estimate), f"[{f1(r.lo)}, {f1(r.hi)}]", f"{r.share:.0f}"] for r in T_GG.itertuples()][:1] + ["\\midrule\n"]
          + [[GGN[r.term], f1(r.estimate), f"[{f1(r.lo)}, {f1(r.hi)}]", f"{r.share:.0f}"] for r in T_GG.itertuples()][1:], "lrrr")
tex_table("tab_bennet.tex", "Researchers & $N$ & \\multicolumn{2}{c}{International share (\\%)} & $\\Delta S$ & $M$ & $W$ \\\\\n & & 2012--2016 & 2017--2021 & (pp) & (pp) & (pp)",
          [[r.group, i0(r.researchers), f1(r.q0), f1(r.q1), f1(r.dS), f1(r.M), f1(r.W)] for r in T_BEN.itertuples()], "lrrrrrr")
rrow = lambda r: [r.spec, i0(r.researchers), i0(r.comparable), (f2 if "FWCI" in r.spec else f1)(r.RD), (f2 if "FWCI" in r.spec else f1)(r.G), f"{r.within_share:.0f}",
                  (f2 if "FWCI" in r.spec else f1)(r.beta), (f2 if "FWCI" in r.spec else f1)(r.beta_team)]
RL = [rrow(r) for r in ROB.itertuples()]
tex_table("tab_robust.tex", "Specification & Researchers & Comparable & Mean premium & Paper-level & Within & \\multicolumn{2}{c}{Fixed-effects coefficient} \\\\\n & & & & gap & share (\\%) & base & + team size",
          RL[:1] + ["\\midrule\n\\multicolumn{8}{l}{\\emph{Team size and weighting}} \\\\\n"] + RL[1:7] + ["\\midrule\n\\multicolumn{8}{l}{\\emph{Coding and sampling}} \\\\\n"] + RL[7:18]
          + ["\\midrule\n\\multicolumn{8}{l}{\\emph{Other outcomes}} \\\\\n"] + RL[18:], "lrrrrrrr")
tex_table("tab_q1.tex", "Outcome & \\multicolumn{2}{c}{Success rate (\\%)} & Premium & 95\\% interval & Paper-level & \\multicolumn{3}{c}{of which} & Within share \\\\\n & non-intl. & intl. & (pp) & & gap (pp) & within & sorting & support & of gap (\\%)",
          [[r.outcome, f1(r.pD), f1(r.pI), f1(r.RD), f"[{f1(r.lo)}, {f1(r.hi)}]", f1(r.G), f1(r.within), f1(r.sorting), f1(r.support), f"{r.within_share:.0f} [{r.share_lo:.0f}, {r.share_hi:.0f}]"] for r in T_Q.itertuples()], "lrrrrrrrrr")
tex_table("tab_qflow.tex", "Sample & Distinct papers & Researcher--paper pairs & Researchers & Comparable researchers",
          [[r.sample, i0(r.papers), i0(r.pairs), i0(r.researchers), i0(r.comparable)] for r in T_QFLOW.itertuples()], "lrrrr")
tex_table("tab_gginputs.tex", "Quintile of prior performance & Comparable & $\\bar S$ (\\%) & $\\bar p_D$ (\\%) & $\\bar q$ (\\%) & $\\bar\\delta$ (pp) & $\\Cov(q,\\delta)$ (pp)",
          [[lab, i0(r.researchers), f1(pp(r.S)), f1(pp(r.pD)), f1(pp(r.q)), f1(pp(r.delta)), f2(pp(r.cov))] for lab, r in zip(("5 (highest)", "1 (lowest)"), T_GIN.itertuples())], "lrrrrrr")
tex_table("tab_baseline.tex", "Quintile & \\multicolumn{3}{c}{All researchers of the quintile} & \\multicolumn{7}{c}{Comparable researchers} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-11}\n"
          " & $N$ & Any intl. & Intl. share & $N$ & \\multicolumn{2}{c}{Success rate (\\%)} & Premium & Ratio & Odds & Positive \\\\\n & & paper (\\%) & (\\%) & & non-intl. & intl. & (pp) & & ratio & premium (\\%)",
          [[{1: "1 (lowest)", 5: "5 (highest)"}.get(r.quintile, str(r.quintile)), i0(r.researchers), f1(r.any_intl), f1(r.q), i0(r.comparable), f1(r.pD), f1(r.pI), f1(r.RD), f2(r.RR), f2(r.OR), f1(r.share_pos)] for r in T_SEL.itertuples()], "lrrrrrrrrrr")

tex_table("tab_prev.tex", "Papers of the main cohort & Papers & Intl. (\\%) & \\multicolumn{3}{c}{Top-10\\% rate, OpenAlex indicator (\\%)} & Difference & Top 10\\% within \\\\\n & & & all & non-intl. & intl. & (pp) & the sample (\\%)",
          ["\\multicolumn{8}{l}{\\emph{By publication year}} \\\\\n"] + [[r.group, i0(r.papers), f1(r.intl_share), f1(r.top), f1(r.top_dom), f1(r.top_intl), f1(r.diff), f1(r.top_own)] for r in T_PREV[T_PREV.by == "year"].itertuples()]
          + ["\\midrule\n\\multicolumn{8}{l}{\\emph{By domain}} \\\\\n"] + [[r.group, i0(r.papers), f1(r.intl_share), f1(r.top), f1(r.top_dom), f1(r.top_intl), f1(r.diff), f1(r.top_own)] for r in T_PREV[T_PREV.by == "domain"].itertuples()]
          + ["\\midrule\n"] + [[r.group, i0(r.papers), f1(r.intl_share), f1(r.top), f1(r.top_dom), f1(r.top_intl), f1(r.diff), f1(r.top_own)] for r in T_PREV[T_PREV.by == "all"].itertuples()], "lrrrrrrr")
na = lambda v, f=f1: "--" if pd.isna(v) else f(v)
tex_table("tab_overlap.tex", "Authors & \\multicolumn{2}{c}{Share of observations (\\%)} & Intl. share & \\multicolumn{2}{c}{In a matched cell (\\%)} & Matched & Difference in \\\\\n on the paper & non-intl. & intl. & in the band (\\%) & intl. obs. & non-intl. obs. & cells & matched cells (pp)",
          [[r.band, f1(r.share_dom), f1(r.share_intl), f1(r.intl_in_band), na(r.intl_matched), f1(r.dom_matched), i0(r.cells), na(r.premium)] for r in T_OVL.itertuples()], "lrrrrrrr")
tex_table("tab_role.tex", "Role of the researcher on the paper & \\multicolumn{2}{c}{Share of observations (\\%)} & \\multicolumn{2}{c}{Coefficient of international paper (pp)} \\\\\n & non-intl. & intl. & base & at a given team size",
          [[r.role, f1(r.share_dom), f1(r.share_intl), f"{f1(r.beta)} ({f2(r.se)})", f"{f1(r.beta_team)} ({f2(r.se_team)})"] for r in T_ROLE.itertuples()], "lrrrr")
tex_table("tab_flow.tex", "Step & Works", [[r.step if i == 0 else "\\quad " + r.step, i0(r.works)] for i, r in enumerate(FLOW.itertuples())], "lr")

with open(os.path.join(PAPER, "numbers.tex"), "w") as f:
    f.write("% Generated by run_analysis.py -- do not edit by hand.\n")
    for k, v in sorted(NUM.items()):
        v = str(v).replace(",", "{,}").replace("%", "\\%")
        v = "\\ensuremath{-}" + v[1:] if v.startswith("-") else v
        f.write("\\newcommand{\\res" + k + "}{" + v + "}\n")
json.dump(NUM, open(os.path.join(RES, "numbers.json"), "w"), indent=1, sort_keys=True)
print(len(NUM), "numbers written;", "tables:", sorted(f for f in os.listdir(PAPER) if f.startswith("tab_")))
