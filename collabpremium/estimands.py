"""Researcher-level success rates, premiums and exact accounting identities.

All functions work on a table of *cells*: one row per researcher with
  nI, hI  number of international papers and of successful ones,
  nD, hD  the same for non-international papers.
Rates of empty cells are NaN and are never replaced by zero.
"""
import numpy as np, pandas as pd


def cells(obs, y="y", intl="intl", by="aid"):
    """Collapse author-paper observations (y in {0,1}, intl in {0,1})."""
    g = obs.groupby([by, intl], sort=False)[y].agg(["size", "sum"]).unstack(intl)
    out = pd.DataFrame({
        "nI": g[("size", 1)] if ("size", 1) in g else 0, "hI": g[("sum", 1)] if ("sum", 1) in g else 0,
        "nD": g[("size", 0)] if ("size", 0) in g else 0, "hD": g[("sum", 0)] if ("sum", 0) in g else 0,
    }).fillna(0)
    return out.astype(float)


def rates(c, a=0.0, b=0.0):
    """Raw (a=b=0) or Beta(a,b)-smoothed success rates; NaN where n=0."""
    with np.errstate(invalid="ignore", divide="ignore"):
        pI = np.where(c["nI"] > 0, (c["hI"] + a) / (c["nI"] + a + b), np.nan)
        pD = np.where(c["nD"] > 0, (c["hD"] + a) / (c["nD"] + a + b), np.nan)
    return pI, pD


def premiums(c, a=0.5, b=0.5):
    """Individual risk difference (raw), risk ratio and log-odds (smoothed)."""
    pI, pD = rates(c)
    sI, sD = rates(c, a, b)
    n = c["nI"] + c["nD"]
    out = pd.DataFrame({"pI": pI, "pD": pD, "RD": pI - pD,
                        "RR": sI / sD, "LOR": np.log(sI / (1 - sI)) - np.log(sD / (1 - sD)),
                        "q": c["nI"] / n, "S": (c["hI"] + c["hD"]) / n, "n": n}, index=c.index)
    return out


def portfolio_identity_residual(c):
    """S_i = p_iD + q_i * delta_i for researchers observed in both types."""
    p = premiums(c)
    both = p["RD"].notna()
    return float(np.abs(p.loc[both, "S"] - (p.loc[both, "pD"] + p.loc[both, "q"] * p.loc[both, "RD"])).max())


def gap_split(c, w=None):
    """Exact split of the paper-level international gap on common support.

    C = comparable researchers (papers of both kinds), O = the others.
      G        = mu_I - mu_D                          pooled rates over all observations
      G_common = mu_I^C - mu_D^C                      the same gap among comparable researchers
      support  = G - G_common
               = (1 - pi_I)(mu_I^O - mu_I^C) - (1 - pi_D)(mu_D^O - mu_D^C)
    with pi_I, pi_D the shares of the two pools supplied by comparable researchers.
    On C the weights a_i = n_iI / sum_C n_jI and b_i = n_iD / sum_C n_jD both sum
    to one, and G_common = within + sorting under three conventions:
      symmetric (reported first)   within = sum (a_i+b_i)/2 * delta_i
                                   sorting = sum (a_i-b_i) * (p_iI+p_iD)/2
      non-international reference  within = sum a_i * delta_i, sorting = sum (a_i-b_i) p_iD
      international reference      within = sum b_i * delta_i, sorting = sum (a_i-b_i) p_iI
    Because sum (a_i - b_i) = 0, sorting is zero whenever all researchers have the
    same success rate, and the support term is zero whenever one-mode researchers
    succeed as often as comparable ones. `w` are optional researcher weights."""
    w = 1.0 if w is None else np.asarray(w, float)
    nI, hI, nD, hD = (np.asarray(c[k], float) * w for k in ("nI", "hI", "nD", "hD"))
    both = (nI > 0) & (nD > 0)
    NI, ND = nI.sum(), nD.sum()
    muI, muD = hI.sum() / NI, hD.sum() / ND
    piI, piD = nI[both].sum() / NI, nD[both].sum() / ND
    a, b = nI[both] / nI[both].sum(), nD[both] / nD[both].sum()
    pI, pD = hI[both] / nI[both], hD[both] / nD[both]
    d = pI - pD
    muIC, muDC = float((a * pI).sum()), float((b * pD).sum())
    muIO = hI[~both].sum() / nI[~both].sum() if nI[~both].sum() > 0 else np.nan
    muDO = hD[~both].sum() / nD[~both].sum() if nD[~both].sum() > 0 else np.nan
    G, GC = float(muI - muD), muIC - muDC
    bridge = ((1 - piI) * (muIO - muIC) if piI < 1 else 0.0) - ((1 - piD) * (muDO - muDC) if piD < 1 else 0.0)
    out = {"G": G, "G_common": GC, "support": G - GC,
           "within": float(((a + b) / 2 * d).sum()), "sorting": float(((a - b) * (pI + pD) / 2).sum()),
           "within_refD": float((a * d).sum()), "sorting_refD": float(((a - b) * pD).sum()),
           "within_refI": float((b * d).sum()), "sorting_refI": float(((a - b) * pI).sum()),
           "pi_I": float(piI), "pi_D": float(piD), "mu_I": float(muI), "mu_D": float(muD),
           "mu_IC": muIC, "mu_DC": muDC, "mu_IO": float(muIO), "mu_DO": float(muDO)}
    out["residual"] = max(abs(GC - out["within" + s] - out["sorting" + s]) for s in ("", "_refD", "_refI"))
    out["residual"] = float(max(out["residual"], abs(out["support"] - bridge)))
    return out


def weighted_cells(a, intl, y, wt, n):
    """Four weighted counts per researcher from observation arrays
    (a = researcher code 0..n-1, wt = observation weights)."""
    wi = wt * intl
    nI = np.bincount(a, weights=wi, minlength=n); hI = np.bincount(a, weights=wi * y, minlength=n)
    nA = np.bincount(a, weights=wt, minlength=n); hA = np.bincount(a, weights=wt * y, minlength=n)
    return {"nI": nI, "hI": hI, "nD": nA - nI, "hD": hA - hI}


def pigeonhole(n_researchers, n_papers, B=500, seed=20261119):
    """Researcher-by-paper bootstrap (Owen 2007): researchers and papers are
    resampled independently; an observation gets the product of the two
    multiplicities as its weight. Yields (m_researcher, m_paper)."""
    rng = np.random.default_rng(seed)
    for _ in range(B):
        yield (rng.multinomial(n_researchers, np.full(n_researchers, 1.0 / n_researchers)).astype(float),
               rng.multinomial(n_papers, np.full(n_papers, 1.0 / n_papers)).astype(float))


def dispersion(c):
    """Spread of the underlying premiums among researchers with at least two
    papers of each kind: observed variance minus the mean sampling variance
    (unweighted method of moments, truncated at zero), and the distribution-free
    lower bound on the share of positive premiums implied by mean and spread."""
    cc = c[(c["nI"] >= 2) & (c["nD"] >= 2)]
    pI, pD = cc["hI"] / cc["nI"], cc["hD"] / cc["nD"]
    d = pI - pD
    vn = float((pI * (1 - pI) / (cc["nI"] - 1) + pD * (1 - pD) / (cc["nD"] - 1)).mean())
    tau = float(np.sqrt(max(d.var(ddof=1) - vn, 0.0)))
    m = float(d.mean())
    return {"n": len(cc), "mean": m, "obs_sd": float(d.std(ddof=1)), "noise_sd": float(np.sqrt(vn)), "tau": tau,
            "lower_bound_positive": m * m / (m * m + tau * tau) if m > 0 else 0.0, "delta": d}


def group_terms(p, w=None):
    """Researcher-equal mean of S = p_D + q*delta with the covariance term."""
    w = np.ones(len(p)) if w is None else np.asarray(w, float)
    m = lambda x: float(np.sum(w * x) / np.sum(w))
    pD, q, d, S = (np.asarray(p[k], float) for k in ("pD", "q", "RD", "S"))
    cov = m(q * d) - m(q) * m(d)                      # population covariance (divisor N)
    return {"S": m(S), "pD": m(pD), "q": m(q), "delta": m(d), "cov": cov,
            "residual": m(S) - (m(pD) + m(q) * m(d) + cov)}


def group_gap(pH, pL, wH=None, wL=None):
    """Exact four-term split of the gap in mean portfolio success between two
    groups of researchers (H minus L); each group needs both paper types."""
    H, L = group_terms(pH, wH), group_terms(pL, wL)
    out = {"gap": H["S"] - L["S"],
           "baseline": H["pD"] - L["pD"],
           "participation": (H["q"] - L["q"]) * (H["delta"] + L["delta"]) / 2,
           "premium": (H["delta"] - L["delta"]) * (H["q"] + L["q"]) / 2,
           "sorting": H["cov"] - L["cov"]}
    out["residual"] = out["gap"] - sum(out[k] for k in ("baseline", "participation", "premium", "sorting"))
    return out, H, L


def bennet(c0, c1):
    """Two-window Bennet split of the change in a researcher's success rate:
    dS = M (change of the international share at midpoint premium)
       + W (change of within-type success at midpoint shares).
    Only researchers with both paper types in both windows are supported."""
    idx = c0.index.intersection(c1.index)
    p0, p1 = premiums(c0.loc[idx]), premiums(c1.loc[idx])
    ok = p0["RD"].notna() & p1["RD"].notna()
    p0, p1 = p0[ok], p1[ok]
    qbar = (p0["q"] + p1["q"]) / 2
    M = (p1["q"] - p0["q"]) * (p1["RD"] + p0["RD"]) / 2
    W = (1 - qbar) * (p1["pD"] - p0["pD"]) + qbar * (p1["pI"] - p0["pI"])
    out = pd.DataFrame({"dS": p1["S"] - p0["S"], "M": M, "W": W, "q0": p0["q"], "q1": p1["q"],
                        "d0": p0["RD"], "d1": p1["RD"]})
    out["residual"] = out["dS"] - out["M"] - out["W"]
    return out


def boot_weights(n, B=500, seed=20261119):
    """Multinomial resampling weights for researchers (rows = replicates)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(float)


def ci(x, level=0.95):
    lo, hi = np.nanpercentile(x, [50 * (1 - level), 100 - 50 * (1 - level)])
    return float(lo), float(hi)


def se_interval(estimate, replicates, z=1.959964):
    """Interval centred on the estimate, with the bootstrap standard error."""
    se = float(np.nanstd(np.asarray(replicates, float), ddof=1))
    return estimate - z * se, estimate + z * se, se


def wmean(x, w=None):
    x = np.asarray(x, float); ok = ~np.isnan(x)
    w = np.ones(len(x)) if w is None else np.asarray(w, float)
    return float(np.sum(w[ok] * x[ok]) / np.sum(w[ok]))
