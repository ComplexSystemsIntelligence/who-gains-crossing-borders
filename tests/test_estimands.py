import numpy as np, pandas as pd
from collabpremium import estimands as E

def synth(n_auth=4000, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    base = rng.beta(2, 8, n_auth); prem = rng.normal(0.05, 0.1, n_auth)
    q = np.clip(base * 1.5 + rng.normal(0, 0.15, n_auth), 0, 1)
    for i in range(n_auth):
        n = rng.integers(1, 30)
        intl = rng.random(n) < q[i]
        p = np.clip(base[i] + prem[i] * intl, 0, 1)
        y = rng.random(n) < p
        rows += [(i, int(a), int(b)) for a, b in zip(intl, y)]
    return pd.DataFrame(rows, columns=["aid", "intl", "y"])

def test_cells_keep_empty_as_nan():
    obs = pd.DataFrame({"aid": [1, 1, 2], "intl": [1, 1, 0], "y": [1, 0, 1]})
    c = E.cells(obs); p = E.premiums(c)
    assert np.isnan(p.loc[1, "pD"]) and np.isnan(p.loc[2, "pI"]) and np.isnan(p.loc[1, "RD"])
    assert p.loc[1, "pI"] == 0.5

def test_portfolio_identity():
    assert E.portfolio_identity_residual(E.cells(synth())) < 1e-12

def test_gap_split_closes_and_matches_direct():
    obs = synth(); c = E.cells(obs); g = E.gap_split(c)
    direct = obs.loc[obs.intl == 1, "y"].mean() - obs.loc[obs.intl == 0, "y"].mean()
    assert abs(g["G"] - direct) < 1e-12 and g["residual"] < 1e-12
    for s in ("", "_refD", "_refI"):                      # every convention adds up to the common-support gap
        assert abs(g["within" + s] + g["sorting" + s] + g["support"] - g["G"]) < 1e-12
    assert abs(g["within"] - (g["within_refD"] + g["within_refI"]) / 2) < 1e-12

def test_gap_split_with_bootstrap_weights_closes():
    c = E.cells(synth(500)); w = E.boot_weights(len(c), B=3, seed=5)
    for r in w:
        assert E.gap_split(c, r)["residual"] < 1e-12

def test_equal_success_gives_no_sorting_and_no_support_term():
    # one comparable researcher and two one-mode researchers, all with a 50% success rate:
    # nothing distinguishes them, so every component must be zero
    c = pd.DataFrame({"nI": [4, 6, 0], "hI": [2, 3, 0], "nD": [8, 0, 2], "hD": [4, 0, 1]}, dtype=float)
    g = E.gap_split(c)
    assert all(abs(g[k]) < 1e-12 for k in ("G", "G_common", "support", "within", "sorting", "sorting_refD", "sorting_refI"))
    assert abs(g["pi_I"] - 0.4) < 1e-12 and abs(g["pi_D"] - 0.8) < 1e-12

def test_worked_example_of_the_paper():
    # researchers A, B (comparable) and C (non-international papers only), Fig. 1
    c = pd.DataFrame({"nI": [8, 2, 0], "hI": [6, 1, 0], "nD": [2, 8, 5], "hD": [1, 2, 0]}, dtype=float, index=list("ABC"))
    g = E.gap_split(c)
    assert np.allclose([g["G"], g["G_common"], g["within"], g["sorting"], g["support"]], [0.50, 0.40, 0.25, 0.15, 0.10])
    assert np.allclose([g["within_refD"], g["within_refI"]], 0.25)      # equal premiums: the convention does not matter

def test_weighted_cells_and_pigeonhole():
    obs = synth(300); a = obs.aid.to_numpy(); n = a.max() + 1
    w = E.weighted_cells(a, obs.intl.to_numpy(), obs.y.to_numpy(), np.ones(len(obs)), n)
    c = E.cells(obs).reindex(range(n)).fillna(0)
    assert all(np.allclose(w[k], c[k]) for k in ("nI", "hI", "nD", "hD"))
    ma, mw = next(E.pigeonhole(n, len(obs), B=1, seed=3))
    assert ma.sum() == n and mw.sum() == len(obs)

def test_dispersion_and_lower_bound():
    d = E.dispersion(E.cells(synth()))
    assert 0.05 < d["tau"] < 0.15                        # true spread of the simulated premiums is 0.10
    assert 0 < d["lower_bound_positive"] < 1

def test_group_gap_closes():
    p = E.premiums(E.cells(synth())); p = p[p.RD.notna()]
    hi = p[p.pD > p.pD.median()]; lo = p[p.pD <= p.pD.median()]
    out, H, L = E.group_gap(hi, lo)
    assert abs(out["residual"]) < 1e-12 and abs(H["residual"]) < 1e-12 and abs(L["residual"]) < 1e-12

def test_bennet_closes_and_needs_full_support():
    c0, c1 = E.cells(synth(seed=2)), E.cells(synth(seed=3))
    b = E.bennet(c0, c1)
    assert b["residual"].abs().max() < 1e-12
    assert len(b) < len(c0)          # unsupported researchers are dropped, not imputed

def test_no_premium_gives_zero_within():
    rng = np.random.default_rng(0); rows = []
    for i in range(3000):
        b = rng.beta(2, 8); q = min(1, 2 * b); n = 40
        intl = rng.random(n) < q; y = rng.random(n) < b      # success independent of type
        rows += [(i, int(a), int(c)) for a, c in zip(intl, y)]
    g = E.gap_split(E.cells(pd.DataFrame(rows, columns=["aid", "intl", "y"])))
    assert g["G"] > 0.02                                      # the whole gap is selection:
    assert all(abs(g[k]) < 0.01 for k in ("within", "within_refD", "within_refI"))
