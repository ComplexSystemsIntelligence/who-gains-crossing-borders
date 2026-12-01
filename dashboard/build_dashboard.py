"""Build the static results dashboard (docs/index.html) from the result tables.

Usage (from the repository root):  python dashboard/build_dashboard.py

Every figure variant behind the selectors is computed here with plotly and
embedded in the page as JSON; the page itself only swaps figures. The page
shows aggregate results only: no researcher-level values are used.
"""
import html, json, os
import pandas as pd
import plotly
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, DOCS = os.path.join(ROOT, "results"), os.path.join(ROOT, "docs")
CFG = json.load(open(os.path.join(ROOT, "dashboard", "config.json"), encoding="utf-8"))
NUM = json.load(open(os.path.join(RES, "numbers.json"), encoding="utf-8"))
C_INTL, C_DOM, C_GREY, C_Q1, C_LIGHT = "#1D637C", "#C8862A", "#8A8F94", "#6B4E9B", "#8FB8C6"
FONT = dict(family="Helvetica Neue, Helvetica, Arial, sans-serif", size=13, color="#222")


def rd(name):
    return pd.read_csv(os.path.join(RES, name))


def layout(fig, xtitle=None, ytitle=None, height=420, **kw):
    fig.update_layout(template="simple_white", font=FONT, height=height, margin=dict(l=10, r=20, t=30, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), hoverlabel=dict(font_size=12), **kw)
    if xtitle is not None:
        fig.update_xaxes(title_text=xtitle)
    if ytitle is not None:
        fig.update_yaxes(title_text=ytitle)
    fig.update_yaxes(automargin=True); fig.update_xaxes(automargin=True)
    return fig


def js(fig):
    return json.loads(fig.to_json())


def dots(labels, vals, lo=None, hi=None, name=None, color=C_INTL, hollow=False, offset=0.0, text=None):
    """Horizontal dot-and-whisker trace; labels run top to bottom."""
    y = [len(labels) - 1 - i + offset for i in range(len(labels))]
    err = None if lo is None else dict(type="data", symmetric=False, array=[h - v for v, h in zip(vals, hi)],
                                       arrayminus=[v - l for v, l in zip(vals, lo)], color=color, thickness=1.4, width=4)
    return go.Scatter(x=vals, y=y, mode="markers", name=name, error_x=err, showlegend=name is not None,
                      marker=dict(size=10, color="white" if hollow else color, line=dict(color=color, width=2)),
                      text=text if text is not None else labels, hovertemplate="%{text}: %{x:.2f}<extra>" + (name or "") + "</extra>")


def ylabels(fig, labels):
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(labels)))[::-1], ticktext=labels, range=[-0.7, len(labels) - 0.3])
    return fig


PANELS = []


def panel(pid, title, text, controls, figs, note=None):
    PANELS.append(dict(id=pid, title=title, text=text, controls=controls, figs=figs, note=note))


def opts(pairs):
    return [dict(value=v, label=l) for v, l in pairs]


# ------------------------------------------------------------------ 1. the split of the paper-level gap
pg = rd("pooled_gap.csv").set_index("term"); qv = rd("q1_vs_citation.csv").set_index("outcome")
SRC = {"main": ("Top-10% citation success, main cohort", {k: 100 * pg.loc[k, "estimate"] for k in pg.index},
                {k: (100 * pg.loc[k, "lo"], 100 * pg.loc[k, "hi"]) for k in pg.index}),
       "q1": ("Q1 journal placement, papers with a quartile", qv.loc["Q1 journal placement"].to_dict(), None),
       "cq": ("Top-10% citation success, papers with a quartile", qv.loc["Top-10% citation success"].to_dict(), None)}
CONV = {"sym": ("symmetric", "", "within"), "refD": ("non-international rates as reference", "_refD", "within_refD"),
        "refI": ("international rates as reference", "_refI", "within_refI")}
figs = {}
for sk, (slab, v, ci) in SRC.items():
    for ck, (clab, suf, wkey) in CONV.items():
        parts = [("Within researcher", v["within" + suf], C_INTL), ("Sorting of comparable researchers", v["sorting" + suf], C_DOM),
                 ("Unequal support (one-mode researchers)", v["support"], C_GREY)]
        fig = go.Figure()
        for name, val, col in parts:
            ttl = name if ci is None or name.startswith("Unequal") and False else name
            hov = f"{name}: %{{x:.2f}} pp ({100 * val / v['G']:.0f}% of the gap)"
            if ci is not None:
                key = {"Within researcher": "within" + suf, "Sorting of comparable researchers": "sorting" + suf}.get(name, "support")
                hov += f"<br>95% interval {ci[key][0]:.2f} to {ci[key][1]:.2f}"
            fig.add_trace(go.Bar(x=[val], y=[""], orientation="h", name=name, marker_color=col, text=[f"{val:.1f}"],
                                 textposition="inside", insidetextanchor="middle", hovertemplate=hov + "<extra></extra>"))
        fig.add_shape(type="line", x0=v["G"], x1=v["G"], y0=-0.45, y1=0.45, line=dict(color="black", width=2))
        fig.add_annotation(x=v["G"], y=0.5, text=f"paper-level gap {v['G']:.1f} pp", showarrow=False, yanchor="bottom")
        layout(fig, "International minus non-international, researcher–paper observations (percentage points)", None, height=260,
               barmode="stack", bargap=0.45)
        fig.update_xaxes(range=[0, max(21, v["G"] * 1.25)]); fig.update_yaxes(showticklabels=False, ticks="")
        figs[f"{sk}|{ck}"] = js(fig)
panel("gap", "Where the paper-level advantage comes from",
      f"International papers are {NUM['gapG']} percentage points more often in the top 10% of their field than the other papers of the same "
      f"researchers, counted over researcher–paper observations. Splitting the gap on common support shows that {NUM['withinShare']}% of it is "
      f"found within researchers (95% interval {NUM['withinShareLo']}–{NUM['withinShareHi']}%). For placement in Q1 journals the "
      f"within-researcher share is {NUM['qQshare']}%. The share depends little on whether sorting is valued at the international, the "
      "non-international or the average success rates.",
      [dict(name="outcome", label="Outcome", options=opts([(k, v[0]) for k, v in SRC.items()])),
       dict(name="conv", label="Convention", options=opts([(k, v[0]) for k, v in CONV.items()]))], figs,
      "Intervals (main cohort, hover) span 1.96 standard errors from a researcher-by-paper bootstrap with 500 replicates.")

# ------------------------------------------------------------------ 2. the ladder of collaboration types
tc = rd("type_contrasts.csv"); tm = rd("type_model.csv")
TN = {"SOLO": "single author", "INST": "one-institution team", "DOM": "domestic multi-institution", "INTL": "international"}
figs = {}
for s in ("pairwise", "three types", "four types"):
    t = tc[tc["sample"] == s]
    lab = [f"{TN[a].capitalize()} vs {TN[b]}" for a, b in zip(t["type"], t["reference"])]
    fig = go.Figure(go.Bar(x=lab, y=t.RD, marker_color=[C_INTL if a == "INTL" else C_DOM for a in t["type"]],
                           error_y=dict(type="data", symmetric=False, array=t.hi - t.RD, arrayminus=t.RD - t.lo, color="#333"),
                           customdata=t[["researchers", "p_ref", "p_type"]].to_numpy(),
                           hovertemplate="%{x}<br>difference %{y:.1f} pp<br>%{customdata[0]:,} researchers<br>success rate %{customdata[1]:.1f}% → %{customdata[2]:.1f}%<extra></extra>"))
    figs[s] = js(layout(fig, None, "Within-researcher difference in top-10% rate (pp)", height=400))
t = tm[tm.model == "types"]
fig = go.Figure(go.Bar(x=[TN[x].capitalize() for x in t["type"]], y=t.beta, marker_color=[C_INTL if x == "INTL" else C_DOM for x in t["type"]],
                       error_y=dict(type="data", array=1.96 * t.se, color="#333"), hovertemplate="%{x}: %{y:.1f} pp<extra></extra>"))
figs["model"] = js(layout(fig, None, "Coefficient relative to single-authored papers (pp)", height=400))
panel("ladder", "The ladder of collaboration types",
      "Each bar compares the papers of the same researchers. Crossing a border goes with a much larger difference than adding a second "
      "domestic institution, in the pairwise comparisons, on the two common samples and in a single model with researcher and "
      "subfield-by-year effects.",
      [dict(name="sample", label="Researchers", options=opts([("pairwise", "with papers of both types"), ("three types", "common sample: three team types"),
                                                              ("four types", "common sample: all four types"), ("model", "one model, all researchers")]))], figs,
      "Bars span 95% intervals (bootstrap for the comparisons, clustered standard errors for the model).")

# ------------------------------------------------------------------ 3. regression models
fe = rd("fe_models.csv"); dr = rd("dose_role.csv"); rs = rd("role_split.csv")
figs = {}
fig = go.Figure(dots(list(fe.model), list(fe.beta), list(fe.lo), list(fe.hi)))
figs["fe"] = js(ylabels(layout(fig, "Coefficient of international paper (pp)", None, height=430, showlegend=False), list(fe.model)))
for key, base, team, terms, labs in [("dose", "countries", "countries+team", ["I2", "I3", "I4"], ["Two countries", "Three countries", "Four or more countries"]),
                                     ("role", "role", "role+team", ["intl_lead", "intl_sup"], ["Researcher leads (first, last or corresponding)", "Researcher in a supporting role"])]:
    b = dr[dr.model == base].set_index("term").loc[terms]; tt = dr[dr.model == team].set_index("term").loc[terms]
    fig = go.Figure([dots(labs, list(b.beta), list(b.beta - 1.96 * b.se), list(b.beta + 1.96 * b.se), "researcher and subfield-year effects", offset=0.12),
                     dots(labs, list(tt.beta), list(tt.beta - 1.96 * tt.se), list(tt.beta + 1.96 * tt.se), "+ log team size", hollow=True, offset=-0.12)])
    figs[key] = js(ylabels(layout(fig, "Coefficient of international paper (pp)", None, height=360), labs))
labs = list(rs.role)
fig = go.Figure([dots(labs, list(rs.beta), list(rs.beta - 1.96 * rs.se), list(rs.beta + 1.96 * rs.se), "researcher and subfield-year effects", offset=0.12),
                 dots(labs, list(rs.beta_team), list(rs.beta_team - 1.96 * rs.se_team), list(rs.beta_team + 1.96 * rs.se_team), "+ log team size", hollow=True, offset=-0.12)])
figs["rolefull"] = js(ylabels(layout(fig, "Coefficient of international paper (pp)", None, height=380), labs))
panel("models", "What the premium goes together with",
      f"Linear probability models on researcher–paper observations. With researcher and subfield-by-year effects the coefficient is "
      f"{NUM['feMain']} points; at a given team size it is {NUM['feTeam']} points, {NUM['teamShare']}% less. The coefficient rises with the "
      "number of countries and is smaller when the researcher leads the paper. These are conditional associations, not causal effects.",
      [dict(name="model", label="Show", options=opts([("fe", "successive controls"), ("dose", "number of countries"), ("role", "leading vs supporting role"),
                                                      ("rolefull", "first, last, corresponding, other author")]))], figs,
      "95% intervals from standard errors clustered by researcher and paper.")

# ------------------------------------------------------------------ 4. overlap of team sizes
ov = rd("team_size_overlap.csv"); ovp = ov[ov.cells > 0]
figs = {}
fig = go.Figure(go.Bar(x=ovp.band, y=ovp.premium, marker_color=C_INTL, customdata=ovp.cells,
                       hovertemplate="%{x} authors: %{y:.1f} pp<br>%{customdata:,} matched cells<extra></extra>"))
figs["premium"] = js(layout(fig, "Authors on the paper", "Difference within matched cells (pp)", height=380))
fig = go.Figure([go.Bar(x=ov.band, y=ov.intl_matched, name="international observations", marker_color=C_INTL, hovertemplate="%{x}: %{y:.1f}%<extra></extra>"),
                 go.Bar(x=ov.band, y=ov.dom_matched, name="non-international observations", marker_color=C_DOM, hovertemplate="%{x}: %{y:.1f}%<extra></extra>")])
figs["match"] = js(layout(fig, "Authors on the paper", "Share in a matched cell (%)", height=380, barmode="group"))
fig = go.Figure([go.Bar(x=ov.band, y=ov.share_intl, name="international observations", marker_color=C_INTL, hovertemplate="%{x}: %{y:.1f}%<extra></extra>"),
                 go.Bar(x=ov.band, y=ov.share_dom, name="non-international observations", marker_color=C_DOM, hovertemplate="%{x}: %{y:.1f}%<extra></extra>")])
figs["share"] = js(layout(fig, "Authors on the paper", "Share of observations (%)", height=380, barmode="group"))
panel("overlap", "International and other papers of similar team size",
      f"For {NUM['ovlIntl']}% of the international observations the same researcher has a non-international paper in the same band of team "
      f"size. Comparing papers only within such cells gives {NUM['feCell']} points. Within matched cells the difference is about four points "
      "for two to five authors and grows with team size.",
      [dict(name="metric", label="Show", options=opts([("premium", "difference within matched cells"), ("match", "share of observations with a match"),
                                                       ("share", "distribution of team sizes")]))], figs,
      "A matched cell is a researcher and a band of team size with papers of both kinds; cells are weighted by n_I n_D / (n_I + n_D).")

# ------------------------------------------------------------------ 5. prior performance
bq = rd("baseline_quintiles.csv"); ql = ["lowest", "2", "3", "4", "highest"]
MET = {"q": ("International share of papers (%)", "q", "q_lo", "q_hi", C_INTL), "any_intl": ("Researchers with any international paper (%)", "any_intl", None, None, C_INTL),
       "RD": ("Mean premium (pp)", "RD", "RD_lo", "RD_hi", C_INTL), "RR": ("Ratio of mean success rates", "RR", "RR_lo", "RR_hi", C_DOM),
       "OR": ("Odds ratio of mean success rates", "OR", None, None, C_DOM), "share_pos": ("Researchers with a positive observed premium (%)", "share_pos", None, None, C_INTL)}
figs = {}
for k, (lab, c, lo, hi, col) in MET.items():
    err = None if lo is None else dict(type="data", symmetric=False, array=bq[hi] - bq[c], arrayminus=bq[c] - bq[lo], color=col)
    fig = go.Figure(go.Scatter(x=ql, y=bq[c], mode="lines+markers", line=dict(color=col, width=2), marker=dict(size=9), error_y=err,
                               customdata=bq[["researchers", "comparable"]].to_numpy(),
                               hovertemplate="quintile %{x}: %{y:.2f}<br>%{customdata[0]:,} researchers, %{customdata[1]:,} comparable<extra></extra>"))
    figs[k] = js(layout(fig, "Quintile of prior performance (citations to 2016, ranked within field)", lab, height=380))
gg = rd("group_gap.csv"); GGN = {"gap": "Gap (top minus bottom quintile)", "baseline": "Non-international success", "participation": "International participation",
                                 "premium": "Conditional premium", "sorting": "Participation–premium covariance"}
fig = go.Figure(go.Bar(x=[GGN[t] for t in gg.term], y=gg.estimate, marker_color=[C_GREY] + [C_DOM, C_INTL, C_INTL, C_LIGHT],
                       error_y=dict(type="data", symmetric=False, array=gg.hi - gg.estimate, arrayminus=gg.estimate - gg.lo, color="#333"),
                       customdata=gg.share, hovertemplate="%{x}: %{y:.2f} pp (%{customdata:.0f}% of the gap)<extra></extra>"))
figs["groupgap"] = js(layout(fig, None, "Percentage points", height=380))
bn = rd("bennet.csv"); bl = [g.replace("$>10$", "> 10").replace("$\\leq 10$", "≤ 10") for g in bn.group]
fig = go.Figure([go.Bar(x=bl, y=bn[c], name=n, marker_color=col, hovertemplate="%{x}<br>" + n + ": %{y:.2f} pp<extra></extra>")
                 for c, n, col in (("dS", "change in success rate ΔS", C_GREY), ("M", "collaboration mix M", C_INTL), ("W", "within-mode success W", C_DOM))])
figs["bennet"] = js(layout(fig, None, "Change 2012–2016 → 2017–2021 (pp)", height=380, barmode="group"))
panel("prior", "Who crosses borders, and who shows a premium",
      f"Researchers with stronger records before 2017 publish internationally more often. Their premium is larger in percentage points "
      f"({NUM['selRDLow']} → {NUM['selRDHigh']}) but smaller in relative terms (ratio {NUM['selRRLow']} → {NUM['selRRHigh']}). "
      "Four fifths of the success gap between the top and bottom quintiles is already present in papers without international partners.",
      [dict(name="metric", label="Show", options=opts([(k, v[0]) for k, v in MET.items()] + [("groupgap", "Accounting for the gap between top and bottom quintile"),
                                                                                         ("bennet", "Change between the two windows")]))], figs,
      "Quintile panels: participation uses all researchers of a quintile, premiums the comparable ones. Bars span 1.96 bootstrap standard errors.")

# ------------------------------------------------------------------ 6. heterogeneity
HET = {"field": "Main field", "country": "Country", "domain": "Domain", "cohort": "Career cohort"}
figs = {}
for k in HET:
    h = rd(f"heterogeneity_{k}.csv")
    for m in ("fe", "rd", "rr"):
        if m == "fe":
            hh = h.sort_values("beta", ascending=False); labs = list(hh.group)
            fig = go.Figure([dots(labs, list(hh.beta), list(hh.beta - 1.96 * hh.se), list(hh.beta + 1.96 * hh.se), "researcher and subfield-year effects", offset=0.15),
                             dots(labs, list(hh.beta_team), list(hh.beta_team - 1.96 * hh.se_team), list(hh.beta_team + 1.96 * hh.se_team), "+ log team size", hollow=True, offset=-0.15)])
            fig.add_vline(x=0, line=dict(color="black", width=1))
            figs[f"{k}|{m}"] = js(ylabels(layout(fig, "Coefficient of international paper (pp)", None, height=max(330, 34 * len(labs) + 120)), labs))
        else:
            c, xl, col = ("RD", "Mean premium of comparable researchers (pp)", C_INTL) if m == "rd" else ("RR", "Ratio of mean success rates", C_DOM)
            hh = h.sort_values(c); fig = go.Figure(go.Bar(x=hh[c], y=hh.group, orientation="h", marker_color=col, customdata=hh[["researchers", "comparable"]].to_numpy(),
                                                          hovertemplate="%{y}: %{x:.2f}<br>%{customdata[0]:,} researchers, %{customdata[1]:,} comparable<extra></extra>"))
            figs[f"{k}|{m}"] = js(layout(fig, xl, None, height=max(330, 30 * len(hh) + 120)))
panel("het", "Fields, countries and career cohorts",
      "The coefficient is positive in every field with at least 200 eligible researchers and similar across the six countries. At a given "
      "team size it shrinks most in physics and astronomy.",
      [dict(name="dim", label="Group by", options=opts(HET.items())),
       dict(name="metric", label="Measure", options=opts([("fe", "fixed-effects coefficient"), ("rd", "mean premium"), ("rr", "ratio of success rates")]))], figs,
      "95% intervals from standard errors clustered by researcher and paper. Fields with fewer than 200 eligible researchers are omitted.")

# ------------------------------------------------------------------ 7. Q1 versus citations
jc = rd("q1_joint_classification.csv").iloc[2:].set_index("q1"); jc.index = jc.index.astype(int)
CL = [("1.1", "Q1 and top 10%", C_INTL), ("1", "Q1, not top 10%", C_LIGHT), ("0.1", "Q2–Q4, top 10%", C_DOM), ("0", "Q2–Q4, not top 10%", "#D9DBDD")]
figs = {}
fig = go.Figure([go.Bar(y=["International", "Non-international"], x=[100 * jc.loc[1, c], 100 * jc.loc[0, c]], name=n, orientation="h", marker_color=col,
                        text=[f"{100 * jc.loc[1, c]:.0f}", f"{100 * jc.loc[0, c]:.0f}"], textposition="inside", hovertemplate="%{y}: %{x:.1f}%<extra>" + n + "</extra>")
                 for c, n, col in CL])
figs["joint"] = js(layout(fig, "Share of distinct papers (%)", None, height=300, barmode="stack"))
qm = rd("q1_models.csv"); labs = list(qm.model)
fig = go.Figure(dots(labs, list(qm.beta), list(qm.beta - 1.96 * qm.se), list(qm.beta + 1.96 * qm.se), color=C_Q1))
figs["models"] = js(ylabels(layout(fig, "Coefficient of international paper (pp)", None, height=380, showlegend=False), labs))
panel("q1", "Journal placement versus citation success",
      f"On the papers with a SCImago quartile the within-researcher premium is about ten points for both outcomes, but the composition of "
      f"the gap differs: {NUM['qQshare']}% of the Q1 gap is found within researchers, against {NUM['qTshare']}% for citations on the same papers.",
      [dict(name="view", label="Show", options=opts([("joint", "joint classification of papers"), ("models", "fixed-effects coefficients")]))], figs,
      "The split of the two gaps is shown in the first panel (outcome selector).")

# ------------------------------------------------------------------ 8. robustness
rb = rd("robustness.csv")
GROUP = ["Main specification"] + ["Team size and weighting"] * 6 + ["Coding and sampling"] * 11 + ["Other outcomes"] * 3
rb["group"] = GROUP[:len(rb)]
GC = {"Main specification": "black", "Team size and weighting": C_DOM, "Coding and sampling": C_INTL, "Other outcomes": C_Q1}
RM = {"RD": "Mean premium (pp)", "G": "Paper-level gap (pp)", "within_share": "Within-researcher share of the gap (%)",
      "beta": "Fixed-effects coefficient (pp)", "beta_team": "Fixed-effects coefficient at a given team size (pp)"}
figs = {}
for k, lab in RM.items():
    r = rb if k == "within_share" else rb[~rb.spec.str.contains("FWCI")]
    r = r.iloc[::-1]
    fig = go.Figure()
    for gname, col in GC.items():
        s = r[r.group == gname]
        fig.add_trace(go.Bar(x=s[k], y=s.spec, orientation="h", name=gname, marker_color=col, customdata=s[["researchers", "comparable"]].to_numpy(),
                             hovertemplate="%{y}: %{x:.2f}<br>%{customdata[0]:,} researchers, %{customdata[1]:,} comparable<extra></extra>"))
    fig.add_vline(x=float(rb.loc[0, k]), line=dict(color="black", width=1, dash="dot"))
    fig.update_yaxes(categoryorder="array", categoryarray=list(r.spec))
    figs[k] = js(layout(fig, lab, None, height=640))
panel("robust", "Sensitivity of the results",
      f"Twenty alternative specifications. Coding and sampling choices hardly matter. How large teams are treated and how demanding the "
      f"success indicator is change the size of the premium in percentage points: with an indicator ranked within the sample, which marks "
      f"{NUM['ownRate']}% of papers as successful, the mean premium is {NUM['robOwn']} points while the within-researcher share stays at "
      f"{NUM['robOwnShare']}%.",
      [dict(name="metric", label="Measure", options=opts(RM.items()))], figs,
      "The dotted line marks the main specification. The log(1+FWCI) outcome is shown only for the within share, because its other columns are in log units.")

# ------------------------------------------------------------------ 9. the outcome indicator
pv = rd("prevalence.csv")
figs = {}
for b in ("year", "domain"):
    p = pv[pv.by == b]
    fig = go.Figure([go.Bar(x=p.group.astype(str), y=p[c], name=n, marker_color=col, hovertemplate="%{x}: %{y:.1f}%<extra>" + n + "</extra>")
                     for c, n, col in (("top_dom", "non-international papers, OpenAlex indicator", C_DOM), ("top_intl", "international papers, OpenAlex indicator", C_INTL),
                                       ("top_own", "all papers, indicator ranked within the sample", C_GREY))])
    fig.add_hline(y=10, line=dict(color="black", width=1, dash="dot"))
    figs[b] = js(layout(fig, None, "Share of papers in the top 10% (%)", height=380, barmode="group"))
panel("prev", "How often papers count as successful",
      "The OpenAlex top-10% indicator is calibrated on all records of a subfield, year and type, so the journal articles of active researchers "
      f"exceed the nominal rate. The indicator ranked within the sample marks one paper in ten as successful by construction ({NUM['ownRate']}%).",
      [dict(name="by", label="Group by", options=opts([("year", "publication year"), ("domain", "domain")]))], figs,
      "The dotted line marks the nominal 10%.")


# ------------------------------------------------------------------ tables
def table(df, cols, heads, fmt):
    rows = "".join("<tr>" + "".join(f"<td>{html.escape(fmt[c](r[c]) if c in fmt else str(r[c]))}</td>" for c in cols) + "</tr>" for _, r in df.iterrows())
    return "<table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in heads) + f"</tr></thead><tbody>{rows}</tbody></table>"


i0, f1 = (lambda v: f"{int(v):,}"), (lambda v: f"{v:.1f}")
sb = rd("sample_by_country.csv")
T_SAMPLE = table(sb, list(sb.columns), ["Country", "Papers", "International (%)", "Top 10%, non-intl. (%)", "Top 10%, intl. (%)", "Researchers", "Comparable", "Mean intl. share (%)"],
                 {"works": i0, "researchers": i0, "comparable": i0, "intl_share": f1, "top_dom": f1, "top_intl": f1, "mean_q": f1})
sf = rd("sample_flow.csv"); T_FLOW = table(sf, ["step", "works"], ["Step", "Works"], {"works": i0})
cc = rd("claims_check.csv"); T_CLAIMS = table(cc.assign(holds=cc.holds.map({True: "✓", False: "✗"})), ["claim", "holds"], ["Statement in the paper", "Holds"], {})

CARDS = [(NUM["gapG"] + " pp", "paper-level gap in top-10% rates"), (NUM["withinShare"] + "%", "of the gap found within researchers"),
         (NUM["RD"] + " pp", "mean premium of comparable researchers"), (NUM["feTeam"] + " pp", "coefficient at a given team size"),
         (NUM["qQshare"] + "%", "within share for Q1 placement"), (NUM["nComp"], "comparable researchers")]

# ------------------------------------------------------------------ page
os.makedirs(DOCS, exist_ok=True)
open(os.path.join(DOCS, "plotly.min.js"), "w", encoding="utf-8").write(get_plotlyjs())
open(os.path.join(DOCS, ".nojekyll"), "w").write("")
nav = "".join(f'<a href="#{p["id"]}">{html.escape(p["title"])}</a>' for p in PANELS) + '<a href="#data">Sample and data</a><a href="#checks">Checks</a>'


def panel_html(p):
    ctl = "".join(f'<label>{html.escape(c["label"])} <select data-panel="{p["id"]}" data-name="{c["name"]}">'
                  + "".join(f'<option value="{html.escape(o["value"])}">{html.escape(o["label"])}</option>' for o in c["options"]) + "</select></label>"
                  for c in p["controls"])
    note = f'<p class="note">{html.escape(p["note"])}</p>' if p.get("note") else ""
    return (f'<section id="{p["id"]}"><h2>{html.escape(p["title"])}</h2><p>{html.escape(p["text"])}</p>'
            f'<div class="controls">{ctl}</div><div class="plot" id="plot-{p["id"]}"></div>{note}</section>')


links = [(CFG["repo_url"], "Code on GitHub"), (CFG["doi_url"], "Data and code on Zenodo"), (CFG["colab_url"], "Open the notebook in Colab")]
page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(CFG['title'])} – results dashboard</title>
<style>
body{{font-family:Helvetica Neue,Helvetica,Arial,sans-serif;color:#222;margin:0;background:#fafafa;line-height:1.5}}
header{{background:#1D637C;color:#fff;padding:28px 6vw 22px}} header h1{{margin:0 0 6px;font-size:26px;font-weight:600}}
header p{{margin:4px 0;opacity:.92}} header a{{color:#fff}}
nav{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:8px 6vw;z-index:10;display:flex;flex-wrap:wrap;gap:14px;font-size:14px}}
nav a{{color:#1D637C;text-decoration:none}} nav a:hover{{text-decoration:underline}}
main{{max-width:1100px;margin:0 auto;padding:10px 4vw 40px}}
section{{background:#fff;border:1px solid #e3e3e3;border-radius:6px;padding:18px 22px;margin:22px 0}}
h2{{margin:0 0 8px;font-size:20px;color:#1D637C}} .note{{font-size:13px;color:#555}}
.controls{{display:flex;flex-wrap:wrap;gap:18px;margin:10px 0}} select{{font-size:14px;padding:3px 6px;margin-left:4px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:18px 0}}
.card{{background:#fff;border:1px solid #e3e3e3;border-radius:6px;padding:12px 14px}} .card b{{display:block;font-size:24px;color:#1D637C}}
.card span{{font-size:13px;color:#444}}
table{{border-collapse:collapse;font-size:14px;width:100%;margin:8px 0 14px}} th,td{{border-bottom:1px solid #e5e5e5;padding:5px 8px;text-align:left}}
th{{background:#f3f6f7}} td:not(:first-child){{text-align:right}} #checks td:last-child{{text-align:center}}
.links a{{display:inline-block;margin:6px 14px 0 0;padding:5px 12px;border:1px solid #fff;border-radius:4px;text-decoration:none}}
footer{{font-size:13px;color:#555;max-width:1100px;margin:0 auto;padding:0 4vw 40px}}
</style></head><body>
<header><h1>{html.escape(CFG['title'])}</h1><p>{html.escape(CFG['subtitle'])}</p><p>{html.escape(CFG['authors'])}</p>
<p class="links">{''.join(f'<a href="{html.escape(u)}">{html.escape(t)}</a>' for u, t in links)}</p></header>
<nav>{nav}</nav>
<main>
<section><h2>About</h2><p>{html.escape(CFG['about'])}</p>
<div class="cards">{''.join(f'<div class="card"><b>{html.escape(v)}</b><span>{html.escape(t)}</span></div>' for v, t in CARDS)}</div>
<p class="note">{html.escape(CFG['data_notice'])}</p></section>
{''.join(panel_html(p) for p in PANELS)}
<section id="data"><h2>Sample and data</h2><p>{html.escape(CFG['data_text'])}</p>{T_SAMPLE}<h3>Sample flow</h3>{T_FLOW}</section>
<section id="checks"><h2>Checks</h2><p>The analysis script asserts every verbal statement of the paper against the data; the run that produced these results passed all of them.</p>{T_CLAIMS}</section>
</main>
<footer><p>{html.escape(CFG['citation'])}</p><p>Built from the result tables of the repository with plotly {plotly.__version__}. Code: MIT licence. Data: CC BY 4.0, derived from OpenAlex (CC0).</p><p>Supported by the National Research, Development and Innovation Office (NKFIH) of Hungary, grant ADVANCED_26 – 157695.</p></footer>
<script src="plotly.min.js"></script>
<script>
const PANELS = {json.dumps({p['id']: dict(controls=[c['name'] for c in p['controls']], figs=p['figs']) for p in PANELS}, separators=(',', ':'))};
function key(pid) {{
  return PANELS[pid].controls.map(n => document.querySelector(`select[data-panel="${{pid}}"][data-name="${{n}}"]`).value).join('|');
}}
function draw(pid) {{
  const fig = PANELS[pid].figs[key(pid)];
  const el = document.getElementById('plot-' + pid);
  if (!fig) {{ el.textContent = 'No figure for this selection.'; return; }}
  Plotly.react(el, fig.data, fig.layout, {{responsive: true, displaylogo: false}});
}}
document.querySelectorAll('select[data-panel]').forEach(s => s.addEventListener('change', () => draw(s.dataset.panel)));
Object.keys(PANELS).forEach(draw);
</script></body></html>
"""
open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8").write(page)
n = sum(len(p["figs"]) for p in PANELS)
print(f"{len(PANELS)} panels, {n} figure variants -> docs/index.html ({os.path.getsize(os.path.join(DOCS, 'index.html')) / 1e6:.2f} MB)")
