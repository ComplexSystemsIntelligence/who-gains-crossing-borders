"""Independent check of the citations a paper had received by the end of 2016.

The analysis reconstructs these citations from the annual citation counts of each
work. The check counts, for a stratified sample of baseline papers, the citing
works published before 2017 (`filter=cites:<work>,publication_year:<2017`) and
compares the two numbers. `frozen()` returns the check made on the retrieval day
of the paper; `run()` repeats it (120 list requests with an OpenAlex API key).
"""
import io, time
import pandas as pd

STRATA = [-1, 0, 5, 20, 10 ** 6]            # citations by the end of 2016: 0, 1-5, 6-20, more than 20
LABELS = ["0", "1-5", "6-20", ">20"]


def sample(works, per_stratum=30, seed=3):
    """Journal papers of 2012-2015, stratified by reconstructed citations to 2016."""
    w = works[(works["year"] >= 2012) & (works["year"] <= 2015) & works["srct"].eq("journal")].copy()
    w["c2016"] = w[[f"c{y}" for y in range(2012, 2017)]].sum(axis=1)
    w["stratum"] = pd.cut(w["c2016"], STRATA, labels=LABELS)
    return w.groupby("stratum", observed=True).sample(per_stratum, random_state=seed)[["wid", "year", "c2016"]]


def run(works, key, per_stratum=30, seed=3):
    import requests
    s, rows = requests.Session(), []
    for r in sample(works, per_stratum, seed).itertuples():
        for k in range(4):
            resp = s.get("https://api.openalex.org/works", timeout=60,
                         params={"filter": f"cites:{r.wid},publication_year:<2017", "per_page": 1, "select": "id", "api_key": key})
            if resp.status_code == 200:
                break
            time.sleep(2 ** k)
        rows.append((r.wid, r.year, r.c2016, resp.json()["meta"]["count"]))
    return pd.DataFrame(rows, columns=["wid", "year", "c2016", "links2016"])


def summary(v):
    d = v["links2016"] - v["c2016"]
    return {"n": len(v), "spearman": float(v["c2016"].corr(v["links2016"], method="spearman")),
            "exact": float((d == 0).mean()), "within_one": float((d.abs() <= 1).mean()),
            "sum_series": int(v["c2016"].sum()), "sum_links": int(v["links2016"].sum())}


def frozen():
    """The check of 19 November 2026 (work, year, annual-series count, citing-link count)."""
    return pd.read_csv(io.StringIO(FROZEN))


FROZEN = """wid,year,c2016,links2016
W1201402775,2014,0,0
W2104222047,2013,0,0
W2410201858,2015,0,0
W1625533157,2013,0,0
W2898293132,2015,0,0
W2260292610,2012,0,0
W3013562721,2012,0,0
W976614830,2015,0,0
W4253466977,2015,0,0
W2120487919,2012,0,0
W1843382854,2014,0,0
W2053396514,2012,0,0
W2065290894,2014,0,0
W624829976,2014,0,0
W2107854786,2012,0,0
W1600824133,2015,0,0
W2095745541,2014,0,0
W2154375250,2013,0,0
W2944038908,2012,0,0
W2160691002,2015,0,0
W2521723018,2014,0,0
W2020439226,2014,0,0
W2164311499,2014,0,0
W2794831870,2015,0,0
W2396899767,2015,0,0
W2336208357,2015,0,0
W975618656,2015,0,0
W2192301122,2015,0,0
W255797195,2014,0,0
W2043492734,2015,0,0
W769236573,2013,3,3
W2129176186,2012,3,3
W2075085923,2015,1,1
W1934707163,2015,2,2
W2736201585,2015,1,1
W2028482762,2013,1,1
W1927396780,2015,2,2
W2220438287,2015,4,4
W2599207179,2013,1,1
W2136790736,2013,1,1
W2051851659,2014,3,3
W48755986,2013,4,4
W1999425541,2014,5,5
W2021912326,2015,3,3
W1976336100,2014,1,2
W2075690043,2014,2,2
W2564980560,2015,1,1
W1999032004,2014,4,4
W2022526689,2012,5,7
W2398708360,2014,2,2
W1829001516,2012,4,2
W1512409204,2013,1,1
W1604738584,2012,1,1
W2333575327,2013,1,1
W2013533995,2012,2,2
W2062072318,2013,3,3
W2240828606,2015,1,1
W1800538744,2012,1,1
W2021980427,2013,4,5
W1865797028,2015,1,1
W3033208595,2014,18,18
W3032925443,2014,6,6
W1964724689,2012,14,14
W2026917981,2012,8,8
W30253770,2012,9,9
W1997359160,2014,14,13
W2054129016,2012,10,10
W2054335978,2013,18,17
W2094433692,2013,9,9
W1980545402,2013,10,10
W2319981961,2012,8,8
W1991924661,2015,12,12
W2157237227,2013,15,15
W1977186611,2014,8,8
W2329754123,2014,10,10
W2198728834,2015,10,10
W2096975806,2014,12,12
W2110507524,2015,20,20
W2005582658,2012,9,9
W2013304614,2013,14,14
W1993948828,2012,18,18
W1997213888,2013,7,6
W2041713105,2013,11,10
W2022450425,2013,7,7
W2001339806,2012,6,6
W2037042845,2015,15,15
W1917761142,2012,12,12
W2130193670,2014,6,6
W2098260634,2013,12,12
W2171551521,2013,8,7
W1970668179,2012,22,21
W2165175840,2014,65,66
W2026415340,2012,40,40
W1971963271,2014,26,25
W1965908712,2013,31,31
W2143828605,2013,38,35
W2040142372,2013,53,52
W2017536384,2013,26,26
W1968653346,2014,22,21
W1527449024,2013,51,51
W2000303013,2012,26,26
W2119425664,2012,65,63
W2120070286,2013,27,27
W1996790388,2013,22,22
W2030444684,2012,201,201
W2027068239,2013,22,22
W1967359711,2014,30,29
W1997823273,2013,39,38
W2093105792,2015,68,66
W2155842134,2012,24,24
W2119802815,2013,48,49
W1963727496,2012,33,31
W3122502408,2013,28,29
W2108011111,2013,26,26
W1975438923,2014,23,23
W2038397847,2012,30,29
W1998564647,2012,50,48
W2038341358,2013,48,45
W2032752920,2012,86,87
W2073742256,2013,53,54
"""
