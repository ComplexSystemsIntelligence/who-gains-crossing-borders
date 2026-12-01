"""OpenAlex extraction for the six-country author-work census.

One partition = (country, publication year). Each partition is paged with a
cursor (200 works per request) and stored as compact gzip JSON-lines pages, so
an interrupted run resumes without spending requests twice.

Usage:  OPENALEX_API_KEY=... python -m collabpremium.extract --out data/cache
"""
import argparse, gzip, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import requests

API = "https://api.openalex.org/"
COUNTRIES = ["HU", "CZ", "SK", "SI", "HR", "AT"]
YEARS = list(range(2012, 2024))
SELECT = ("id,doi,publication_year,type,language,cited_by_count,fwci,"
          "citation_normalized_percentile,counts_by_year,authorships,primary_topic,"
          "primary_location,countries_distinct_count,institutions_distinct_count,"
          "is_retracted,is_paratext,referenced_works_count,is_authors_truncated")
_lock = threading.Lock()
_state = {"remaining": None, "calls": 0, "stop": False}


def short(x):
    """'https://openalex.org/W123' -> 'W123'; subfield URLs -> trailing id."""
    return x.rsplit("/", 1)[-1] if isinstance(x, str) else x


def compact_authorship(a):
    insts = [[short(i.get("id")), i.get("country_code"), i.get("type"),
              [short(l) for l in (i.get("lineage") or [])]]
             for i in (a.get("institutions") or [])]
    au = a.get("author") or {}
    return [short(au.get("id")), (a.get("author_position") or "?")[0],
            int(bool(a.get("is_corresponding"))), int(bool(au.get("orcid"))),
            insts, a.get("countries") or []]


def compact_work(w):
    """Keep only what coding and analysis need (see module docstring)."""
    pct = w.get("citation_normalized_percentile") or {}
    pt = w.get("primary_topic") or {}
    src = ((w.get("primary_location") or {}).get("source")) or {}
    return {
        "id": short(w["id"]), "doi": w.get("doi"), "y": w.get("publication_year"),
        "type": w.get("type"), "lang": w.get("language"),
        "cbc": w.get("cited_by_count"), "fwci": w.get("fwci"),
        "pct": pct.get("value"), "t1": pct.get("is_in_top_1_percent"),
        "t10": pct.get("is_in_top_10_percent"),
        "cby": {str(c["year"]): c["cited_by_count"] for c in (w.get("counts_by_year") or [])},
        "topic": short(pt.get("id")),
        "sub": short((pt.get("subfield") or {}).get("id")), "subn": (pt.get("subfield") or {}).get("display_name"),
        "fld": short((pt.get("field") or {}).get("id")), "fldn": (pt.get("field") or {}).get("display_name"),
        "dom": short((pt.get("domain") or {}).get("id")), "domn": (pt.get("domain") or {}).get("display_name"),
        "src": short(src.get("id")), "srcn": src.get("display_name"), "srct": src.get("type"),
        "issn_l": src.get("issn_l"), "issn": src.get("issn") or [],
        "ncountry": w.get("countries_distinct_count"), "ninst": w.get("institutions_distinct_count"),
        "trunc": bool(w.get("is_authors_truncated")), "nref": w.get("referenced_works_count"),
        "retr": bool(w.get("is_retracted")), "para": bool(w.get("is_paratext")),
        "au": [compact_authorship(a) for a in (w.get("authorships") or [])],
    }


def get(session, path, params, key, tries=6):
    params = dict(params, api_key=key)
    for k in range(tries):
        try:
            r = session.get(API + path, params=params, timeout=120)
        except requests.RequestException as e:
            time.sleep(2 ** k); continue
        rem = r.headers.get("X-RateLimit-Remaining")
        with _lock:
            _state["calls"] += 1
            if rem is not None:
                _state["remaining"] = int(float(rem))
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 and rem is not None and int(float(rem)) <= 0:
            with _lock: _state["stop"] = True
            raise RuntimeError("daily OpenAlex budget exhausted")
        time.sleep(2 ** k)
    raise RuntimeError(f"request failed after {tries} tries: {path} {r.status_code} {r.text[:200]}")


def fetch_partition(cc, year, out, key, reserve, log):
    d = os.path.join(out, f"{cc}_{year}")
    os.makedirs(d, exist_ok=True)
    done = os.path.join(d, "DONE")
    if os.path.exists(done):
        return json.load(open(done))
    cur_file = os.path.join(d, "cursor.json")
    st = json.load(open(cur_file)) if os.path.exists(cur_file) else {"cursor": "*", "page": 0, "n": 0}
    s = requests.Session()
    flt = f"authorships.institutions.country_code:{cc},publication_year:{year},type:article"
    meta_count = None
    while st["cursor"]:
        with _lock:
            if _state["stop"] or (_state["remaining"] is not None and _state["remaining"] < reserve):
                _state["stop"] = True
                return {"cc": cc, "year": year, "complete": False, **st}
        j = get(s, "works", {"filter": flt, "per_page": 200, "cursor": st["cursor"],
                             "sort": "publication_date:asc", "select": SELECT}, key)
        meta_count = j["meta"]["count"]
        res = j["results"]
        if res:
            st["page"] += 1
            with gzip.open(os.path.join(d, f"p{st['page']:05d}.jsonl.gz"), "wt", encoding="utf-8") as f:
                for w in res:
                    f.write(json.dumps(compact_work(w), ensure_ascii=False) + "\n")
            st["n"] += len(res)
        st["cursor"] = j["meta"].get("next_cursor") if res else None
        json.dump(st, open(cur_file, "w"))
    info = {"cc": cc, "year": year, "complete": True, "n": st["n"], "pages": st["page"],
            "meta_count": meta_count, "filter": flt, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(info, open(done, "w"))
    log(f"done {cc} {year}: n={st['n']} meta={meta_count} pages={st['page']} remaining={_state['remaining']}")
    return info


def run(out, key, countries=COUNTRIES, years=YEARS, reserve=400, workers=6, logfile=None):
    os.makedirs(out, exist_ok=True)
    lf = open(logfile, "a") if logfile else None
    def log(msg):
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        if lf: lf.write(line + "\n"); lf.flush()
    def country_job(cc):
        return [fetch_partition(cc, y, out, key, reserve, log) for y in years]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        infos = [i for lst in ex.map(country_job, countries) for i in lst]
    json.dump({"partitions": infos, "select": SELECT, "calls_this_run": _state["calls"],
               "remaining": _state["remaining"]}, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    log(f"finished: complete={sum(i['complete'] for i in infos)}/{len(infos)} calls={_state['calls']} remaining={_state['remaining']}")
    return infos


def fetch_full_authorships(ids, out, key, workers=8, log=print):
    """Works with more than 100 authors are truncated in list responses; the
    single-work endpoint returns the full byline (and costs no list credit)."""
    os.makedirs(out, exist_ok=True)
    def one(wid):
        p = os.path.join(out, wid + ".json.gz")
        if os.path.exists(p): return 0
        j = get(requests.Session(), "works/" + wid, {"select": "id,authorships,is_authors_truncated"}, key)
        rec = {"id": wid, "trunc": bool(j.get("is_authors_truncated")),
               "au": [compact_authorship(a) for a in (j.get("authorships") or [])]}
        with gzip.open(p, "wt", encoding="utf-8") as f: json.dump(rec, f)
        return 1
    with ThreadPoolExecutor(max_workers=workers) as ex:
        n = sum(ex.map(one, ids))
    log(f"full authorships fetched: {n} new of {len(ids)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/cache")
    ap.add_argument("--countries", default=",".join(COUNTRIES))
    ap.add_argument("--years", default="2012-2023")
    ap.add_argument("--reserve", type=int, default=400)
    ap.add_argument("--log", default="logs/extract.log")
    a = ap.parse_args()
    y0, y1 = [int(x) for x in a.years.split("-")]
    key = os.environ.get("OPENALEX_API_KEY")
    if not key: sys.exit("OPENALEX_API_KEY is not set")
    run(a.out, key, a.countries.split(","), list(range(y0, y1 + 1)), a.reserve, logfile=a.log)
