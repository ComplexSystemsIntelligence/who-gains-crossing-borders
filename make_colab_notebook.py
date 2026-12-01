"""Build the Colab notebook from the package sources and run_analysis.py, execute it
and store the outputs in the file. Usage: python make_colab_notebook.py"""
import base64, io, json, os, re, shutil, sys, time
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "colab", "who_gains_from_crossing_borders.ipynb")
MODULES = [
    ("extract", "OpenAlex extraction", "One request returns 200 works. Each (country, year) partition is paged with a cursor and stored as compact gzip pages, so an interrupted run resumes without spending requests twice. Bylines longer than 100 authors are cut in list responses and are completed from the single-work endpoint."),
    ("classify", "Collaboration type of a paper", "The strict rule: a paper is international only if no country is shared by all authors with a known country. An author with affiliations in two countries does not make a paper international when a co-author shares one of them."),
    ("build", "Canonical tables", "`works` has one row per distinct work; `author_works` has one row per researcher and paper when the researcher's own affiliation on that paper lies in one of the six countries. A researcher is assigned to the country with most papers."),
    ("sjr", "Year-matched journal quartiles", "SCImago Best Quartile by ISSN and publication year. The source table is downloaded from the open `sjrdata` archive (fixed commit) and is not redistributed."),
    ("estimands", "Success rates, premiums and the exact identities", "Everything is computed from four counts per researcher. `gap_split` is the split of the paper-level gap, Eqs. (5) and (6) of the paper, with the symmetric and the two one-sided conventions; `group_gap` is Eq. (7) and `bennet` Eq. (8). `dispersion` estimates the spread of the underlying premiums, Eq. (3), and `pigeonhole` generates the researcher-by-paper bootstrap replicates."),
    ("sample", "Eligibility rules, windows and time-valid prior performance", "The rules were fixed before any premium was computed. Prior performance uses only citations received by the end of the baseline window."),
    ("fetch", "Download of the analysis tables", "The two tables of the paper are part of the tagged GitHub release, which is archived on Zenodo. The download checks every file against the checksum recorded when the tables were built."),
    ("validation", "Independent check of the citations received by the end of 2016", "For 120 baseline papers the citing works published before 2017 were counted through the `cites` filter and compared with the sum of the annual citation counts. The cell contains the code of the check and the result obtained on the retrieval day; `validation.run(works, key)` repeats it with 120 list requests."),
]


def md(text):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(src):
    return nbf.v4.new_code_cell(src.strip("\n"))


def read(rel):
    return open(os.path.join(ROOT, rel), encoding="utf-8").read()


cells = [md("""
# Who gains from crossing borders? — reproduction notebook

This notebook reproduces every number, table and figure of the paper *Who gains from crossing borders? A within-researcher accounting of the international collaboration premium*.

It contains the complete implementation in readable cells:

1. the Python package `collabpremium` (extraction from OpenAlex, coding of collaboration types, table building, journal quartiles, estimands and identities, sample rules, validation of the baseline citations);
2. unit tests of the coding rules and of the accounting identities;
3. the data step, which either loads the two frozen analysis tables or rebuilds them from OpenAlex with your own API key;
4. the analysis, section by section, with the tables and figures of the paper shown below the cells;
5. a comparison of the recomputed numbers with those printed in the paper.

**Data.** The notebook reads `works.parquet` and `author_works.parquet`. If they are not in `data/derived/`, it downloads them from the tagged GitHub release of the repository, which is archived on Zenodo (about 77 MB), and verifies their checksums, so no upload is needed in Colab. Setting `REBUILD = True` in Section 3 rebuilds the tables from OpenAlex instead (about 4,600 list requests with an API key, roughly 45 minutes); results then differ slightly from the paper because OpenAlex is updated continuously.

Run time with the frozen tables: about five minutes, most of it for the three researcher-by-paper bootstraps (500 replicates each; set the environment variable `CP_BOOT` to a smaller number for a quick run, which changes the intervals only).
"""),
         md("## 0. Setup"),
         code("""
import importlib.util, os, subprocess, sys
for pkg in ("pyfixest", "pyarrow"):
    if importlib.util.find_spec(pkg) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
os.makedirs("collabpremium", exist_ok=True); os.makedirs("tests", exist_ok=True)
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
"""),
         md("## 1. The `collabpremium` package\nEach cell writes one module to disk, so the code shown here is exactly the code that runs."),
         code("%%writefile collabpremium/__init__.py\n" + read("collabpremium/__init__.py"))]
for name, title, text in MODULES:
    cells += [md(f"### 1.{MODULES.index((name, title, text)) + 1} {title}\n{text}"), code(f"%%writefile collabpremium/{name}.py\n" + read(f"collabpremium/{name}.py"))]
cells += [md("## 2. Unit tests\nThe tests fix the coding rules on hand-made bylines and check on synthetic data that every identity closes to machine precision. Two tests show the point of the design. When success does not depend on the type of paper but stronger researchers collaborate abroad more, the paper-level gap is positive and the within-researcher term is zero under every convention. When all researchers succeed equally often, the sorting and support terms are zero even if some researchers publish in one mode only. A further test reproduces the worked example of Fig. 1."),
          code("%%writefile tests/test_classify.py\n" + read("tests/test_classify.py")),
          code("%%writefile tests/test_estimands.py\n" + read("tests/test_estimands.py")),
          code("import pytest\nassert pytest.main([\"-q\", \"-p\", \"no:cacheprovider\", \"tests\"]) == 0"),
          md("## 3. Data\nThe next cell locates the frozen tables. The cell after it is the complete rebuild from OpenAlex; it runs only when `REBUILD = True`."),
          code("""
REBUILD = False
DATA = os.environ.get("CP_DATA", "data/derived")
if not REBUILD and not os.path.exists(os.path.join(DATA, "works.parquet")):
    from collabpremium import fetch
    fetch.download(DATA)                      # the archived tables of the paper, checksums verified
assert REBUILD or os.path.exists(os.path.join(DATA, "works.parquet")), "works.parquet not found: see the note on data at the top"
os.environ["CP_DATA"] = DATA
print("analysis tables:", DATA)
"""),
          code("""
if REBUILD:
    import getpass, io, requests, pandas as pd
    from collabpremium import extract, build, sjr
    key = os.environ.get("OPENALEX_API_KEY") or getpass.getpass("OpenAlex API key: ")
    extract.run("data/cache", key)                                   # 72 country-year partitions
    extract.fetch_full_authorships(build.truncated_ids("data/cache"), "data/cache_full", key)
    works, aw = build.build("data/cache", "data/cache_full")
    sjr_table = pd.read_parquet(io.BytesIO(requests.get(sjr.SJR_URL, timeout=300).content))
    lookup, n_ambiguous = sjr.build_lookup(sjr_table)
    works = sjr.attach(works, lookup)
    aw, home = build.assign_home(aw)
    os.makedirs("data/derived", exist_ok=True)
    works.to_parquet("data/derived/works.parquet", index=False)
    aw.to_parquet("data/derived/author_works.parquet", index=False)
    os.environ["CP_DATA"] = DATA = "data/derived"
    print(len(works), "works;", aw["aid"].nunique(), "researchers;", n_ambiguous, "ambiguous ISSN rows dropped")
    from collabpremium import validation
    print("citing-link check on the rebuilt data:", validation.summary(validation.run(works, key)))
"""),
          md("## 4. Analysis\nThe cells below are the script `run_analysis.py`, split at its section marks. Every quoted number is stored in `NUM` and written to `paper/numbers.tex`, which the manuscript reads.")]

src = read("run_analysis.py")
blocks = re.split(r"(?m)^# %% ", src)
for blk in blocks[1:]:
    head, _, body = blk.partition("\n")
    if head.startswith("[md]"):
        continue
    if head.startswith("Consistency of the statements"):       # internal check of run_analysis.py, not shown in the notebook
        continue
    if head == "Figures":
        parts = re.split(r"(?m)^(?=# Figure: )", body)
        cells.append(md("### Figures\nEach figure is saved as PDF and PNG and shown below its cell."))
        for part in parts:
            if not part.strip():
                continue
            name = re.search(r'save\(fig, "(\w+)"\)', part).group(1)
            cells.append(code(part.rstrip() + f'\nfrom IPython.display import Image, display\ndisplay(Image(os.path.join(FIG, "{name}.png")))'))
        continue
    cells += [md("### " + head), code(body)]

ref = json.load(open(os.path.join(ROOT, "results", "numbers.json")))
cells += [md("## 5. Comparison with the numbers printed in the paper\n`REFERENCE` holds the values of `numbers.tex` in the submitted manuscript. With the frozen tables every value must be reproduced exactly."),
          code("REFERENCE = " + json.dumps(ref, indent=0, sort_keys=True).replace("\n", " ") + "\n"
               "diff = {k: (REFERENCE[k], NUM.get(k)) for k in REFERENCE if str(NUM.get(k)) != str(REFERENCE[k])}\n"
               "print(len(REFERENCE), 'numbers in the paper;', len(REFERENCE) - len(diff), 'reproduced exactly;', len(diff), 'differ')\n"
               "for k, (a, b) in sorted(diff.items()):\n    print(f'  {k}: paper {a}, recomputed {b}')")]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                  "language_info": {"name": "python"}, "colab": {"provenance": []}})

# ---- execute in a clean directory and store the outputs
work = os.path.join(ROOT, "nb_build")
shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
os.environ["MPLCONFIGDIR"] = os.path.join(ROOT, ".mplcache")
os.chdir(work); sys.path.insert(0, work)
os.environ["CP_DATA"] = os.path.join("..", "data", "derived")
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != ROOT]
shell = InteractiveShell.instance()
t0 = time.time(); n = 0
for c in nb.cells:
    if c.cell_type != "code":
        continue
    n += 1
    with capture_output() as cap:
        res = shell.run_cell(c.source, store_history=False)
    outs = []
    if cap.stdout:
        outs.append(nbf.v4.new_output("stream", name="stdout", text=cap.stdout))
    for o in cap.outputs:
        outs.append(nbf.v4.new_output("display_data", data={k: v for k, v in o.data.items()}, metadata=o.metadata or {}))
    if res.result is not None:
        data = {"text/plain": repr(res.result)}
        if hasattr(res.result, "_repr_html_"):
            data["text/html"] = res.result._repr_html_()
        outs.append(nbf.v4.new_output("execute_result", data=data, execution_count=n))
    c.outputs = outs; c.execution_count = n
    if not res.success:
        nbf.write(nb, OUT + ".failed.ipynb")
        raise SystemExit(f"cell {n} failed: {res.error_in_exec!r}\n{cap.stderr[-1500:]}")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
nbf.validate(nb); nbf.write(nb, OUT)
print(f"{n} code cells executed in {time.time() - t0:.0f} s -> {OUT} ({os.path.getsize(OUT) / 1e6:.2f} MB)")
