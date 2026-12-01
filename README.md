# Who gains from crossing borders?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24715109.svg)](https://doi.org/10.5281/zenodo.24715109)

Code, data and results dashboard for the paper

> Zsiborács, J., Gadár, L., Abonyi, J. (2026). *Who gains from crossing borders? A within-researcher accounting of the international collaboration premium.* Manuscript submitted to *Journal of Informetrics*.

Internationally co-authored papers are cited more than domestic ones. The paper compares each researcher's international papers with
the same researcher's other papers and derives exact accounting identities that split the paper-level advantage into a within-researcher
premium, the sorting of researchers between the two kinds of paper, and the unequal presence of researchers who publish in one mode only.
It applies them to the complete journal output of Austria, Croatia, Czechia, Hungary, Slovakia and Slovenia in OpenAlex.

| | |
|---|---|
| Results dashboard | https://complexsystemsintelligence.github.io/who-gains-crossing-borders/ |
| Data and code archive (Zenodo) | https://doi.org/10.5281/zenodo.24715109 |
| Notebook in Google Colab | [open](https://colab.research.google.com/github/ComplexSystemsIntelligence/who-gains-crossing-borders/blob/main/who_gains_from_crossing_borders.ipynb) |

## Quick start

```
pip install -r requirements.txt
python -m pytest tests -q                 # 21 tests of the coding rules and the identities
python -c "from collabpremium import fetch; fetch.download()"   # analysis tables (already in data/derived/ after a clone), checksums verified
python run_analysis.py                    # all numbers, tables and figures of the paper (about 3 minutes)
python dashboard/build_dashboard.py       # rebuilds docs/index.html from results/
```

`run_analysis.py` writes `results/` (result tables; `numbers.json` holds all 404 numbers quoted in the paper and
`claims_check.csv` the verbal statements of the paper that the script asserts), `figures/` and the LaTeX tables in `paper/`.
With the archived tables it reproduces `results/numbers.json` exactly. The bootstrap is seeded (500 replicates; the environment variable
`CP_BOOT` changes the number).

In Colab, open the notebook and run all cells: it writes the package to disk, runs the tests, downloads the tables from the tagged release and
shows every table and figure of the paper below the cells. The last section compares the recomputed numbers with those printed in the paper.

## Repository layout

| Path | Content |
|---|---|
| `collabpremium/` | `extract.py` (OpenAlex download), `classify.py` (collaboration types), `build.py` (analysis tables), `sjr.py` (journal quartiles), `estimands.py` (premiums, split of the paper-level gap on common support, group and two-window identities, researcher-by-paper bootstrap), `sample.py` (sample rules, prior performance), `validation.py` (check of the citations received by the end of 2016), `fetch.py` (download of the analysis tables from the GitHub release or Zenodo) |
| `tests/`, `conftest.py` | Unit tests |
| `run_analysis.py` | The complete analysis, cell by cell (`# %%` marks) |
| `make_colab_notebook.py` | Builds and executes `who_gains_from_crossing_borders.ipynb` from the sources |
| `results/`, `figures/` | Outputs of the reference run |
| `dashboard/`, `docs/` | Dashboard builder and the generated static site (GitHub Pages) |
| `data/` | The two analysis tables (`data/derived/`) and their description |

## Rebuilding the data from OpenAlex

Set `REBUILD = True` in Section 3 of the notebook, or call `collabpremium.extract.run` with an OpenAlex API key. The extraction needs
about 4,600 list requests; journal quartiles come from the `sjrdata` archive at commit f7ed827. The archived tables were retrieved on
19 November 2026. OpenAlex is updated continuously, so a rebuild gives slightly different numbers.

## Data notice

The tables are derived from OpenAlex (CC0) and contain OpenAlex work, author and institution identifiers together with bibliographic
facts about each paper (collaboration type, team size, citation counts, author position, corresponding-author flag, whether the author
has an ORCID iD). They are published for research on collaboration and research evaluation at the aggregate level. They must not be used
to rank or evaluate individual researchers. The dashboard and the paper report aggregates only. Requests concerning a specific record can
be sent to the corresponding author (zsiboracs.judit@uni-pannon.hu).

Journal quartiles and SJR values are taken from the SCImago Journal & Country Rank (https://www.scimagojr.com) via the `sjrdata` archive
and are included only as values matched to each paper.

## Licence and citation

Code: MIT licence (`LICENSE`). Data and results: CC BY 4.0. Please cite the paper and the Zenodo record (https://doi.org/10.5281/zenodo.24715109);
`CITATION.cff` has the details.

The work was supported by the National Research, Development and Innovation Office (NKFIH) of Hungary under grant ADVANCED_26 – 157695.
