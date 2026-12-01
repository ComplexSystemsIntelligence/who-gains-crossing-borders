# Analysis tables

The two tables are archived on Zenodo (https://doi.org/10.5281/zenodo.24715109) and are downloaded with

```
python -c "from collabpremium import fetch; fetch.download()"
```

which places them in `data/derived/` and checks their SHA-256 checksums (`collabpremium/fetch.py`).

## works.parquet

853,197 distinct works of type article published 2012–2023 with at least one author affiliated in AT, CZ, HR, HU, SI or SK
(retrieved from OpenAlex on 19 November 2026).

| Column | Meaning |
|---|---|
| `wid` | OpenAlex work identifier |
| `year` | publication year |
| `type` | OpenAlex work type (always article) |
| `lang` | language |
| `cbc` | total citation count at retrieval |
| `fwci` | field-weighted citation impact |
| `pct` | normalized citation percentile |
| `t1, t10` | OpenAlex top-1% and top-10% indicators |
| `sub, subn / fld, fldn / dom, domn` | primary subfield, field and domain (id, name) |
| `src, srcn, srct` | source id, name and type |
| `issn_l, issns` | linking ISSN and all ISSNs |
| `ncountry, ninst` | countries and institutions on the byline (OpenAlex counts) |
| `trunc, full_byline` | byline truncated in list responses; complete byline recovered |
| `nref` | number of references |
| `retr` | retracted |
| `n_auth, n_known` | authors; authors with a known country |
| `ctype` | collaboration type: SOLO, INST, DOM, INTL, UNK (strict rule) |
| `inc` | domestic-looking paper with an author of unknown country |
| `intl_incl` | international under the inclusive rule (more than one country) |
| `countries` | countries on the byline |
| `c2012 ... c2026` | citations received in each year |
| `sjr_sourceid, sjr_type, q_best, q_worst, n_cat, sjr, sjr_match` | matched SCImago source, best and worst category quartile, number of categories, SJR value, matching route |

## author_works.parquet

2,771,116 pairs of a researcher and a paper on which the researcher has an affiliation in one of the six countries
(397,367 researchers). Only the papers written under the researcher's home-country affiliation are kept.

| Column | Meaning |
|---|---|
| `wid` | OpenAlex work identifier |
| `aid` | OpenAlex author identifier |
| `pos` | author position: f first, m middle, l last |
| `corr` | 1 if marked as corresponding author |
| `orcid` | 1 if the author record has an ORCID iD (the iD itself is not included) |
| `own_cc` | the author's countries among the six on this paper |
| `own_inst` | the author's OpenAlex institution in the six countries on this paper |
| `n_own_countries` | number of countries of the author on this paper |
| `home` | home country of the researcher (country with most papers) |

## audit.json

Counts recorded when the tables were built (distinct works, truncated bylines recovered, collaboration types, coverage of the annual
citation counts).

See the data notice in the main README.
