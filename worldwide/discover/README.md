# The scan behind the page Discover

These scripts build `static/discover/` from public sources. They need no graphics card, no model and no account, but a fast connection: the images and maps are read in pieces from their servers. Sources and licences are in `DATA_SOURCES.md`, what the result is worth is in the main `README.md`.

```
pip install geopandas pyogrio shapely pyproj rasterio numba opencv-python scipy pandas pyarrow pillow requests mgrs geonamescache
```

Run the steps in this order from any folder. Each one reads what the others have written to `data/discover_build` (about 2 GB, `ATOM_DISCOVER_BUILD` moves it). Steps 2, 6 and 9 take a number of processes and go on where they stopped. With 4 cores and 16 GB of memory 3 processes are right.

| Step | Script | What it does | Writes |
|---|---|---|---|
| 1 | `sources.py` | downloads registers, borders, towns and the lists of files | `sources/`, `geo/` |
| 2 | `scan.py 3` | reads the yearly maps of all land and finds changes that lasted | `scan/` |
| 3 | `areas.py` | joins the pieces, compares every square of 5 km with alike ones | `areas`, `parts`, `cells`, `squares` |
| 4 | `registers.py` | solar parks, plants and mines from published registers | `register`, `solar`, `solar_shapes` |
| 5 | `choose_areas.py` | the 16,639 areas that get a second look | `chosen` |
| 6 | `second_look.py 3` | did the marked land change in the second dataset as well? | `look` |
| 7 | `describe.py` | certainty, place, comparison, entries of the registers | `described` |
| 8 | `choose.py` | kinds, verdicts, order | `candidates`, `finds` |
| 9 | `pictures.py 3` | photos of 2018 and 2025 and the marks for the map | `pics/` |
| 10 | `look.py` | contact sheets for looking at the finds, notes down verdicts | `verdicts.csv` in this folder |
| 11 | `details.py` | built-up land since 2000, land cover before the solar parks | `history.json`, `before.json` |
| 12 | `check.py` | how many finds are right, how many known projects are found | `check.json` |
| 13 | `export.py` | everything the app reads | `static/discover/` |

Steps 9 and 10 can be repeated: make pictures of the first candidates (`pictures.py candidates.parquet 1-800`), look at them (`look.py sheets 1 180`), note what is there (`look.py note 1234 yes 5678 no`), run `choose.py` again. Draw a random sample first (`look.py random 100`, then `note-random`), because the list changes with every verdict, and only a sample drawn beforehand says how often it is right.

`base.py` holds the folders and constants, `places.py` the country and the nearest town, `sentinel.py` the search for clear satellite images.

## What was done by hand

| File | Content |
|---|---|
| `verdicts.csv` | what was seen in the pictures of 1,597 areas, by an AI model. A verdict holds for an area of the same family, at the same place and of about the same size. If the scan marks something else there, it lapses and somebody has to look again |
| `frames.csv` | 16 finds whose first pictures were cloudy or missed the change: other years or another part of the find |
| `names.json` | 114 finds that are known by name, with a sentence and its source. Every source was read |
| `known_projects.csv` | 82 projects and events, written down before the result was looked at, to test what the scan misses |

## A new year

When the maps and the embeddings of another year are out, extend `YEARS` in `base.py`. `scan.py` packs the eight years into the bits of one byte and the year of a change into three bits, so a ninth year needs a wider table (`steps`, `kernel`, `count`) or a later first year. The app expects the years 2018 to 2025 as well (`atom/discover.py`, `web/js/discover.js`). The limits in `describe.py` were set by looking at 135 areas and should be checked again with a new random sample.
