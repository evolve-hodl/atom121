# atom121

A map-based analysis tool for satellite imagery. Click any point on Earth and see what has changed there: new construction, land cover, vegetation, water. It runs locally in the browser and uses only free data sources, most of them without an account.

The app shows measurements and states how reliable they are. Interpretations are kept separate and labelled as hypotheses. It gives no price forecasts and no buy or sell advice.

## Getting started

Requires macOS and Python 3.12 (Homebrew).

```bash
git clone https://github.com/evolve-hodl/atom121.git
cd atom121
./start.command
```

The script creates the Python environment on first launch and opens http://localhost:8521.

**Not included in this repository:** the trained model weights (`models/*.pt` and `models/*.ts`, about 120 MB) and the `data/` folder (cache and training data). Without the weights the app still runs, but falls back to simple spectral rules that are much less accurate. The scripts in `training/` show how the models were trained.

## Pages

| Page | What it does |
|---|---|
| Map | Start page. Click any location to compute changes, compare imagery with a before/after slider, and switch on layers for ports, straits, shipping routes, crop regions, radar and surface heat |
| Trade and climate | Time series for sea trade, straits and ocean temperature, each with its usual variation |
| Development | 20 test locations plus your own: built-up area, residential and commercial buildings, population, night lights, radar, heat, weather and official statistics, followed by clearly separated hypotheses |
| Watchlist | Your own locations: last 12 months and since 2000 |
| Location details | Time series, before/after, high-resolution imagery |
| Bitcoin network | Hash rate and difficulty |
| Edit locations | Add, change and delete locations |

### Map layers worth knowing

- **NAIP aerial imagery** for the contiguous US, Hawaii and Puerto Rico: 0.3 to 1 m resolution, 2010 to 2025, with a time slider and an infrared view.
- **Buildings from aerial images (USA)**: click a point, pick two NAIP years and press “Detect buildings”. A model classifies 2 x 2 km at 1 m into buildings, paved areas, roads, trees, low vegetation, bare soil and water, and marks buildings that are new in the later year.
- **Radar (Sentinel-1)**, from 2015. Sees through clouds. Buildings, metal and ships appear bright.
- **Surface heat (Landsat 8/9)**, from 2013. Mostly shows sun-heated roofs and asphalt, only rarely waste heat.

Tiles are loaded on demand for the visible area only.

## How accurate is it?

Measured on locations the models had never seen:

| Model | Result |
|---|---|
| Land cover, Sentinel-2 (10 m, from 2017) | 80 % of pixels correct. Built-up: 85 % precision, 92 % recall |
| Land cover, Landsat (30 m, older years) | 76 % of pixels correct |
| Buildings on NAIP aerial images (1 m, USA) | 89 % of pixels correct in Delaware. Buildings: 77 % precision, 89 % recall (F1 0.83). Bare soil is weak (F1 0.17) |
| Residential vs commercial zones, Sentinel-2 | Where buildings stand, 87 % of pixels get the right use. Commercial: 48 % precision, 35 % recall (Spain, Southeast Asia). Commercial area follows the EU value for 2020 at the 20 test locations (correlation 0.80) |
| New construction, Sentinel-2 | 53 % precision, 56 % recall in 9 test cities. The previous rule-based method reached 8 % and 7 % |

### Do the interpretation rules hold up?

The rules in `atom/interpretation.py` were fixed first and then checked against 1,598 US counties. A hit means that prices or rents moved in the predicted direction relative to the county's own state. Guessing scores 50 %.

| Rule | Cases | House prices 2018 to 2025 | Rents 2021 to 2024 |
|---|---|---|---|
| Commercial space grows faster than housing, so prices rise | 152 | 53 % (± 8) | 38 % (± 8) |
| Population grows faster than housing, so prices rise | 32 | 50 % (± 17) | 72 % (± 16) |
| Housing and commercial space both grow, so prices rise | 747 | 51 % (± 4) | 53 % (± 4) |
| Population shrinks, so prices lag | 259 | 56 % (± 6) | 63 % (± 6) |

Most rules are no better than guessing, and the first one was mostly wrong for rents. The app shows these results next to every hypothesis.

## Known limitations

- One image per year in the long-term series. Seasons, drought and snow can look like change.
- Bare soil, construction sites, open-pit mines and desert are hard to tell apart.
- Landsat 5/7 and 8/9 measure slightly differently, so a small jump around 2013 may not be real.
- The split between residential and commercial buildings (EU GHSL data) ends in 2020, and the 2020 value is extrapolated by the provider.
- Until the end of 2021, the cloud mask supplied with Sentinel-2 took many bright warehouse roofs for clouds. The app corrects this using missing cloud shadows, but single patches can still be masked wrongly.
- The built-up area in a single year can be off by several square kilometres. The app therefore uses a robust trend line and shows the usual variation.
- The models do not work on NAIP imagery. They need two infrared bands that NAIP lacks.
- Dates of the Esri Wayback imagery are map release dates, not capture dates.
- Official statistics cover a whole county, region or country, not the image area.

## Project layout

```
app.py                  entry point and navigation
views/                  the individual pages
atom/area_map/          map component (area_map.js, naip.js, overlays.js, area_map.css)
atom/point.py           computes change at any point
atom/buildings.py       buildings and new buildings on US aerial images (NAIP)
atom/model.py           applies the trained models
atom/development.py     collects all time series for a location and tests whether a change stands out from the noise
atom/interpretation.py  fixed rules that turn measurements into hypotheses
atom/sources/           data sources (satellites, radar, night lights, buildings, statistics, shipping, climate)
atom/analysis/          change detection and tables
config/                 locations and location types
notebooks/              notebooks that run the training on Kaggle
training/               training, evaluation and backtest scripts
models/                 measured accuracy of the models (JSON)
```

Refresh all watchlist locations without the user interface:

```bash
.venv/bin/python refresh.py
```

## Data and licences

Sources and licences of all data and weights are listed in [DATA_SOURCES.md](DATA_SOURCES.md). Planned training runs are in [TRAINING.md](TRAINING.md).

This repository has no open-source licence. The code can be viewed here, but all rights are reserved. The bundled MapLibre GL JS library is under its own licence (`static/lib/LICENSE-maplibre.txt`).

Nothing in this project is investment advice.
