# Data sources and licences

As of 3 December 2026. Compiled from the providers' own statements. This is not legal advice.

## Models in `models/`

The weights are not part of this repository.

| File | Starting weights | Training data | Commercial use |
|---|---|---|---|
| `land_cover_sentinel2.pt`, `land_cover_landsat.pt` | ResNet-18 pretrained on ImageNet (code MIT/Apache) | Dynamic World Expert, ESA WorldCover 2021, Sentinel-2, Landsat | unclear, ImageNet itself is for research only |
| `land_cover_sentinel2_v2.pt` (current Sentinel-2 model) | TerraMind 1.0 tiny (Apache 2.0) | Dynamic World Expert | data yes, but trained on Kaggle, which is for non-commercial use only. Train again on other hardware first |
| `buildings_naip.pt` (buildings on US aerial images) | none, trained from zero | NAIP 2013/14 (public domain), Chesapeake Bay land cover (CDLA-Permissive 1.0, credit the Chesapeake Conservancy) | data yes, but trained on Kaggle, which is for non-commercial use only. Train again on other hardware first |
| `built_use_sentinel2.pt` (residential vs commercial) | land cover model v2 | GHSL BUILT-C 2018 (CC BY 4.0), Sentinel-2 | data yes, but trained on Kaggle, which is for non-commercial use only. Train again on other hardware first |
| `new_buildings_sentinel2.pt` (trial layer, new roofs outside Europe and the US) | land cover model v2 | Open Buildings 2.5D Temporal (CC BY 4.0), Sentinel-1, Sentinel-2 | labels yes, but trained on Kaggle, which is for non-commercial use only |
| `new_construction_combined.npz` (new construction from several kinds of data, decision trees) | none, trained from zero without a graphics card and not on Kaggle | Sentinel-2, Impact Observatory land cover (CC BY 4.0), Global Forest Change (CC BY 4.0), Global Renewables Watch (MIT), AlphaEarth embeddings (CC BY 4.0), VIIRS night light (CC BY 4.0) | yes, with attribution |
| `new_construction_sentinel2.pt` (only where the combined model has no data) | land cover model | additionally OSCD | **no**, the OSCD labels are CC BY-NC-SA |
| `crop_yield.json` (measured values) | none | USDA, IBGE, NOAA, NASA POWER | yes, check the IBGE terms first |
| Oil tanks (unfinished) | YOLO11 | Umbra, OpenStreetMap | **no** without source disclosure or a licence (AGPL-3.0). On hold |

## Training data

| Data | Licence | Usable for a commercial model |
|---|---|---|
| Sentinel-2 (Copernicus) | free, attribution | yes |
| Landsat (USGS) | public domain | yes |
| Dynamic World Expert (Tait et al. 2021) | CC BY 4.0 | yes, with attribution |
| ESA WorldCover 2021 | CC BY 4.0 | yes, with attribution |
| Google Open Buildings 2.5D Temporal | CC BY 4.0 or ODbL, user's choice | yes, under CC BY 4.0 |
| Umbra Open Data | CC BY 4.0 | yes, with attribution |
| NAIP aerial imagery (USDA), display only so far | public domain according to data.gov, credit requested. Confirm with USDA for imagery from 2020 onwards | yes |
| Chesapeake Bay land cover 2013/14, 1 m (Chesapeake Conservancy, read from the Planetary Computer) | CDLA-Permissive 1.0 as published on [LILA BC](https://lila.science/datasets/chesapeakelandcover), credit requested. Confirm before commercial use | yes |
| GHSL BUILT-C 2018, residential and non-residential (European Union) | CC BY 4.0 | yes, with attribution |
| Sentinel-1 RTC (Copernicus, processed for the Planetary Computer) | CC BY 4.0 | yes, with attribution |
| AlphaEarth Foundations satellite embeddings, annual, Google and Google DeepMind (cloud-optimised copy on Source Cooperative, `tge-labs/aef`): checks the answers, input of the combined model. "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind." | CC BY 4.0 | yes, with attribution |
| VIIRS night light, monthly composites 2012 to June 2025 (World Bank, Light Every Night, public bucket `globalnightlight`): input of the combined model | CC BY 4.0. The entry in the AWS registry links to this licence but calls it ODbL, ask the World Bank before selling a product | yes, with attribution |
| Impact Observatory annual land cover 10 m (public bucket `io-10m-annual-lulc`): answers for newly developed and cleared land | CC BY 4.0 | yes, with attribution |
| Global Forest Change v1.13 (Hansen, University of Maryland): shows the combined model what is forest loss and not construction | CC BY 4.0 | yes, with attribution |
| Global Renewables Watch, solar parks (Microsoft): answers for newly developed land | MIT | yes |
| OSCD | CC BY-NC-SA 4.0 | **no** |
| OpenStreetMap | ODbL | needs checking |
| SpaceNet 7 | labels CC BY-SA 4.0, image rights (Planet) unclear | not used |

## Time series and interpretation

| Data | Used for | Licence |
|---|---|---|
| GHSL R2023A (European Union, JRC) | residential and commercial buildings, population | CC BY 4.0 |
| VIIRS night lights, annual VNL V2 (Earth Observation Group), Zenodo 7750174 | brightness 2012 to 2024 | CC BY 4.0 |
| Sentinel-1 RTC (Copernicus, processed for the Planetary Computer) | radar layer and time series | CC BY 4.0 |
| Landsat 8/9 surface temperature (USGS) | heat layer and time series | public domain |
| NASA POWER | rain, temperature | free, credit requested |
| World Bank, World Development Indicators | country: economy, population | CC BY 4.0 |
| OECD, Analytical House Prices | country: rents, house prices | CC BY 4.0 (OECD default since July 2024) |
| Eurostat | region: population, industry | reuse permitted, including commercial, with attribution |
| BLS, FHFA, US Census Bureau | US counties: jobs, house prices, rents | public domain (US government) |

Considered but not used:

- **ERA5:** per-location time series need an account or very large downloads. NASA POWER is used instead.
- **HUD Fair Market Rents:** the site blocks automated requests.
- **WorldPop:** covers the same need as GHSL.
- **GISCO region boundaries:** commercial use is restricted, so region codes are entered by hand in `config/test_locations.yaml`.

## World view (`static/world/`)

No own model and no training. All sources allow commercial use with attribution.

| Data | Used for | Licence |
|---|---|---|
| Impact Observatory annual land cover 10 m, 2018 to 2025 (public bucket `io-10m-annual-lulc`) | built-up land and farmland per year | CC BY 4.0 |
| Hansen/UMD Global Forest Change v1.13 | forest loss per year | CC BY 4.0 |
| Harmonized Nighttime Lights 1992 to 2025 (Chiovelli, Michalopoulos, Papaioannou and Regan 2026, Zenodo 20558766) | light at night per year | CC BY 4.0 |
| World Bank, GDP at constant prices | only to test how far light follows the economy | CC BY 4.0 |
| GLAD GLCLUC v2, 2000 to 2020 (Potapov et al. 2022) | longer view | CC BY |
| Global Carbon Budget, cement, via Our World in Data | second opinion on building activity | CC BY 4.0 |
| Natural Earth | borders and names. Crimea is counted as Ukraine | public domain |

Considered but not used: the yearly built-up maps for 2015 to 2024 in the GLAD bucket (not announced as a finished product, no licence stated), GUBAD (large cities only).

## Discover (`static/discover/`)

No own model and no training. All sources allow commercial use with attribution. The app names them on the page of every find.

| Data | Used for | Licence |
|---|---|---|
| Impact Observatory annual land cover 10 m, 2018 to 2025 (public bucket `io-10m-annual-lulc`) | the scan: where the land changed for good, and when | CC BY 4.0 |
| AlphaEarth Foundations satellite embeddings, annual, 2018 and 2025, Google and Google DeepMind (cloud-optimised copy on Source Cooperative, `tge-labs/aef`) | second, independent opinion on each area, and solar parks that look like registered ones. "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind." | CC BY 4.0 |
| Global Renewables Watch (Microsoft), solar, second quarter of 2024 | outlines and years of solar parks | MIT |
| Global Energy Monitor trackers: power plants, coal mines, iron ore mines, steel, cement and chemical plants, LNG and coal terminals, oil and gas fields (copy on Source Cooperative, `portolan-mirrors/global-energy-monitor-catalog`) | names, sizes and start years of plants and mines | CC BY 4.0 |
| GLAD GLCLUC v2, 2000 to 2020 (Potapov et al. 2022) | what was built on the same land before | CC BY |
| Sentinel-2 L2A, bucket `sentinel-cogs` | images from before and after. "Contains modified Copernicus Sentinel data 2017 to 2025" | free, also commercial, with attribution |
| GeoNames (through the package `geonamescache`) | nearest town | CC BY 4.0 |
| Natural Earth | countries, regions, parts of the world. Crimea is counted as Ukraine | public domain |

Facts about known projects (`known` in `finds.json`) are short sentences in own words, each with a link to the page they were read on: mostly Wikipedia, otherwise builders, authorities, NASA and newspapers.

Considered but not used: UNOSAT damage assessments (CC BY-SA, which would oblige the whole table to the same licence). Only a published figure is quoted, with a link to the UN page.

## Miner sites (`config/mining_sites.yaml`, page "Miner sites")

No model is trained for this part. The existing land cover model is applied to Sentinel-2.

| Data | Used for | Licence |
|---|---|---|
| Sentinel-1 RTC (Copernicus, processed for the Planetary Computer) | monthly strong-backscatter area per site | CC BY 4.0 |
| Sentinel-2 L2A (Copernicus) | monthly built-up or bare area, thumbnails | free, attribution |
| Landsat 8/9 Collection 2 surface temperature (USGS) | site minus surroundings, per scene | public domain |
| Company press releases, SEC filings, earnings calls | stated targets, reported completions and delays, curtailment months. Each entry links its source | quoted as facts with a link, no text copied |
| Texas TDLR project filings (state register) | street addresses of three Texas sites | public record |
| US Census Bureau geocoder | address to coordinate | public domain |
| OpenStreetMap / Nominatim | two site locations | ODbL, credit OpenStreetMap contributors |
| Google Maps place pins (looked up by hand, not downloaded) | coordinates of nine sites, each checked on Sentinel-2 where marked `verified: true` | only the coordinate is used |
| Public data centre lists (Epoch AI data centre list, Baxtel, a data centre tracker) | addresses and campus coordinates of several sites | only the address or coordinate is used, the source is named in `location_source` |

The street addresses and coordinates are of company campuses, not of people.

## Display only

Esri imagery and the OpenStreetMap place search are included for private use. A commercial product would have to replace or license them.

NAIP, radar and heat tiles come from the Microsoft Planetary Computer. The service is free and comes without guarantees.

The images of the start page (`web/home/`) are Sentinel-2 of 2018 and 2025: contains modified Copernicus Sentinel data. The typeface Archivo (`web/fonts/`) is under the SIL Open Font License, see `web/fonts/LICENSE-archivo.txt`.

## Ready-made building models that were checked and not used

| Model | Reason |
|---|---|
| `hotosm/dinov3s-buildings` | training data mixes CC BY 4.0 and ODbL, backbone under the separate DINOv3 licence |
| `giswqs/whu-building-unetplusplus-efficientnet-b4` | weights Apache 2.0, but ImageNet backbone and unclear licence of the WHU training data |

## Worldwide construction model (training 7, planned)

- Impact Observatory annual land cover 10 m (io-lulc-annual-v02, Planetary Computer), CC BY 4.0: newly developed and cleared land 2018 to 2023, and in the worldwide test to mark replacements in the Netherlands.
- Dutch building register BAG (PDOK), CC0: test only.
- USGS LCMAP CONUS v1.3, public domain: test only.
- Hand-drawn outlines of the visual test set: test only, never training.
