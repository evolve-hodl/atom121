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
| `new_construction_combined.npz` (new construction from several kinds of data, decision trees) | none, trained from zero without a graphics card and not on Kaggle | Sentinel-2, Impact Observatory land cover (CC BY 4.0), Global Forest Change (CC BY 4.0, choice of the windows), Global Renewables Watch (MIT), IARPA SMART construction sites (MIT), AlphaEarth embeddings (CC BY 4.0), VIIRS night light (CC BY 4.0) | yes, with attribution |
| `solar_and_forest.npz` (new solar parks and forest lost after the last year of the forest map, decision trees) | none, trained from zero without a graphics card and not on Kaggle | Sentinel-2, Global Renewables Watch (MIT) and the Global Facility-Level Solar Photovoltaic Inventory (CC BY 4.0) for the answers about solar parks, Global Forest Change (CC BY 4.0) for those about forest, Global drivers of forest loss (CC BY 4.0, choice of the windows), Impact Observatory land cover (CC BY 4.0), AlphaEarth embeddings (CC BY 4.0), VIIRS night light (CC BY 4.0) | yes, with attribution |
| `new_construction_network.ts` (second judge of new construction, optional) | land cover model v2 | the images, land cover, embeddings, night light and solar parks of the line above, Open Buildings 2.5D Temporal (CC BY 4.0), Sentinel-1 | data yes, but trained on Kaggle, which is for non-commercial use only. Train again on other hardware first |
| `new_buildings_sharp.npz` (extra layer “New buildings (2 m)”, South America, optional) | none, decision trees | CBERS-4A images (CC BY-SA 3.0, INPE), Open Buildings 2.5D Temporal (CC BY 4.0), the images, embeddings and night light of `new_construction_combined.npz` | trained without Kaggle, but open: nobody has clarified whether the share-alike licence of the images extends to a model trained on them. Keep the file private and clarify this before selling |
| `single_buildings.npz` (extra layer “New buildings (map)”, optional) | none, decision trees | Overture Maps buildings (ODbL), Open Buildings 2.5D Temporal (CC BY 4.0), aerial images and laser scans of New Zealand (LINZ, CC BY 4.0), the images, embeddings and night light of `new_construction_combined.npz` | trained without Kaggle, but open: the layer needs the map every time, and nobody has clarified what the share-alike rule of the ODbL means for the model and its results. Keep the file private and clarify this before selling or publishing |
| `all_buildings.pt` (map of all buildings where Google's does not exist, optional) | none, trained from zero | Sentinel-2, Open Buildings 2.5D Temporal (CC BY 4.0), USA Structures (Oak Ridge National Laboratory and FEMA, CC BY 4.0), PLATEAU (Ministry of Land, Infrastructure, Transport and Tourism of Japan, CC BY 4.0) | data yes, but trained on Kaggle, which is for non-commercial use only. Train again on other hardware first |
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
| CBERS-4A, camera WPM (INPE) | CC BY-SA 3.0 | open, see `new_buildings_sharp.npz` above |
| Overture Maps, buildings (OpenStreetMap, Google Open Buildings, Microsoft, Esri and others) | ODbL, credit “© OpenStreetMap contributors, Overture Maps Foundation” | open, see `single_buildings.npz` above |
| Laser scans and aerial images of New Zealand (Toitū Te Whenua LINZ, public buckets `nz-elevation` and `nz-imagery`): answers for new buildings | CC BY 4.0 | yes, with attribution |
| Google Open Buildings 2.5D Temporal, also shown as it is in the layer “All buildings” | CC BY 4.0 or ODbL, user's choice | yes, under CC BY 4.0 |
| USA Structures (copy on Source Cooperative): answers for all buildings | CC BY 4.0 | yes, with attribution |
| Project PLATEAU, building outlines of Japanese cities (copy on Source Cooperative): answers for all buildings | CC BY 4.0 | yes, with attribution |
| Umbra Open Data | CC BY 4.0 | yes, with attribution |
| NAIP aerial imagery (USDA), display only so far | public domain according to data.gov, credit requested. Confirm with USDA for imagery from 2020 onwards | yes |
| Chesapeake Bay land cover 2013/14, 1 m (Chesapeake Conservancy, read from the Planetary Computer) | CDLA-Permissive 1.0 as published on [LILA BC](https://lila.science/datasets/chesapeakelandcover), credit requested. Confirm before commercial use | yes |
| GHSL BUILT-C 2018, residential and non-residential (European Union) | CC BY 4.0 | yes, with attribution |
| Sentinel-1 RTC (Copernicus, processed for the Planetary Computer) | CC BY 4.0 | yes, with attribution |
| AlphaEarth Foundations satellite embeddings, annual, Google and Google DeepMind (cloud-optimised copy on Source Cooperative, `tge-labs/aef`): checks the answers, input of the combined model and of the trees for solar parks and forest. "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind." | CC BY 4.0 | yes, with attribution |
| VIIRS night light, monthly composites 2012 to June 2025 (World Bank, Light Every Night, public bucket `globalnightlight`): input of the combined model and of the trees for solar parks and forest | CC BY 4.0. The entry in the AWS registry links to this licence but calls it ODbL, ask the World Bank before selling a product | yes, with attribution |
| Impact Observatory annual land cover 10 m (public bucket `io-10m-annual-lulc`): answers for newly developed and cleared land | CC BY 4.0 | yes, with attribution |
| Global Forest Change v1.13 (Hansen, University of Maryland): helped to choose the windows of the combined model, so that it also sees forest loss that is no construction, and answers for lost forest | CC BY 4.0 | yes, with attribution |
| Global Renewables Watch, solar parks (Microsoft): answers for newly developed land and for solar parks | MIT | yes |
| Global Facility-Level Solar Photovoltaic Inventory (Song and Feng 2026, Zenodo 18794231): a park only counts as an answer if its year agrees with the line above | CC BY 4.0 | yes, with attribution |
| Global drivers of forest loss at 1 km, v1.3 (World Resources Institute and Google DeepMind, Zenodo 19485190): choice of windows with lost forest of every cause | CC BY 4.0 | yes, with attribution |
| IARPA SMART Heavy Construction Dataset (Johns Hopkins University Applied Physics Laboratory, [GitHub](https://github.com/pubgeo/IARPA-SMART), Goldberg et al. 2023, doi 10.1117/12.2663071): outlines of large construction sites with dates: answers for newly developed land in 25 countries, and the test in six others that are never trained on | MIT | yes, with the licence text |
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

## Solar parks and forest loss at a measured place (`static/known/`)

As of 28 December 2026. These maps are used as they are, without any training. What they do not know yet is recognised in the images by `models/solar_and_forest.npz`, see the models above. All sources allow commercial use, most of them with attribution. `worldwide/solar_parks.py` puts the three registers of solar parks together, the forest maps are read for the measured place only and kept in the cache.

| Data | Used for | Licence |
|---|---|---|
| Global Renewables Watch, solar, second quarter of 2024 (Microsoft) | outlines and years of solar parks. 5,684 outlines that come from OpenStreetMap (ODbL) are left out | MIT, text in `static/known/LICENSE-global-renewables-watch.txt` |
| Global Facility-Level Solar Photovoltaic Inventory (Song and Feng 2026, [Zenodo 18794231](https://doi.org/10.5281/zenodo.18794231)) | second opinion on the years | CC BY 4.0 |
| Global Solar Power Tracker, February 2026 (Global Energy Monitor, copy on Source Cooperative, `portolan-mirrors/global-energy-monitor-catalog`) | names, sizes and start years. Rows that come from TransitionZero (CC BY-NC) or wiki-solar (proprietary) are left out | CC BY 4.0 |
| Global Forest Change v1.13 (Hansen, University of Maryland) | where forest was lost and in which year | CC BY 4.0 |
| Global drivers of forest loss at 1 km, v1.3 (World Resources Institute and Google DeepMind, [Zenodo 19485190](https://doi.org/10.5281/zenodo.19485190)) | why it was lost. The points judged by people in the same record only say how often that is right | CC BY 4.0 |
| US Large-Scale Solar Photovoltaic Database 2.0 (USGS and Lawrence Berkeley National Laboratory, [Zenodo 14736300](https://doi.org/10.5281/zenodo.14736300)) | only to test how often the years of the solar parks are right | public domain |

Considered but not used: TZ-SAM of TransitionZero (solar parks every three months, but CC BY-NC), forest alerts for the running year (Global Forest Watch needs a key, NASA OPERA an account).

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

Images of South America at 2 m: CBERS-4A, camera WPM, by INPE (Brazil), from the public bucket `brazil-eosats` ([AWS registry](https://registry.opendata.aws/cbers/)), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), credited on the map. The app moves, colours and sharpens them. Whoever passes on such edited images has to put them under the same licence, so clarify this before selling anything made from them. One model is trained on them, `new_buildings_sharp.npz`, see the table of models.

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

## Site search (`static/locate/`)

As of 24 December 2026. No own model and no training. All sources allow commercial use with attribution. One of them is share-alike, see below the table.

| Data | Used for | Licence |
|---|---|---|
| Kontur Population 2023 (Kontur, via HDX) | people nearby | CC BY |
| Impact Observatory annual land cover 10 m, 2018 to 2025 | settled squares, new building | CC BY 4.0 |
| Harmonized Nighttime Lights (Zenodo 20558766) | light at night | CC BY 4.0 |
| SHIFT floodplains, 90 m (Zenodo 17757266) | flood land | CC BY 4.0 |
| Terrain Tiles (Mapzen/Tilezen, AWS Open Data) | low land near the sea | open data from several providers, each with its own credit line, see [the list](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) |
| ERA5 (Copernicus Climate Change Service/ECMWF, public copy of Google Research) | hot and icy days | CC BY since 2 July 2025, before that the Copernicus licence. Both allow commercial use with credit |
| GEM homogenised earthquake catalogue 2026 (Zenodo 20716759) | quakes | **CC BY-SA 4.0** |
| IBTrACS v04r01 subset (Zenodo 20628854) | tropical storms | CC BY 4.0 |
| GFED5 burned area (Zenodo 7668424) | wildfires | CC BY 4.0 |
| SBTN water layers, with Aqueduct 4.0 of the World Resources Institute (Zenodo 12702261) | water | CC BY 4.0 |
| SatPM2.5 V6.GL.02.02 (Washington University in St. Louis, AWS Open Data) | clean air | CC BY 4.0 |
| GRIP4 road density (Zenodo 6420961) | travel times | CC BY 4.0 |
| Natural Earth | cities, railways, ports, borders | public domain |
| OurAirports | airports | public domain |
| GeoNames, through the package geonamescache (MIT) | names of towns | CC BY 4.0 according to geonames.org. Not looked up again for this list |
| World Bank: GDP per person, price level, Worldwide Governance Indicators | country values | CC BY 4.0 |

**Share-alike:** the earthquake values in `squares.bin.gz` are derived from the GEM catalogue. They are passed on under CC BY-SA 4.0, whatever applies to the rest of this repository. For a product without this condition, take the quakes from another catalogue (USGS ComCat is public domain) and run `worldwide/locate/2_layers.py` for quakes again.

Considered but not used: Aqueduct flood maps (server refuses access), the EU flood maps (server under maintenance), OpenStreetMap (ODbL), the travel time grid Zenodo 11161094 (its values do not read as minutes).
