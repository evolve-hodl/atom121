# atom121

A map-based analysis tool for satellite imagery. It starts with the whole world in numbers: where land is built on, where nights get brighter or darker, where forest is lost, where farmland moves, for every country and region. From there it leads down to single places, where you can compare images and measure what changed. It runs locally in the browser and uses only free data sources, most of them without an account.

The app shows measurements and states how reliable they are. Interpretations are kept separate and labelled as hypotheses: each one shows the measurement, possible explanations, what speaks against them and how often similar patterns came true in the past. Where a pattern did not beat guessing, the app says so and draws no conclusion from it. It gives no price forecasts and no buy or sell advice.

## Getting started

Requires macOS and Python 3.12 (Homebrew).

```bash
git clone https://github.com/evolve-hodl/atom121.git
cd atom121
./start.command
```

The script creates the Python environment on first launch and opens http://localhost:8522.

**Not included in this repository:** the trained model weights (`models/*.pt`, `models/*.ts` and `models/*.npz`, about 120 MB) and the `data/` folder (cache and training data). Without the weights the app still runs, but falls back to simple spectral rules that are much less accurate. The scripts in `training/` show how the models were trained.

## Pages

| Page | What it does |
|---|---|
| Start | A globe with every find of the worldwide scan, one place before and after, and four numbers for the whole world |
| World | The global total, what stands out, and a map of all countries and regions coloured by change. Each country and region has its own page with yearly numbers, uncertainty, possible explanations and the exact places behind the numbers |
| Discover | Where something unusual is happening, for everybody who does not know where to look. 4,620 finds from a scan of all land, the most unusual first, with filters by kind, place and time. Each find says why it stands out, shows the images from before and after and how certain it is |
| Places | The places observed in detail, largest change first. A finding opens with a headline, the measurement behind it, what it could mean, what speaks against that and what to check next. The map shows the place before and after |
| Site search | Which place fits what you need: a home, a business (shop, logistics, factory, data centre) or an investment. 19 criteria, weights and limits you set yourself, a ranking of places and regions with what speaks for and against each, and whether the order survives slightly different weights |
| Any place | Search or click the map: swipe between images, measure what changed between two years, with the names of new solar parks and the forest lost in every year, find new buildings (USA) or save the location |
| Countries | Every country in one table, sorted the way you need it |
| Compare | All observed places on the same scale: building activity at 25 miner and AI campuses against their stated dates, land built on at 20 places, shipping routes and imports, crop regions |
| Reliability | How often the measurements and the hypotheses were right |
| How it works | From the raw yearly maps to a find, and the sources behind it |

Colour always means change: magenta for more, blue for less, compared with the reference named next to the number. Grey means that the measurement cannot tell, for example ship signals in the Gulf, the Red Sea and the Black Sea, where many ships sail without one. Counts from other sources are kept with their dates in `config/shipping_context.yaml`. Hypotheses come from fixed rules and are labelled as such.

### Before and after images

- **Satellite, up to date**: Sentinel-2 mosaics at 10 m, one per year since 2017 plus the last three months. Shows current construction sites.
- **Aerial, sharp but older**: Esri Wayback. The year is the release of the map, not the capture date.
- **US aerial, exact dates**: NAIP at 0.3 to 1 m.
- **South America, sharp**: CBERS-4A at 2 m with exact dates, chosen by itself where it exists. Large cities in Brazil, Buenos Aires and La Paz have images since 2020, most other places since 2025. Bogotá, Medellín, Quito and Caracas have none yet. Years before the first one are filled with Sentinel-2 (10 m). The scenes lie up to 60 m off, so the server lays each one over a Sentinel-2 image, black and white and colours separately (`atom/sources/cbers.py`). Finding them takes around ten seconds the first time, then they are kept.

In South America, "Compare two years yourself" also has a layer **New buildings (2 m)**. It looks for single buildings, using the usual Sentinel-2 data and one CBERS-4A image of the last year or the one after (`atom/sharp.py`). It changes no other number. It only appears up to 5 x 5 km, where a clear image exists and the private file `models/new_buildings_sharp.npz` is there. In 13 cities, each judged by trees that never saw it, it finds 76% of new areas of 500 to 2,000 m² and 21% of smaller ones, while half of the marked land is new in Google's building map. Without the sharp image it is 68% and 15%. In a blind check by eye of patches that only one of the two marked, 16 of 22 clear ones were really new with the sharp image and 6 of 25 without. The 13 cities are 12 in Brazil and Buenos Aires, other countries are not tested.

Everywhere from 2017 on, "Compare two years yourself" can **also look for single new buildings** (tick the box, up to 6 x 6 km). The layer **New buildings (map)** joins what Sentinel-2 can see over time with today's free building map (Overture Maps), which knows where a building stands but not since when (`atom/single_buildings.py`, `atom/sources/building_map.py`). For this it averages up to six clear images of half a year before and after, so it takes longer. It changes no other number and needs the private file `models/single_buildings.npz`.

Tested in nine countries where nothing was ever trained: 70% of the land it marks is new according to Google's building map (59% in windows chosen at random), and it finds 54% of new areas of 500 to 2,000 m² and 12% of smaller ones. If the threshold is set so that half of the marked land is right, it finds 76% and 25%, without the map 55% and 14%, and the main model, which was made for larger changes, 7% and 1% (measured with up to twelve images, with six the layer is about as good). In New Zealand, against laser scans, 54% of the marked land is right, and it finds 68% and 46%. Limits: buildings of the last year or two are often missing in the map and are found about as rarely as without it, dense settlements of very small houses are often missed, and Europe and North America are not tested. The first measurement at a new release of the map also looks up what its files cover, about 8 MB.

### All buildings of a year

"See all buildings" shows every building of a year on pixels of 2.5 m, up to 6 x 6 km (`atom/all_buildings.py`). Everything else in the app says what changed, this says what stands there. It changes no other number.

- **Google's yearly map**, Open Buildings 2.5D Temporal, 2016 to 2023, wherever it exists: Africa, South and Southeast Asia, Latin America. Two years that are at least three years apart can be compared.
- **A network of our own** everywhere else, from 2019 on. It sees the average of up to 24 clear Sentinel-2 images of half a year and needs the private file `models/all_buildings.pt`. It learned from Google's map, USA Structures and the Japanese PLATEAU city models at 383 places. It was never tested for what is new, so it shows one year only.

| Test at 30 places fixed before any training, against outlines drawn by people or from official registers | Google's map (15 places) | Our network (15 places in 7 countries it never saw) |
|---|---|---|
| Marked area that is a building | 68 % | 59 % |
| Buildings of 50 to 200 m² found | 75 % | 58 % |
| Buildings over 600 m² found | 93 % | 77 % |

Where Google's map exists, our network finds only 43 % of the small buildings, so it is not used there. The thresholds were chosen at the same places, so the numbers are a little too good. Between two of Google's maps, buildings also vanish: 12 to 25 m² for every 100 m² that appear. Real buildings rarely do, so at least that much of the new area is scatter. For a distance of two years it can be 45 m², which is why the app asks for three.

### Solar parks and lost forest

The models say where something new was built, not what it is, and they do not look for lost forest. "Compare two years yourself" therefore also asks finished maps made by others (`atom/known.py`), without any training:

- **Solar parks** come from three registers laid over each other: two scans of satellite images and reports collected by people. They often disagree by a year. A park counts as new if at least two of them date it to the period and none says that it is older. Otherwise it is only named where the models marked something new inside it, and never if at least two say that it is older. Outlines end in mid-2024 and are not always complete, also because those taken from OpenStreetMap are left out for their licence. Newer parks are known from the reports only, until February 2026, with a point and a size in megawatts. Where the models marked new land there and its size fits, it gets the name of the park. Otherwise the park is listed without an area.
- **Forest loss** comes from Global Forest Change, year by year since 2001, with the most frequent causes. A felled plantation counts as well, even if it grows again. The causes are known for whole squares of 1 km only, so a single patch can have another one.

| Test | Result |
|---|---|
| Parks that count as new, 2018 to 2023, images compared at places worldwide | 34 of 37 clear ones were really new, 2 more were unclear |
| The same against the official register of the USA | 94 % were really new, 86 % of the new ones in our outlines were found before the models are asked. For periods of three years 87 to 93 % and 71 to 78 % |
| New land that got its name from a report alone, 2018 to 2026, images compared at 30 random entries worldwide | All 13 clear patches were solar parks, 1 more was unclear. 13 of the 30 entries led to a name |
| Areas that count as lost forest, 2019 to 2023, images compared | 32 of 39 clear ones were really lost, 12 more were unclear |
| Causes of forest loss at 3,574 points judged by people | 75 % right. Wildfire 88 %, shifting cultivation 61 % |

**What these maps do not know yet.** They end: the outlines of solar parks in mid-2024, the forest map with 2025. What came after that only shows in the images. So small decision trees of our own answer two more questions about the same image pairs that new construction is judged by (`atom/kinds.py`). They need no graphics card and were trained on open data that permits commercial use.

- **Is it a solar park?** New land that touches a known park and looks like one is added to it. If the period ends after 2024, there are no outlines of the newest parks. Then a field that no register knows is called a solar park as well if the images alone, without the yearly summary, show at least 3 hectares of it, or if another park lies within 2 km. All others are only mentioned in the text, because many of them are something else, such as halls with dark roofs, dark fields or bare slopes. Fields that lie up to 300 m apart count as one park.
- **Is the forest gone?** Only asked where the forest map still saw trees, and only for the time after its last year. Images with clouds that the usual filter missed have no say, and the text says how much of the forest was hidden. Images from the same time of the year have to agree, because trees that are still bare look felled.

| Test at places worldwide that the trees had never seen, 2018 against 2023 | Goal | Result |
|---|---|---|
| New solar parks found, 102 parks | 75 % | 81 %, in a year that has not ended yet 68 %. The models for new construction alone marked 58 %, without saying what it is |
| Areas called a solar park that are one, images of 87 areas compared | 80 % | 86 % |
| Forest lost in the last year found, 307 areas that the trees did not know | 50 % | 68 % |
| Forest marked as lost by mistake, 52 places of 6.6 km² where nothing was lost | 2 ha per place | 0.13 ha |

- **The goals were fixed before the training**, and the places of the test were used once, at the end. All lie at least 30 km from those of the training. The images were compared without knowing which areas had been called a solar park.
- **Some rules changed on the way.** After a first round, at places of the training only: each question got trees of its own for the running year, an area needs a sure core and then counts as a whole, areas that no register knows were judged by eye because the registers miss some parks, and cloudy images have no say about forest. Three rules came after the test, chosen at places of the training again:
  - Images from the same time of the year have to agree on lost forest. Bare trees in Alabama had counted as 69 hectares of it, now 8 are left. With this rule 67 % instead of 68 % of the losses in the test are found.
  - Which field may be called a solar park. The first version always asked for an older park within 2 km, but only about one in ten of the parks since 2025 has one. This does not touch the table above.
  - Where the images nearly rule out a solar park, the yearly summary cannot add one. Around a park in the desert of Utah it had marked 497 hectares, now 199 are left. At the places of the training this takes away 15 % of the marked land outside of every known park, and 1 % of that inside. It was made after the check below had shown the problem, and it only applies to periods that end after 2024 as well.
- **Marked losses are mostly real.** The trees did not know the map after 2021. It confirms 86 % of the 1,452 hectares that they marked at the places of the test. In six managed forests in the USA, 2023 to 2026, about 90 % of the 71 hectares that were marked are real clearings (images compared, here with the marks in view). In 16 protected or calm forests nothing was marked.
- Periods of one or two years were not tested. The trees learned from 3,011 windows of 2018 and 2023 (`training/kinds_training.py`).

The registers know most parks of that test. The trees are made for the time after that, so there was a second check, 2023 against 2026, with the reports hidden from the app:

| New solar parks that no register knows, 2023 against 2026 | Result |
|---|---|
| 48 random parks worldwide that a report calls running since 2025, 41 of them can be seen in the images | 38 got the name from the images alone, 40 with the reports |
| All areas that were called a solar park, images compared without knowing which ones | 77 of 82 are one. With the last rule above, which was made afterwards, 78 of 80 |
| Areas that were only mentioned | 6 of 9 are one |
| 119 random places that were chosen for other reasons | Two areas got the name, both are solar parks. Three others were only mentioned, all of them roofs |

- **What still goes wrong.** All five wrong areas were bare or dry ground near a real park. The last rule was made after that, two small ones of 2 and 7 hectares are left. Around such parks the area still comes out too large: 199 hectares in Utah, where the panels and the ways between them cover about 130, and 26 instead of about 13 in Colorado. Of the three visible parks without a name one was not recognised at all. The images alone did not show one of 35 hectares, and only 2.8 hectares of another one.
- **Up to 2024 our own trees give no field that name on their own**, they only mention it. Of the areas that no register knows only about half are a solar park.

The images were compared by an AI model, not by people on the ground, in all tables. The reports behind the names draw on the same US data as the official register. Without them the numbers for the USA are 93 % and 77 %. `worldwide/known_check.py` computes the first table again.

The Layers menu adds ports, shipping routes, sea trade by country, radar (Sentinel-1), surface heat (Landsat), lights at night, air pollution and sea temperature. Tiles are loaded on demand for the visible area only.

## The world view

Nobody has to know where to look. The numbers come from complete world maps, places are only the evidence at the end.

| Theme | Source | Years |
|---|---|---|
| Built-up land, farmland | Impact Observatory land cover, Sentinel-2, 10 m | every year, 2018 to 2025 |
| Light at night | Harmonized Nighttime Lights, VIIRS, about 1 km | every year, 2014 to 2025, growth from 2018 |
| Forest loss | Global Forest Change, Landsat, 30 m | every year, 2001 to 2025 |
| Longer view | GLAD GLCLUC, Landsat, 30 m | 2000 to 2020, every five years |
| Second opinion | emissions from making cement, by country | 2000 to 2025 |

- **Jumps in the source are not growth.** The land cover map rises between 2021 and 2022 in most countries at once. Growth is therefore measured inside 2018 to 2021 and inside 2022 to 2025, never across. 2017 is left out because its files were reduced in a different way.
- **Grey means “cannot tell”.** A country or region gets a colour only if its change is clearly larger than its own scatter from year to year, corrected for the number of regions tested.
- **Against own trend** compares the pace of 2022 to 2025 with 2018 to 2021, minus the shift that all countries share. For forest it compares 2023 to 2025 with the average of 2015 to 2022.
- **Light at night drifts.** In some years most countries get brighter at once, which is the sensor. The shared movement is taken out of the scatter, and the range of every country is widened by what may remain in the trend. North of 60 degrees nothing is reported because of aurora and snow. Growth of light ranks countries only partly like economic growth (rank correlation 0.50, World Bank, 2018 to 2024). The growth of earlier years does better (about 0.7), and a test on past years found no head start over official figures. It is shown as visible change, not as an economic signal.
- **What is still missing:** industry as a theme of its own (the server of the EU building data was down), and a check of the world total against images. `worldwide/check_sample.csv` holds a random sample of 400 squares for this. The places in `config/` and the visual test set were picked by hand and cannot answer that question.

The finished numbers are in `static/world/`. The scripts in `worldwide/` compute them again from the sources (files 1 to 4, about 380 GB are streamed, a few GB of memory, no graphics card, needs scipy, shapely, pyproj, tifffile, imagecodecs and mapshaper).

## The finds: a scan of all land

The page Discover answers the question that comes before all others: where should I look? It needs no list of places. Every step below ran over the whole land surface, without a graphics card and without training.

1. **Scan.** The yearly 10 m land cover maps of 2018 to 2025 are read for all land, every fourth pixel in both directions, 139.5 million km² in total. A change counts only if it lasted: the new class has to stay until 2025, with at most one year out of line. That leaves about 760,000 changed areas, 106,564 of them large enough to matter.
2. **How unusual?** Every square of 5 km is compared with all squares in the same part of the world that looked alike in 2018 (same main cover, same density of buildings). A growing town next to a city is normal, the same growth in empty land is not.
3. **Second opinion.** The 16,639 most unusual areas were checked in a dataset that knows nothing of the first one: yearly satellite embeddings by Google. The marked land has to have changed clearly more there than the land around it.
4. **Names and kinds.** A register of solar parks made from satellite images and registers of power plants, mines, steel, cement and chemical works give the kind and the name where they have an entry. 114 finds carry a name and a sentence from a source that was read and is linked.
5. **Look.** An AI model compared the images from before and after for 1,597 areas one by one. 360 of them were thrown out: river beds and salt lakes that only shift, unclear images, errors of the maps. The page of a find says whether it was looked at.
6. **Order.** Half of the score is the size within the kind, the rest is how rare such a change is among alike squares and whether it speeds up. Less certain finds move down. The first pages mix kinds and countries on purpose.

| Test | Result |
|---|---|
| Finds drawn at random, images compared | **197 of 215 show a real, lasting change (92 %)**, 191 of them have the right kind. 8 more show it only on part of the marked land, 10 are wrong or unclear |
| 82 known projects and events, written down before the result was looked at | **53 are in the list.** 69 left a trace in the maps. The scan was widened once because of this test, before that 42 were found, so the number is slightly flattering |

- **The images were judged by an AI model**, not by people on the ground, and at 10 m. It can be wrong.
- **A place that is not in the list can still have changed.** Missing are for example Tesla's plant near Berlin, the airport of Navi Mumbai and the solar park at Khavda: too small, too ordinary for the surroundings, or mapped as something else.
- **War damage is hardly visible**, because the maps still count rubble as built-up land.
- **The maps have no class for tree plantations or greenhouses** and count many of them as farmland. Where the images showed it, the find is named accordingly. Among finds nobody has looked at, some can still have the wrong word.
- **The last year is not confirmed yet.** Finds that rest on 2025 alone are marked as less certain.
- **The sizes are what the map marks**, not surveyed areas.
- The explanations are general possibilities for each kind and have not been tested. Nothing is said about prices.

The results are in `static/discover/` (`finds.json`, the marked pixels in `marks.zip`, the image pairs in `pictures/`). The scripts in `worldwide/discover/` compute them again (steps, tools and the lists made by hand: [worldwide/discover/README.md](worldwide/discover/README.md)).

## Site search: the right place for a purpose

Compares the 362,015 settled squares of 0.1 degree (11 km from north to south), home to about 95 % of all people. No model and no training, only open maps and plain arithmetic.

1. **Limits first.** A place that breaks a limit is out, no matter how good the rest is. A place where the value is unknown is out as well.
2. **Points.** Every value becomes 0 to 100 points along a fixed curve, for example 30 minutes to a motorway. The curves are in `worldwide/locate/criteria.json` and are judgement, not measurement.
3. **Weights.** The score is the average of the points, weighted by how much each one matters to you. Unknown values are left out of the average and named on the page.
4. **Regions, then places.** A region counts by its ten best squares. Places in the list are at least 60 km apart worldwide and closer together within one country.
5. **Is it a close call?** Every weight is shifted at random by up to a third, 200 times. The page says how many of the first ten stay among the first ten.

| Group | Criteria |
|---|---|
| Development | people nearby, new building, light at night |
| Nature and risk | flood land, hot days, icy days, quakes, tropical storms, wildfires, water, clean air |
| Location | minutes to a large city, highway, railway, port, airport |
| Country | purchasing power, price level, rule of law |

What it cannot do:

- It knows nothing about rents, land prices, taxes, schools, doctors, jobs or competitors. Prices, purchasing power and law are the same for a whole country.
- A square says something about a town, not about a street or a plot. Flood land ignores dykes.
- Travel times are estimated from the best kind of road in each square of about 9 km, without borders, traffic or slopes, so they are too short in mountains. They have not been checked against an independent source.
- Growth of light at night is known for 62 % of the squares only.
- There is no test yet of whether highly ranked places did better later. The ranking says what fits the chosen criteria, not what will gain in value.

## How accurate is it?

Measured on locations the models had never seen:

| Model | Result |
|---|---|
| Land cover, Sentinel-2 (10 m, from 2017) | 80 % of pixels correct. Built-up: 85 % precision, 92 % recall |
| Land cover, Landsat (30 m, older years) | 76 % of pixels correct |
| Buildings on NAIP aerial images (1 m, USA) | 89 % of pixels correct in Delaware. Buildings: 77 % precision, 89 % recall (F1 0.83). Bare soil is weak (F1 0.17) |
| Residential vs commercial zones, Sentinel-2 | Where buildings stand, 87 % of pixels get the right use. Commercial: 48 % precision, 35 % recall (Spain, Southeast Asia). Commercial area follows the EU value for 2020 at the 20 test locations (correlation 0.80) |
| New roofs (trial), Sentinel-2, outside Europe and the US | 56 % precision, 41 % recall in countries it never saw (59 % and 48 % with radar, which the app does not use yet). Misses large bright halls, so it is only a second layer |
| New construction from several kinds of data (from 2017) | 80 % precision, 64 % recall at 116 places worldwide, see below |
| New solar parks and forest loss that finished maps do not know yet (from 2017) | 81 % of 102 new parks and 68 % of 307 fresh forest losses found worldwide, 86 % of the areas called a solar park are one, [see above](#solar-parks-and-lost-forest) |
| New construction, images only (used where the one above has no data) | 53 % precision, 56 % recall in 9 test cities, 53 % and 40 % at the 116 places |

### New construction from several kinds of data

One satellite image can mislead: low sun, a dry month or wet ground look like change. `atom/combined.py` therefore looks at four things at once: up to three image pairs of the same season with two infrared bands, the position of the sun, light at night in both years, and how far the yearly AlphaEarth embeddings moved, which sum up all optical, thermal and radar images of a year. Coordinates are left out on purpose, the model would learn places by heart. It is a set of small decision trees, needs no graphics card and was trained on open data that permits commercial use.

Measured at 85 places worldwide that lie far from the training places of all models (2018 against 2023, 6.6 km² each), and with three independent sources of other kinds:

| | False patches per place | New building areas found | Marked land that is really new | New land found | False patches: USA | Netherlands | Africa, Asia, Latin America |
|---|---|---|---|---|---|---|---|
| All data | 4.3 | 94 % | 80 % | 70 % | 1.7 | 1.0 | 0.8 |
| ... with the second judge below | 3.1 | 92 % | 78 % | 73 % | 2.5 | 1.3 | 0.6 |
| Running year, the last embeddings are a year old | 4.5 | 94 % | 79 % | 70 % | 2.6 | 1.8 | 1.1 |
| ... with the second judge below | 3.2 | 93 % | 79 % | 71 % | 2.7 | 1.2 | 0.8 |
| Sentinel-2 images only | 7.4 | 95 % | 80 % | 67 % | 3.7 | 9.3 | 2.4 |
| Older model | 10.6 | 86 % | 54 % | 41 % | 24.8 | 3.4 | 3.2 |

- **The right answers were drawn by an AI model** on satellite images, with coarse outlines, not by people on the ground. Which data to combine and which training to use was decided at the same places, so the numbers may be slightly flattering.
- **Large construction sites are a second test**, outlined by people, in six countries that no model ever learned from (412 sites in Thailand, Colombia, Ecuador, Peru, Nigeria and Bolivia). The model finds 49 % of them: 76 % on open land, 38 % where the land was built up before, 31 % of those under one hectare. Until December 2026 it was 42 %, because rebuilt land was missing in its training ([TRAINING.md](TRAINING.md)).
- **Single houses are mostly too small.** Building registers count each of them, and there it finds only 12 % (Netherlands) and 2 % (Africa, Asia and Latin America) of all new building areas. The trial layer for new roofs is a little better at that.
- **The running year is less certain**, because its embeddings come out after the year has ended. Those of the year before are used, and what was built since has to show clearly in the images.
- **A second judge can join.** The worldwide network of [TRAINING.md](TRAINING.md) sees shapes and finds most of the rebuilt land that the trees miss. If its two files are in `models/` and fit the trees, both judge and the mean counts (`atom/construction_network.py`), but only in those cases where that was measured to be better. Together they find 60 % of the large construction sites, 52 % where the land was built up before, with fewer false patches (table above). A place takes a few seconds longer. The network is trained on Kaggle, so its results are for non-commercial use only.
- The older model still steps in for single months and where clear images of the same season are missing. There, an area counts only if the embeddings moved as well (`atom/second_opinion.py`), the rest is shown as “looks new, not confirmed”.

### Do the interpretation rules hold up?

The rules in `atom/interpretation.py` were fixed first and then checked against 1,598 US counties. A hit means that prices or rents moved in the predicted direction relative to the county's own state. Guessing scores 50 %.

| Rule | Cases | House prices 2018 to 2025 | Rents 2021 to 2024 |
|---|---|---|---|
| Commercial space grows faster than housing, so prices rise | 152 | 53 % (± 8) | 38 % (± 8) |
| Population grows faster than housing, so prices rise | 32 | 50 % (± 17) | 72 % (± 16) |
| Housing and commercial space both grow, so prices rise | 747 | 51 % (± 4) | 53 % (± 4) |
| Population shrinks, so prices lag | 259 | 56 % (± 6) | 63 % (± 6) |

Most rules are no better than guessing, and the first one was mostly wrong for rents. The app shows these results next to every hypothesis.

## Miner sites

`config/mining_sites.yaml` lists 25 campuses of listed Bitcoin miners (Riot, IREN, TeraWulf, Galaxy, Applied Digital, Hut 8, Core Scientific, Cipher, MARA, Bitfarms, Bitdeer, CleanSpark, HIVE), with stated capacity and dated milestones from press releases and filings, each with a link. 21 of the 25 coordinates were checked on recent Sentinel-2 imagery (halls, substation or construction inside the box). The other 4 are marked `verified: false` and the page warns about them.

`atom/mining_monitor.py` builds a monthly series per site, with no training involved:

- **Radar** (Sentinel-1, from 2019): area brighter than -5 dB inside the box, a proxy for new metal halls. One image per month from a fixed orbit, read at 20 m.
- **Built-up or bare area** (Sentinel-2, from 2023): clearest image of the month, existing land cover model. Read at 20 m to save bandwidth.
- **Heat** (Landsat 8/9, from 2019): site mean minus a ring 1 to 3 km outside, per scene.

A rolling median gives the trend, and the usual month-to-month noise is a robust standard deviation around it. “Visible construction” means growth of at least 2x that noise over 12 months. The page shows the series with the milestones and a hypothesis per open target, labelled as such, with the backtest result next to it.

Both tests are in `atom/mining_tests.py`, with results in `models/mining_heat_test.json` and `models/mining_backtest.json`:

| Test | Result |
|---|---|
| Heat: does Landsat show farms switching off? Riot Rockdale in August 2023 (Riot reported cutting power by more than 95 % at peak) against all other summer scenes 2021 to 2026, plus Riot Corsicana, IREN Childress and MARA Garden City | **No.** Rockdale's 4 clear August 2023 scenes were 0.8 °C cooler relative to surroundings than the other 48 summer scenes, but that is within the usual spread (p = 0.21). Corsicana was warmer than its surroundings before the farm existed, too. Three of the four farms are on average *cooler* than their surroundings at the 10:30 overpass. Curtailment mostly happens in the afternoon peak, and sun-heated roofs dominate the 100 m thermal pixels |
| Backtest: using only imagery from before each company announcement, would the rule have called 11 stated schedules (8 met, 3 late) correctly? | **9 of 11 correct** (82 %, 90 % interval 57 to 94 %). Always saying “on track” scores 8 of 11 (73 %), so the difference can be chance (p = 0.39). It caught 1 of the 3 delays (Bitdeer Tydal). It missed IREN Horizon 1 and Cipher Barber Lake, where heavy construction was visible although the dates slipped |

In short: the series show clearly when a campus is being built (for example IREN Sweetwater from early 2025), but visible construction says little about whether a stated date will hold. The schedule hypothesis is therefore a description of what is visible, not a forecast. Sentinel-1 cannot see fit-out work inside finished halls, which is where several delays happened.

Refresh all sites without the user interface (takes hours on a slow connection, can be stopped and resumed):

```bash
.venv/bin/python -m atom.mining_monitor
.venv/bin/python -m atom.mining_tests
```

## Known limitations

- One image per year in the long-term series. Seasons, drought and snow can look like change.
- New single houses are mostly missed, whole new quarters of very small houses sometimes too.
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
server.py               local web server and API (Starlette, reachable from this computer only)
web/                    the interface: plain HTML, CSS and JavaScript modules, no build step
atom/world_view.py      the world, countries and regions: what stands out and what it could mean
atom/discover.py        the finds of the worldwide scan: why each one stands out, how certain it is, what it could mean
atom/findings.py        turns all measurements into ranked findings with hypotheses and next checks
atom/point.py           computes change at any point
atom/buildings.py       buildings and new buildings on US aerial images (NAIP)
atom/model.py           applies the trained models
atom/combined.py        new construction from images, sun, light at night and yearly embeddings at once
atom/construction_network.py  the worldwide network as a second judge next to it, if it is there
atom/known.py           what finished maps know about a place: new solar parks with their names, forest loss by year and cause
atom/kinds.py           recognises new solar parks and lost forest in the images, for the time after these maps end
atom/second_opinion.py  whether a place changed at all, from the yearly AlphaEarth embeddings
atom/development.py     collects all time series for a location and tests whether a change stands out from the noise
atom/interpretation.py  fixed rules that turn measurements into hypotheses, with their track record
tests/                  checks for the rules and texts: python -m pytest tests
atom/mining_monitor.py  monthly radar, built-up and heat series for miner campuses, compared with stated milestones
atom/mining_tests.py    heat test and schedule backtest for the miner sites (no training)
atom/sources/           data sources (satellites, radar, night lights, buildings, statistics, shipping, climate)
atom/analysis/          change detection and tables
config/                 locations and location types
notebooks/              notebooks that run the training on Kaggle
worldwide/              computes the world numbers from complete world maps, and the random check sample
worldwide/solar_parks.py  lays three registers of solar parks over each other (output in static/known/), checked by worldwide/known_check.py
worldwide/discover/     scans all land for unusual changes and builds the list for the page Discover
worldwide/locate/       turns open maps into the criteria of the site search (output in static/locate/)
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
