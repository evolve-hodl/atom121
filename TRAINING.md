# Planned training runs

As of 4 December 2026. The runs take place on Kaggle in the order 1, 2, 5, 3, 4, using the notebooks in `notebooks/`. Kaggle may only be used for non-commercial purposes, so these models are marked as non-commercial. A commercial version needs the same training on other hardware. Durations are estimates for an Apple M4, extrapolated from earlier runs.

| No. | Training | Purpose | Duration |
|---|---|---|---|
| 1 | Finish TerraMind small (86 of 3,000 steps left) | decides which foundation model becomes the core | 10 minutes |
| 2 | Land cover with the new core, trained for longer | replaces the current model, which starts from ImageNet weights. 75.6 % after a short run, the target is above 79.7 % (current model) | 3 to 5 hours |
| 3 | Separate residential and commercial areas | extends this split beyond 2020 | 2 to 4 hours, plus about one night of downloads |
| 4 | New construction with radar as an additional input, without OSCD | currently only 53 % of detections are correct. Also helps in cloudy regions | 1 to 2 nights including data |
| 5 | Buildings and parking lots on 60 cm aerial imagery (US only) | individual buildings and halls | 3 to 6 hours on Kaggle (estimate) |
| 6 | Oil tanks | on hold | open |
| 7 | One worldwide construction model: new building, newly developed land, cleared land (`kaggle_6a`, `kaggle_6b`) | replaces the two current construction models; tested on the worldwide test (`training/world_test*.py`), whose places are reserved in `training/reserved_sites.json` | data finished (3,015 windows). Two short runs done, the long one only follows after another short run with better answers, see below |

### Change to number 7: more kinds of data (approved on 23 December 2026)

Tested without a graphics card, with small models that learn from 928 windows and are measured at 85 places that were checked by eye and lie far from any training place:

- **Check the answers first.** Only 46 % of the pixels that the land cover maps call newly developed really are new. Where the AlphaEarth embeddings saw no change, `developed` and `cleared` become unknown: then 73 % are right, and 87 % of the right pixels stay. `building` is left alone, single houses are too small for this check. Needs `data/training/world_change/evidence.npz` (`training/world_change_evidence.py`, no graphics card).
- **Complete the building answers** (found after the approval, same map, same licence, no change to the runs). Google's building map comes in many files, and every window only read one of them. Read from all files, 1,369 instead of 1,259 windows have building answers, 95 instead of 77 % of their pixels are known, and there are 21 % more pixels with new buildings. The windows stay as they are. Needs `data/training/world_change/buildings.npz` (`training/world_change_buildings.py`, no graphics card).
- **Compare first, then train the better one for longer.** Two short runs with the same windows: without extra inputs, and with `ATOM_EXTRA=light,evidence` (sun position, date, night light of both years, change of the embeddings). They run side by side, one per graphics card, so both together cost the GPU hours of one. In the small models these inputs cut the false alarms from 8.6 to 4.7 per place at the same number of buildings found. `training/world_change_evaluate.py` compares the two runs at the worldwide test. The rule is fixed beforehand: the extra inputs stay only if the F1 for newly developed land rises and the 95 % range of the difference lies above 0. Otherwise the model without them wins.
- **Average three image pairs when the model is applied.** The training windows hold one image per year, and that is enough: three pairs at the end help as much as learning from several images. The places of the worldwide test already hold up to three images per year.
- **Not used:** coordinates (the model would learn places by heart), rain (no gain), matching the brightness of the two images and the old land cover map as an input (both made it worse).

The comparison was optional before and is now part of the plan, otherwise this needed no additional graphics card hours. The judge is the worldwide test, not the validation, because the embeddings also check the validation answers.

### Result of the two short runs, and the next change to number 7 (26 December 2026)

At the 85 places checked by eye that lie far from any training place, all measured in the same way (F1 for newly developed land, the small blur included that `training/world_change_evaluate.py` has now):

| | F1 | Building areas found | False areas per place |
|---|---|---|---|
| Combined model of the app | 0.765 | 90 % | 4.7 |
| Short run without extra inputs | 0.580 | 76 % | 8.3 |
| Short run with `light,evidence` | 0.620 | 85 % | 6.4 |
| ... 600 more steps with the old answers (trial on a processor, 928 windows) | 0.639 | 77 % | 3.6 |
| ... the same 600 steps with answers that two sources agree on | 0.718 | 83 % | 2.9 |
| ... that one and the combined model averaged | 0.763 | 88 % | 3.0 |

- **The extra inputs stay.** Over all 116 places checked by eye the difference is +0.035 [+0.007 to +0.060].
- **More steps with the old answers are not enough.** Checked by eye, the answers of the land cover map only reach F1 0.56 themselves. The large model repeats 67 % of the map's wrong new land (the combined model 48 %), and it never learned solar parks (it finds 1 % of the new ones), which the map does not know, or cleared land, of which there is little.
- **Better answers, then one more short run.** New land counts only where the map and the combined model agree, cleared land and new solar parks count too, everything doubtful stays open (`training/world_change_answers.py`). Against the same steps with the old answers: +0.080 [+0.010 to +0.191], at all 116 places +0.063 [+0.007 to +0.146]. The gain was there after 200 steps and did not grow until step 600, so whether more windows help has to be seen: the run goes on from the short one with `light,evidence`, on 3,015 windows and the 921 of the combined model (`ATOM_ANSWERS=agreed`, `ATOM_START`, 3,000 steps).
- **Rule for the long run, fixed beforehand:** it follows only if that run is, alone, at least as good as the combined model at the 85 places. Otherwise there is no long run for new construction. Whether the model of the short run then helps the app as a second opinion is decided by the mean of both: in the trial it had the same F1 as the combined model alone and a third fewer false areas (difference -1.7 per place [-2.9 to -0.7]).

The 116 places have now been used for several decisions, so all of these numbers are slightly too good. The next larger change needs new places.

### The combined model of the app, trained again (27 December 2026)

The small model that the app uses had a gap of its own. A second test shows it, 412 large construction sites that people outlined in six countries without any training place (IARPA SMART, MIT licence): it found 42 % of them, and only 30 % where the land was built up before. More images per year did not help. The reason was in the training answers. The land cover map only knows "open land becomes built-up land", so everything rebuilt was taught as "nothing new".

- **More windows.** 1,062 windows with outlined sites in 25 other countries (`training/world_change_sites.py`) join the 928.
- **Doubtful land stays open.** 408 areas were checked by eye where the map and the model contradict each other, or where built-up land changed. Of the cases that can be told, the training answer was wrong in 26 to 83 %, depending on the kind. Such land is now left out, `training/combined_training.py` works in two rounds for that. This brings almost all of the gain. Answers corrected by eye on top of it added nothing measurable, so none are used.
- **Outlined sites alone are not enough.** With them and no other change the model found even more of the reserved sites, but F1 at the 116 places fell from 0.72 to 0.69.
- **Rule, fixed before these tests:** more of the reserved sites at the same number of false areas, with the whole 95 % range above 0. F1 at the 116 places at most 0.01 lower. At most one more false area per place.

| | Before | Now |
|---|---|---|
| Reserved sites found, thresholds as in the app | 42 % | 49 % (+7 points [+4 to +10]) |
| ... at the same number of false areas as before | 42 % | 52 % (+10 points [+6 to +14]) |
| ... on land that was built up before, thresholds as in the app | 30 % | 38 % |
| 116 places checked by eye: F1 for newly developed land | 0.714 | 0.709 (-0.005 [-0.030 to +0.017]) |
| ... false areas per place | 4.2 | 3.6 |
| ... running year: F1, false areas per place | 0.695, 4.9 | 0.703, 4.2 |
| ... Sentinel-2 images only: F1, false areas per place | 0.635, 10.5 | 0.689, 7.1 |

- **A fresh check.** In the reserved countries, 127 marked areas outside the outlines were judged by eye without knowing which model marked them. Of those that only the new model marks (296 areas in 280 windows), 33 of 34 clear cases were really new, another 20 could not be told.
- **Honest limits.** Seven candidates were measured at both tests on the way, so the numbers are slightly too good. The gain at the reserved sites is far larger than that effect, and the recipe was built twice from scratch with the same result. Sites under one hectare (31 %) and Nigeria (16 %) stay weak.
- The numbers of number 7 above belong to the combined model before this training. The rule for the long run keeps its limit of 0.765.

Number 2 is the basis for 3 and 4. Only data that permits commercial use is planned for these runs, see [DATA_SOURCES.md](DATA_SOURCES.md).
