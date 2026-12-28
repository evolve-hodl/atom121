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
| 7 | One worldwide construction model: new building, newly developed land, cleared land (`kaggle_6a`, `kaggle_6b`) | replaces the two current construction models; tested on the worldwide test (`training/world_test*.py`), whose places are reserved in `training/reserved_sites.json` | data finished (3,015 windows). Three short runs done. The network of the last one judges in the app next to the combined model, the long run is off for now, see below |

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
- **When the long run follows** is decided by two tests, see the section on the network and the trees below. In the trial the mean of both had the same F1 as the combined model alone and a third fewer false areas (difference -1.7 per place [-2.9 to -0.7]).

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
- The numbers of number 7 above belong to the combined model before this training.

### The network at the reserved sites, and both models together (27 December 2026)

The worldwide network (number 7) had only been measured at the 116 places. The reserved construction sites show what it is good for. All models at the same number of false areas, 3.5 per place:

| | Reserved sites found | ... on land built up before | F1 at the 116 places |
|---|---|---|---|
| Combined model before | 39 % | 26 % | 0.714 |
| Combined model trained again (the trees) | 49 % | 38 % | 0.709 |
| Network, short run without extra inputs | 53 % | 43 % | 0.588 |
| Network, short run with `light,evidence` | 69 % | 62 % | 0.628 |
| ... with "developed" from the trial with better answers | 70 % | 63 % | 0.690 |
| ... that one and the trees together | 67 % | | 0.729 |

- **The extra inputs stay, confirmed at a second test:** +16 points [+12 to +20] at the reserved sites.
- **The output "building" finds the sites,** "developed" does not. It learned from maps of buildings, which know rebuilt land. It must keep learning from them: 600 steps without building answers cost it 7 points.
- **Every output needs a threshold of its own.** With a common one the network marked twice as many false areas, so the tables above underrate it.
- **A blind check by eye** in the reserved countries: of the areas that only the network marks and not the trees, 41 of 50 clear cases were really new, another 10 could not be told.
- **Outlined sites do not help the network.** With them it found as many of the reserved sites as without (-0.5 points [-2.1 to +1.2]) once the output "building" kept learning. They stay with the trees.
- **Both together are better than either** (`atom/construction_network.py`): each verdict is put on a scale where its own threshold is 0.5, and the mean counts. Against the trees alone: +0.021 F1 [-0.020 to +0.084], 3.1 instead of 3.6 false areas per place, all thresholds chosen at other places. This holds for the trial with better answers. With the network of the finished short run F1 falls (0.696), so the next short run decides (result below).
- **It only has a say where it helps.** Complete years, the running year and places without the yearly embeddings are measured one by one. Without the embeddings the network of the finished short run would add 2.4 false areas per place. In such a case the trees judge alone there.

Two rules, fixed before that run was measured:

- **The long run** (12,000 steps) follows only if the network of that run is good enough alone, each output with its own threshold: F1 at the 116 places at most 0.01 below the combined model, the 95 % range of the difference not entirely below 0, and more of the reserved sites than the combined model at the same number of false areas, the whole range above 0. The older limit of 0.765 at the 85 places is dropped, it did not measure rebuilt land at all.
- **The app** gets the network only if both together find more of the reserved sites at the same number of false areas (whole range above 0), with F1 at the 116 places at most 0.01 lower and at most one more false area per place.

### The next short run, and the network joins the app (28 December 2026)

The network learned 3,000 more steps on a Kaggle T4 (0.39 s per step), from the short run with `light,evidence` on, with the answers that two sources agree on, in 3,907 windows. All thresholds were chosen at other places than those they are judged at:

| | F1 at the 116 places | False areas per place | Reserved sites found, thresholds as in the app | ... at 3.5 false areas per place | ... at 3.5, on land built up before |
|---|---|---|---|---|---|
| Combined model before | 0.714 | 4.2 | 42 % | 39 % | 26 % |
| Combined model trained again (the trees) | 0.709 | 3.6 | 49 % | 49 % | 38 % |
| Network alone | 0.698 | 3.2 | | 68 % | 61 % |
| Both together | 0.721 | 2.8 | 60 % | 66 % | 59 % |

- **The app gets the network.** At the same number of false areas both together find 17.5 points more of the reserved sites than the trees [+13.4 to +21.9]. F1 +0.012 [-0.017 to +0.054], 0.8 fewer false areas per place [-1.7 to -0.2]. In the running year F1 is 0.710 instead of 0.703, with 3.1 instead of 4.2 false areas. Without the yearly embeddings the network would add 2.9 false areas per place, so the trees judge alone there.
- **No long run for now.** The network alone stays 0.011 below the trees, 0.010 were allowed. The other half of the rule is met (+18.9 points [+14.4 to +23.3]). That is close, but more steps do not look like the way forward either: after 600 steps on 921 windows the trial had already reached 0.690 and 70 %. Five times the steps on four times the windows changed neither much, and the validation stood still from step 2,500 on.
- **A fresh check by eye.** In the 280 windows of the reserved countries, outside the outlines, the trees alone and both together contradict each other in 262 areas. 92 of them were judged without knowing who marked them. What only both together mark was right in 37 of 43 clear cases (another 5 could not be told), what only the trees mark in 18 of 30 (another 14).
- **Three independent sources** (305 places), false areas per place of the trees alone and of both together. Complete years: USA 1.7 and 2.5, Netherlands 1.0 and 1.3, Africa, Asia and Latin America 0.8 and 0.6. Running year: 2.6 and 2.7, 1.8 and 1.2, 1.1 and 0.8. The official map of the USA only knows open land that becomes built-up land. Of the areas that it calls false and only both together mark, 27 of 32 clear cases are really new by eye. In the Netherlands the loss in complete years is real, there 16 of 24 are not new, most of them fields.
- **Still weak:** Nigeria (28 %), Peru (29 %) and sites under one hectare (42 %).
- **The output `cleared` is 0 on purpose.** With these answers cleared land counts as newly developed, and `cleared` has no answers of its own any more.
- Several networks and seven versions of the trees have been measured at the reserved sites by now, so these numbers are slightly too good as well. The gain is far larger than that effect.

Number 2 is the basis for 3 and 4. Only data that permits commercial use is planned for these runs, see [DATA_SOURCES.md](DATA_SOURCES.md).
