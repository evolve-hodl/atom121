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
| 7 | One worldwide construction model: new building, newly developed land, cleared land (`kaggle_6a`, `kaggle_6b`) | replaces the two current construction models; tested on the worldwide test (`training/world_test*.py`), whose places are reserved in `training/reserved_sites.json` | data finished (3,015 windows), training 10 to 13 GPU hours in stages (estimate). Approved, waits for GPU hours on Kaggle |

### Change to number 7: more kinds of data (approved on 23 December 2026)

Tested without a graphics card, with small models that learn from 928 windows and are measured at 85 places that were checked by eye and lie far from any training place:

- **Check the answers first.** Only 46 % of the pixels that the land cover maps call newly developed really are new. Where the AlphaEarth embeddings saw no change, `developed` and `cleared` become unknown: then 73 % are right, and 87 % of the right pixels stay. `building` is left alone, single houses are too small for this check. Needs `data/training/world_change/evidence.npz` (`training/world_change_evidence.py`, no graphics card).
- **Complete the building answers** (found after the approval, same map, same licence, no change to the runs). Google's building map comes in many files, and every window only read one of them. Read from all files, 1,369 instead of 1,259 windows have building answers, 95 instead of 77 % of their pixels are known, and there are 21 % more pixels with new buildings. The windows stay as they are. Needs `data/training/world_change/buildings.npz` (`training/world_change_buildings.py`, no graphics card).
- **Compare first, then train the better one for longer.** Two short runs with the same windows: without extra inputs, and with `ATOM_EXTRA=light,evidence` (sun position, date, night light of both years, change of the embeddings). They run side by side, one per graphics card, so both together cost the GPU hours of one. In the small models these inputs cut the false alarms from 8.6 to 4.7 per place at the same number of buildings found. `training/world_change_evaluate.py` compares the two runs at the worldwide test. The rule is fixed beforehand: the extra inputs stay only if the F1 for newly developed land rises and the 95 % range of the difference lies above 0. Otherwise the model without them wins.
- **Average three image pairs when the model is applied.** The training windows hold one image per year, and that is enough: three pairs at the end help as much as learning from several images. The places of the worldwide test already hold up to three images per year.
- **Not used:** coordinates (the model would learn places by heart), rain (no gain), matching the brightness of the two images and the old land cover map as an input (both made it worse).

The comparison was optional before and is now part of the plan, otherwise this needs no additional graphics card hours. The judge is the worldwide test, not the validation, because the embeddings also check the validation answers.

Number 2 is the basis for 3 and 4. Only data that permits commercial use is planned for these runs, see [DATA_SOURCES.md](DATA_SOURCES.md).
