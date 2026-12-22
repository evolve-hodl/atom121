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
| 7 | One worldwide construction model: new building, newly developed land, cleared land (`kaggle_6a`, `kaggle_6b`) | replaces the two current construction models; tested on the worldwide test (`training/world_test*.py`), whose places are reserved in `training/reserved_sites.json` | data 12 to 20 hours without GPU, training 10 to 13 GPU hours in stages (estimate). Waiting for approval |

Number 2 is the basis for 3 and 4. Only data that permits commercial use is planned for these runs, see [DATA_SOURCES.md](DATA_SOURCES.md).
