# Planned training runs

As of 3 December 2026. Nothing is running at the moment. Durations are estimates for an Apple M4, extrapolated from earlier runs.

| No. | Training | Purpose | Duration |
|---|---|---|---|
| 1 | Finish TerraMind small (86 of 3,000 steps left) | decides which foundation model becomes the core | 10 minutes |
| 2 | Land cover with the new core, trained for longer | replaces the current model, which starts from ImageNet weights. 75.6 % after a short run, the target is above 79.7 % (current model) | 3 to 5 hours |
| 3 | Separate residential and commercial areas | extends this split beyond 2020 | 2 to 4 hours, plus about one night of downloads |
| 4 | New construction with radar as an additional input, without OSCD | currently only 53 % of detections are correct. Also helps in cloudy regions | 1 to 2 nights including data |
| 5 | Buildings and parking lots on 60 cm aerial imagery (US only) | individual buildings and halls | 1 night, plus 10 to 20 GB of data |
| 6 | Oil tanks | on hold | open |

Number 2 is the basis for 3 and 4. Only data that permits commercial use is planned for these runs, see [DATA_SOURCES.md](DATA_SOURCES.md).
