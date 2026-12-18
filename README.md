# Bounded Activation Deadlines: reproduction package

Scripts and results for the paper *Bounded Activation Deadlines for Occupancy-Based Lighting Control under Illuminance
Sensor Failure in Smart Buildings* (Group 9, Institut Teknologi Sepuluh Nopember).

`exp/` holds the scripts and their saved results (`.json`); `fig/` holds the figures. Code comments and some result keys
are in Indonesian (`tahan` = full hold, `langsung` = immediate, `tetap` = fixed, `usulan` = proposed, `Rerata` = mean,
`tanpa` = no bound, `lima` = q = 5).

## Setup
Python 3.12, then `pip install -r requirements.txt`.

## Data
The datasets are not redistributed here. Download them into these folders at the repository root:

| Folder | Source | License |
|---|---|---|
| `dl_a/` | [UCI Occupancy Detection](https://archive.ics.uci.edu/static/public/357/occupancy+detection.zip) (datatest.txt, datatest2.txt, datatraining.txt) | CC BY 4.0 |
| `dl_b/` | [UCI Room Occupancy Estimation](https://archive.ics.uci.edu/static/public/864/room+occupancy+estimation.zip) (Occupancy_Estimation.csv) | CC BY 4.0 |
| `dl_ev/cary.csv` | [Town of Cary charging sessions](https://data.townofcary.org/api/v2/catalog/datasets/electric-vehicle-charging-stations/exports/csv) | CC0 |
| `dl_graz/` | [Zenodo 11573783](https://zenodo.org/records/11573783) (occupancy-detection-dataset.zip; extract so that `dl_graz/data/` exists) | AGPL-3.0 |
| `dl_hpd/` | [HPDmobile](https://doi.org/10.6084/m9.figshare.c.5364449) (H1–H6 ENVIRONMENTAL.zip and GROUNDTRUTH.zip) | CC0 |

## Run
Run from `exp/`. Start with `reproduce.py`, which writes the `preds.pkl` used by other scripts.

| Script | Paper result |
|---|---|
| `reproduce.py` | Tables I and III, F1 scores of Table II |
| `bootstrap.py` | Table II intervals |
| `baselines.py` | Table IV (mean imputation, Kalman filters, HMM) |
| `fig1_et.py --et` | Fig. 1 and the Extra Trees rows of Table IV |
| `transient.py` | Table V |
| `transient2.py` | Table VI |
| `timing.py` | Table VII (no actuator latency) and Fig. 2 |
| `actuator.py` | Table VII, rows with actuator latency |
| `energy.py` | Table VIII |
| `extra_rooms.py` | Table IX |
| `exhaustive.py` | Section II-D, all 328,020 cases; needs no data |

## License
The code is released under the [MIT License](LICENSE). The datasets keep their own licenses, listed above.
