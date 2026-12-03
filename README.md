# RecurRef-AD

**Online anomaly detection for irregular satellite telemetry**

A sustained anomaly can enter a detector's recent reference window and make subsequent anomalous observations look familiar. Routine signal changes such as accumulator resets can also trigger distance-based alarms. RecurRef-AD addresses both problems while detecting ongoing anomalies from telemetry available at the decision time.

- **Reference Screening.** If all close matches overlap the portion of the recent reference that would be excluded by a shift, the detector checks an older reference. A historical library is used to reject the shifted candidate if the excluded pattern has appeared during normal operation.
- **Signal-Aware Recheck.** The detector recalculates distances when confirmed pulses, recurring level transitions, or accumulator resets affect the comparison. The correction applies to the values used for scoring.
- **Cross-Channel Voting.** When abrupt changes overlap in time across enough channels, the detector adds alarms on the participating channels. This path can detect short events that the distance comparison misses.

The implementation uses the original observation times and produces both channel and spacecraft alarms. The experiments below reproduce the proposed method and its component ablations on ESA Mission 1 and Mission 2.

## Installation

Run these commands from the repository root on Linux with Python 3.13 and the system `unzip` utility. The detector runs on CPU.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Download the data

Download `ESA-Mission1.zip` and `ESA-Mission2.zip` and place the intact ZIP files in a `data/` directory at the repository root. The commands below use these two filenames. [ESA Anomaly Dataset v2](https://doi.org/10.5281/zenodo.15237121)

## Quick start

Run the built-in tests with synthetic data, then try the detector on one real channel from Mission 2.

```sh
python -m unittest discover -s tests -v
python -m recurref_ad reproduce --mission m2 --data-dir data \
  --channels channel_14 --out runs/example
```

The example writes `runs/example/m2/metrics.csv` and `runs/example/m2/evaluation.json`. These scores cover the selected channel.

## Reproduce the experiments

Run the full detector on both missions.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m recurref_ad reproduce \
  --mission both --data-dir data --workers 8 --out runs/full
```

Add `--ablation` to run the full detector and the 11 ablation configurations in one pass.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m recurref_ad reproduce \
  --mission both --data-dir data --workers 8 --ablation --out runs/ablation
```

Use `--mission m1` or `--mission m2` to run one mission. If the ZIP files are stored elsewhere, pass their directory with `--data-dir`. Lower `--workers` if memory is limited.

### Outputs

Each run creates one subdirectory per mission (`m1` or `m2`).

| Path within each mission directory | Contents |
| --- | --- |
| `metrics.csv` | Event precision, recall, F0.5, detected event counts, and false-alarm burden per configuration |
| `evaluation.json` | Detailed scores, detected event IDs, and whether the run matched the stored reference metrics |
| `channels/` | Cached channel results for resuming the same run |


| Adaptive EVT | [Method paper](https://arxiv.org/abs/2609.10017) |

## Source code

- Detector, calibration, and experiment runner. [recurref_ad/](recurref_ad/)
- ESA event and channel evaluation. [esa_benchmark/](esa_benchmark/)
- Experiment settings and reference metrics. [config/](config/)
