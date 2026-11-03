# Synthea World Models

**Predict anything about a patient's future by simulating it.**

The usual way to predict a clinical outcome is to build a model for that one outcome: pick the label, engineer features, train. A *world model* takes a different approach. It learns to generate whole patient timelines (visits, diagnoses, labs, medications, death), with no labels at all. Questions then become queries over simulated futures. To estimate the risk of readmission, sample many plausible next months for the patient and count the ones that contain one.

One trained model answers every question. A new prediction task is a config file, not a new model.

```mermaid
flowchart LR
    H["Patient history<br/>up to time t"] --> WM["World model<br/>(transformer over event tokens)"]
    WM --> F["K sampled futures"]
    F --> S{"Score each outcome<br/>against every future"}
    S --> P1["P(readmitted in 30 d)"]
    S --> P2["P(death in 1 y)"]
    S --> P3["P(systolic BP ≥ 138 in 1 y)"]
    S --> P4["...any event you can describe"]
```

This repository tests the idea end to end on [Synthea](https://github.com/synthetichealth/synthea) synthetic patients. All data is synthetic; no real patient records are involved.

## A task is a config file

```toml
name = "readmit_30d"

[index]                        # when to predict: at every adult inpatient discharge since 2016
trigger = { table = "encounters", kind = "stop", categories = ["inpatient"] }
follow_up_days = 30
min_age = 18
min_date = 2016-01-01T00:00:00Z
seed = 20261102

[[outcomes]]                   # what to predict: an inpatient admission in (t, t + 30 d]
name = "readmit_30d"
horizon_days = 30
event = { table = "encounters", kind = "start", categories = ["inpatient"] }
```

Outcomes can match any event table, code, category or numeric value range, require several events, and either exclude or include patients who die in the window. Cohort filters ("no diabetes before t") select subsets of an index set. The world model never sees any of this: futures are simulated once per index set, stored, and every outcome is scored from them on the CPU. Adding an outcome to an existing index set costs a CPU pass, not a GPU run.

## Results so far

One 11.5M-parameter model trained on about 8,000 synthetic Massachusetts patients, evaluated on four tasks of different shapes: a different trigger (inpatient discharge), mortality, disease onset in a cohort without it, and a threshold on a lab value. AUROC on held-out test patients, with K = 16 simulated futures per prediction:

| outcome | positive rate | LightGBM (generic features) | WM probe | WM simulation |
|---|---:|---:|---:|---:|
| inpatient readmission, 30 d | 3.4% | 0.950 | 0.957 | 0.886 |
| unplanned return, 30 d | 6.8% | 0.869 | 0.882 | 0.842 |
| death, 1 y | 2.2% | 0.943 | 0.956 | 0.812 |
| type 2 diabetes onset, 1 y | 2.6% | 0.772 | 0.729 | 0.644 |
| systolic BP ≥ 138, 1 y | 6.6% | 0.921 | 0.713 | 0.892 |

- **One model, no task-specific training, four task shapes.** Every number in the simulation column comes from the same model and the same kind of query.
- **The model's representation is strong.** A linear probe on its embedding matches LightGBM on thousands of engineered features for readmission, unplanned return and death (none of the differences is significant).
- **Simulation is competitive where events are common, and behind on rare ones.** It is close on unplanned returns and blood pressure, and it gets blood pressure right where the probe fails. On rare events it trails, consistent with K = 16: most prediction times get 0 of 16 futures with the event, so their ranking is lost. More samples or a lower-variance estimator are the next step.
- **It holds up out of distribution.** On 2,000 patients generated for New York, the simulation's AUROC is within 0.01 of the main test set for four outcomes, and 0.05 lower for diabetes onset.
- Simulated probabilities are well calibrated after a Platt map fitted on validation data (ECE ≤ 0.012, except 0.03 for unplanned return).

Per-task reports, with confidence intervals, calibration and subgroups, are written by `swm task report`.

## Setup

Requires uv, Python 3.15, JDK 21 (for Synthea) and, for training and simulation, a CUDA GPU.

```bash
uv sync
uv run swm synthea fetch     # downloads the pinned Synthea jar and verifies its SHA-256
```

## Data and world model

```bash
uv run swm synthea generate main      # data/raw/main/ (+ manifest.json); also dev, ood
uv run swm data ingest main           # typed Parquet in data/interim/main/
uv run swm data build main            # events, patients + splits in data/processed/main/
uv run swm tokenizer fit              # fit on main's training split -> data/tokenizers/main/
uv run swm tokenizer encode main      # token store in data/tokens/main/main/ (also ood)
uv run swm wm train                   # configs/model/small.toml -> runs/<stamp>-wm-train-small/
```

Populations, seeds and dates are in `configs/synthea.toml`. To check reproducibility, generate a population twice and compare: `swm synthea generate dev --out data/raw/dev_repeat`, then `swm synthea compare data/raw/dev data/raw/dev_repeat`.

## Running a task

```bash
uv run swm codes search "systolic"                 # find event codes for a spec
uv run swm task build readmit_30d                  # index sets, labels, counts, simulability audit
uv run swm task baselines readmit_30d              # prevalence, age-only, LightGBM
uv run swm task probe readmit_30d --run runs/<train run>
for split in val test; do
  uv run swm wm simulate --run runs/<train run> --task readmit_30d --split $split
done
uv run swm wm simulate --run runs/<train run> --task readmit_30d --population ood --split all
uv run swm wm score --task readmit_30d runs/<val sim> runs/<test sim> runs/<ood sim>
uv run swm task report readmit_30d --latest        # reports/tasks/readmit_30d/report.md
```

- A task file has one index set (a trigger event plus eligibility and per-patient sampling), optional cohort filters, and one or more outcomes (an event matcher, a horizon, and a death policy).
- Tasks with the same index set share simulations: `swm wm simulate` reuses a finished run with the same settings.
- `swm task report` pins the runs it used in `reports/tasks/<name>/runs.json`.

## Code

| Package | What it does |
|---|---|
| `synthea/` | Run Synthea, ingest its CSVs, build the event table |
| `tokenizer/` | Vocabulary, encode/decode and the per-population token store |
| `wm/` | The model, training, simulation (`run`, `simulate`), scoring stored futures (`score`), the probe, and run reuse (`registry`) |
| `tasks/` | Task specs, index sets and cohorts, labels, analysis sets, the build and simulability audit, code search |
| `baselines/` | Generic features and the baseline models |
| `report/` | Task evaluation and the markdown report |
| `eval/` | Metrics, bootstrap, recalibration, figures |

## Checks

```bash
uv run ruff format --check . && uv run ruff check . && uv run ty check && uv run pytest
uv run pytest -m "integration or not integration"   # also tests that need generated data and runs
```

Every command that produces results writes a run directory under `runs/` with its config, git state and environment.
