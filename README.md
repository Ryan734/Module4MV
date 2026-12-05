# Module 4 ML Prototype — UCI AI4I 2020

Teaching prototype for **machine failure status/risk classification**, not a forecast of failure within a future time window. **Do not connect it to production machinery or safety controls.**

## Quick start

1. Install Python 3.11+.
2. From the project root, create and activate a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

3. Download `ai4i2020.csv` from https://archive.ics.uci.edu/dataset/601/ai4i and save it as `data/raw/ai4i2020.csv`.
4. Inspect the tests first: `python -m pytest -q`.
5. Train and evaluate: `python -m src.train --csv data/raw/ai4i2020.csv`.
6. Read `outputs/data_audit.json`, `outputs/metrics.json`, `outputs/test_confusion_matrix.png`.
7. Test inference:

```bash
python -m src.predict --type L --air 300 --process 310 --speed 1500 --torque 42 --wear 160
```

The saved model at `models/ai4i_model.joblib` is loaded only from your own trusted build.

## Model selection discipline

* Stratified 70/15/15 train/validation/test split; seed 42.
* Fit imputation/encoding/scaling inside a pipeline on training data only.
* Use validation average precision to select model and validation F2 to select threshold.
* Evaluate the chosen model on the test set once. Do not adjust after inspecting test scores.
* Costs in report output use **illustrative** £5,000 missed failure and £150 false alert.
* The `DummyClassifier` is a no-skill baseline, not a useful failure alerting system.

## Non-negotiable limitations

Synthetic target marks failure at the observation, not a future horizon. Random split may overestimate deployment performance because generated operating sequences/rules can be correlated. Do not claim real-world downtime reduction. Document and reproduce experimental evidence in your own environment before submitting an assessment.

Dataset: UCI Machine Learning Repository (2020), AI4I 2020 Predictive Maintenance Dataset, https://doi.org/10.24432/C5HS5C, CC BY 4.0.
