# HemoScan AI — Anemia Detection & Risk Analysis

[![tests](https://github.com/InrVishal/hemoscan-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/InrVishal/hemoscan-ai/actions/workflows/tests.yml)

A clinical decision support prototype that estimates anemia risk and severity from eight routine CBC parameters, and presents it in a dashboard a clinician could actually read.

![HemoScan result for the built-in "Moderate" sample](docs/screenshot.png)

> **Prototype, not a medical device.** The model is trained on a synthetic dataset generated from WHO hemoglobin thresholds, not on patient records. It has been [tested on real blood counts](#tested-on-real-people), where it missed 18% of people with anemia. It has not been validated in a clinic and must not be used for diagnosis.

## What it does

Give it Gender, Age, RBC, Hemoglobin, Hematocrit, MCV, MCH and MCHC. It returns a severity class (Non-Anemic / Mild / Moderate / Severe), a risk score, and the probability for every class.

```bash
curl -X POST localhost:5000/api/predict -H 'content-type: application/json' \
  -d '{"Gender":"Female","Age":30,"RBC":3.2,"Hemoglobin":8.1,
       "Hematocrit":25,"MCV":78,"MCH":25,"MCHC":32}'
```

```json
{
  "diagnosis": "Moderate",
  "risk_score": 99.9,
  "probabilities": {"Non-Anemic": 0.0, "Mild": 2.5, "Moderate": 87.5, "Severe": 10.0}
}
```

## Model

Three pipelines are cross-validated and the best one is kept:

| Model | 5-fold CV accuracy |
|---|---|
| **Random Forest** (selected) | **99.8% ± 0.2** |
| Logistic Regression | 97.5% ± 0.6 |
| SVM (RBF) | 95.8% ± 0.3 |

Held-out synthetic test set (600 rows): **100% accuracy**, every class at F1 1.00. That is not a sign of a strong model. Severity in this dataset is a function of haemoglobin and sex, both of which are inputs, so a perfect score only means the model recovered a rule it was shown. The real test is the section below.

Training also runs a determinism check, so the same input gives the same output on every call.

## Tested on real people

Everything above is measured on synthetic data, so I also ran the model on real blood counts from [NHANES 2017–2018](https://wwwn.cdc.gov/nchs/nhanes/), a public US health survey. The people are aged 15 and over and not pregnant.

**1. The synthetic-trained model, on 5,621 real people**

| | Result | Before the fix below |
|---|---|---|
| Accuracy | **99.5%** (calling everyone healthy scores 89.8%) | 96.2% |
| People with anemia it caught | **98.8%** (566 of 573) | 82.0% |
| Healthy people correctly cleared | 100.0% (1 of 5,048 misflagged) | 99.8% |
| Mild cases graded as mild | **98.3%** (394 of 401) | 74.3% |
| Moderate cases graded as moderate | **88.0%** (139 of 158) | 37.3% |
| Women with anemia it caught | **100%** | 77.7% |

The first run of this test missed 103 of 573 anemic people, and the misses had one
cause: the synthetic generator allowed "Non-Anemic" down to 11.0 g/dL for women and
12.0 for men, while the WHO cut-offs are 12.0 and 13.0. The training labels
contradicted WHO inside those bands, so the model learned the wrong boundary and
graded many moderate cases as mild for the same reason. Aligning the generator's
thresholds with WHO and retraining produced the figures above — the right-hand
column is the same test before that change.

Severe anemia is the one place it got slightly worse: 12 of 14 caught, against 13
before. Two people near 8.0 g/dL are now graded moderate instead of severe. With only
14 severe cases in the survey that difference is one or two people, so I would not
read much into it either way.

Severity here is defined by hemoglobin, which is also an input, so a three-line rule using the WHO cut-offs would score 100%. This test checks whether the model learned the right cut-offs. It is not evidence of diagnostic skill.

**2. A harder question: can a routine blood count flag iron deficiency?**

Iron deficiency is confirmed with a separate ferritin test, so the answer isn't already in the inputs. I trained a new model on real people only (5,551 with a ferritin result, 335 of them below 15 µg/L) and tested it on the 30% held out.

| | Held-out AUC |
|---|---|
| Hemoglobin alone | 0.881 |
| **Full blood count** (logistic regression) | **0.930** (95% CI 0.910–0.952) |

At the threshold set on the training data, it catches 76% of iron-deficient people, and about 1 in 3 of the people it flags really are deficient. That could help decide who gets a ferritin test, but not replace one. This model is an experiment and isn't used in the app.

Reproduce it with `python evaluation/nhanes_eval.py`, which downloads the data from the CDC. Full results are in [`evaluation/nhanes_results.json`](evaluation/nhanes_results.json). Survey weights are not applied, so these figures describe the sample, not the US population.

## Run it

```bash
pip install -r requirements.txt
python notebooks/train_model.py     # writes src/models/*.pkl
python evaluation/nhanes_eval.py    # optional: test on real NHANES data
python src/app.py                   # API on :5000

pip install -r requirements-dev.txt
pytest                              # label/threshold checks on the generator

cd frontend && npm install && npm run dev   # UI on :5173
```

## Layout

```
data/generate_data.py    synthetic CBC generator (WHO thresholds, correlated params)
notebooks/train_model.py CV, model selection, evaluation, artefact export
evaluation/              test on real blood counts (NHANES 2017–2018)
src/predict.py           loads the pipeline + encoders, returns calibrated probabilities
src/app.py               Flask API — /api/predict, /api/surgery-predict, /api/health
frontend/                React + Vite dashboard
```

## Honest notes on scope

Some parts of the UI are presentation, not inference. They are labelled in the app and listed here:

- **Smear Scanner** — an animated mock of whole-slide imaging. No image model runs behind it, and uploaded images are not analysed.
- **Cohort analysis** — uses fixed hemoglobin thresholds in the browser, not the trained model.
- **Clinical assistant chat** — scripted responses, not an LLM.
- **Triage board** — demonstrates queue prioritisation with simulated arrivals.

The CBC predictor is a real trained model. The pre-op and post-op risk pages need `src/models/recovery_model_v4.pkl`, which is not included in this repo; without it the API returns a simple placeholder estimate, marked as such.

## License

[MIT](LICENSE)
