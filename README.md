# HemoScan AI — Anemia Detection & Risk Analysis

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
| **Random Forest** (selected) | **92.2% ± 0.2** |
| Logistic Regression | 90.8% ± 0.9 |
| SVM (RBF) | 90.3% ± 0.8 |

Held-out synthetic test set (600 rows): **90.2% accuracy**. Severe anemia is classified perfectly (F1 1.00); the Mild/Moderate boundary is where errors concentrate (Moderate recall 0.61) — unsurprising, since those classes overlap by construction near the WHO cut-offs.

Training also runs a determinism check, so the same input gives the same output on every call.

## Tested on real people

Everything above is measured on synthetic data, so I also ran the model on real blood counts from [NHANES 2017–2018](https://wwwn.cdc.gov/nchs/nhanes/), a public US health survey. The people are aged 15 and over and not pregnant.

**1. The synthetic-trained model, on 5,621 real people**

| | Result |
|---|---|
| Accuracy | 96.2% (calling everyone healthy scores 89.8%) |
| People with anemia it caught | **82.0%** (470 of 573) |
| Healthy people correctly cleared | 99.8% |
| Moderate cases graded as moderate | **37.3%** (59 of 158; almost all the rest were graded mild) |

The accuracy looks better than on synthetic data, but only because most real people are healthy. The misses matter more, and they have a clear cause. The synthetic generator allows "Non-Anemic" down to 11.0 g/dL for women and 12.0 for men, while the WHO cut-offs are 12.0 and 13.0. All 103 people it missed fall in those gaps.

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
