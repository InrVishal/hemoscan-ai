# HemoScan AI — Anemia Detection & Risk Analysis

A clinical decision support prototype that estimates anemia risk and severity from eight routine CBC parameters, and presents it in a dashboard a clinician could actually read.

![HemoScan result for the built-in "Moderate" sample](docs/screenshot.png)

> **Prototype, not a medical device.** The model is trained on a synthetic dataset generated from WHO hemoglobin thresholds, not on patient records. It has never been validated against real clinical outcomes and must not be used for diagnosis.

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

Held-out test set (600 rows): **90.2% accuracy**. Severe anemia is classified perfectly (F1 1.00); the Mild/Moderate boundary is where errors concentrate (Moderate recall 0.61) — unsurprising, since those classes overlap by construction near the WHO cut-offs.

Training also runs a determinism check, so the same input gives the same output on every call.

## Run it

```bash
pip install -r requirements.txt
python notebooks/train_model.py     # writes src/models/*.pkl
python src/app.py                   # API on :5000

cd frontend && npm install && npm run dev   # UI on :5173
```

## Layout

```
data/generate_data.py    synthetic CBC generator (WHO thresholds, correlated params)
notebooks/train_model.py CV, model selection, evaluation, artefact export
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
