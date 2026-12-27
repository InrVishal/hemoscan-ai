"""Test HemoScan on real blood counts: NHANES 2017-2018 (US CDC, public data).

Run after notebooks/train_model.py:   python evaluation/nhanes_eval.py

Part 1  The shipped model, trained only on synthetic data, scored on real people.
        Labels are the WHO haemoglobin cut-offs for non-pregnant people aged 15+.
        Haemoglobin is also a model input, so this checks whether the model learned
        the right cut-offs. It is not evidence of diagnostic skill.
Part 2  A question the inputs do not already answer: can the blood count predict iron
        deficiency (serum ferritin < 15 ug/L, measured separately)? Trained and
        tested on real people only.
"""
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
from predict import AnemiaModel  # noqa: E402

URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/{}.xpt"
CACHE = os.path.join(BASE, "data", "nhanes")
CLASSES = ["Non-Anemic", "Mild", "Moderate", "Severe"]
CBC = {"LBXRBCSI": "RBC", "LBXHGB": "Hemoglobin", "LBXHCT": "Hematocrit",
       "LBXMCVSI": "MCV", "LBXMCHSI": "MCH", "LBXMC": "MCHC"}
FEATURES = ["Gender_enc", "Age", *CBC.values()]


def table(name):
    path = os.path.join(CACHE, name + ".xpt")
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        req = urllib.request.Request(URL.format(name), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
            f.write(r.read())
    return pd.read_sas(path)


def who_label(hb, male):
    """WHO severity for non-pregnant people aged 15 and over (haemoglobin in g/dL)."""
    if hb < 8:
        return "Severe"
    if hb < 11:
        return "Moderate"
    return "Mild" if hb < (13 if male else 12) else "Non-Anemic"


def interval(fn, y, p, n=1000, seed=0):
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) > 1:
            out.append(fn(y[i], p[i]))
    return [round(float(v), 4) for v in np.percentile(out, [2.5, 97.5])]


def main():
    demo = table("DEMO_J")[["SEQN", "RIAGENDR", "RIDAGEYR", "RIDEXPRG"]]
    df = (demo.merge(table("CBC_J")[["SEQN", *CBC]], on="SEQN")
          .merge(table("FERTIN_J")[["SEQN", "LBXFER"]], on="SEQN", how="left").rename(columns=CBC))
    df = df[(df.RIDAGEYR >= 15) & (df.RIDEXPRG != 1)].dropna(subset=list(CBC.values()))
    df["Age"] = df.RIDAGEYR.round()
    male = df.RIAGENDR == 1

    # Part 1: synthetic-trained model on real people
    model = AnemiaModel()
    df["Gender_enc"] = model.gender_le.transform(np.where(male, "Male", "Female"))
    y = np.array([who_label(h, m) for h, m in zip(df.Hemoglobin, male)])
    p = model.target_le.inverse_transform(model.pipeline.predict(df[FEATURES].values))
    anemic, flagged = y != "Non-Anemic", p != "Non-Anemic"
    part1 = {
        "people": len(df), "label_counts": {c: int((y == c).sum()) for c in CLASSES},
        "accuracy": round(accuracy_score(y, p), 4),
        "majority_baseline_accuracy": round(float((~anemic).mean()), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y, p), 4),
        "recall_by_class": dict(zip(CLASSES, recall_score(y, p, labels=CLASSES, average=None).round(4).tolist())),
        "anemia_sensitivity": round(float(flagged[anemic].mean()), 4),
        "anemia_specificity": round(float((~flagged[~anemic]).mean()), 4),
        "anemic_people_missed": int((anemic & ~flagged).sum()), "anemic_people": int(anemic.sum()),
        "confusion_rows_true_cols_predicted": confusion_matrix(y, p, labels=CLASSES).tolist(),
        "sensitivity_by_sex": {s: round(float(flagged[anemic & k].mean()), 4)
                               for s, k in (("Male", male.values), ("Female", ~male.values))},
    }

    # Part 2: iron deficiency from the blood count, real data only
    d = df.dropna(subset=["LBXFER"])
    X, t = d[FEATURES].values, (d.LBXFER < 15).astype(int).values
    Xa, Xb, ta, tb = train_test_split(X, t, test_size=0.3, random_state=42, stratify=t)
    hb = FEATURES.index("Hemoglobin")
    candidates = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Random forest": RandomForestClassifier(400, min_samples_leaf=10, random_state=42, n_jobs=-1),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    cv_auc = {k: round(roc_auc_score(ta, cross_val_predict(m, Xa, ta, cv=cv, method="predict_proba")[:, 1]), 4)
              for k, m in candidates.items()}
    best = max(cv_auc, key=cv_auc.get)            # chosen on training folds only
    oof = cross_val_predict(candidates[best], Xa, ta, cv=cv, method="predict_proba")[:, 1]
    cut = float(np.quantile(oof[ta == 1], 0.2))   # aims to catch 80%; set on training folds
    s = candidates[best].fit(Xa, ta).predict_proba(Xb)[:, 1]
    female = Xb[:, 0] == model.gender_le.transform(["Female"])[0]
    part2 = {
        "people": len(d), "iron_deficient": int(t.sum()), "test_people": len(tb), "test_iron_deficient": int(tb.sum()),
        "cv_auc": cv_auc, "selected": best,
        "test_auc": round(roc_auc_score(tb, s), 4), "test_auc_95ci": interval(roc_auc_score, tb, s),
        "test_auc_hemoglobin_only": round(roc_auc_score(tb, -Xb[:, hb]), 4),
        "test_auc_women_only": round(roc_auc_score(tb[female], s[female]), 4),
        "test_average_precision": round(average_precision_score(tb, s), 4),
        "test_sensitivity": round(float((s[tb == 1] >= cut).mean()), 4),
        "test_specificity": round(float((s[tb == 0] < cut).mean()), 4),
        "test_precision": round(float(tb[s >= cut].mean()), 4),
    }
    out = {"source": "NHANES 2017-2018 (CDC): DEMO_J, CBC_J, FERTIN_J; unweighted",
           "synthetic_model_on_real_people": part1, "iron_deficiency_from_blood_count": part2}
    with open(os.path.join(BASE, "evaluation", "nhanes_results.json"), "w", newline="\n") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
