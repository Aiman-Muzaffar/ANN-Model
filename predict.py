"""
predict.py
Task 7 – Core evaluation function for new students
"""

import pandas as pd
import numpy as np
import joblib

model  = joblib.load("model.joblib")
scaler = joblib.load("scaler.joblib")

FEATURE_COLS = ["attendance", "assignment", "quiz", "mid", "study_hours"]


def evaluate_student(attendance, assignment, quiz, mid, study_hours):
    """
    Predict whether a student will Pass (1) or Fail (0).

    Returns dict: prediction, label, probability (%), interpretation
    """
    features = pd.DataFrame(
        [[attendance, assignment, quiz, mid, study_hours]],
        columns=FEATURE_COLS
    )
    features_scaled = scaler.transform(features)
    prediction  = int(model.predict(features_scaled)[0])
    probability = float(model.predict_proba(features_scaled)[0][1])
    label = "Pass ✅" if prediction == 1 else "Fail ❌"
    if probability >= 0.80:
        interp = "Excellent performance expected. Keep it up!"
    elif probability >= 0.60:
        interp = "Likely to pass. A bit more effort will secure it."
    elif probability >= 0.40:
        interp = "Borderline. Significant improvement needed."
    else:
        interp = "High risk of failing. Immediate attention required."
    return {
        "prediction":     prediction,
        "label":          label,
        "probability":    round(probability * 100, 1),
        "interpretation": interp,
    }


if __name__ == "__main__":
    print("=" * 50)
    print("   Student Performance Evaluator – CLI Test")
    print("=" * 50)
    r = evaluate_student(90, 85, 78, 72, 10)
    print(f"\n📌 Student A (Strong):  {r['label']}  |  {r['probability']}%  |  {r['interpretation']}")
    r2 = evaluate_student(45, 40, 30, 28, 2)
    print(f"📌 Student B (At-risk): {r2['label']}  |  {r2['probability']}%  |  {r2['interpretation']}")
