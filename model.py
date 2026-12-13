import os
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

MODEL = None
METRICS = {}

def build_demo_data(n=1500, seed=42):
    """
    Creates a reproducible SYNTHETIC dataset for demonstrating the ML workflow.
    Replace this with real, consented and anonymized student data for research use.
    Features: attendance, study_hours, previous_marks, assignment_score, sleep_hours.
    Target: final_marks.
    """
    rng = np.random.default_rng(seed)
    attendance = rng.uniform(35, 100, n)
    study_hours = rng.uniform(0, 8, n)
    previous_marks = rng.uniform(20, 95, n)
    assignment_score = rng.uniform(20, 100, n)
    sleep_hours = rng.uniform(4, 10, n)

    noise = rng.normal(0, 7, n)
    final_marks = (
        0.20 * attendance +
        2.2 * study_hours +
        0.38 * previous_marks +
        0.18 * assignment_score +
        1.2 * sleep_hours +
        noise - 15
    )
    final_marks = np.clip(final_marks, 0, 100)

    X = np.column_stack([
        attendance, study_hours, previous_marks,
        assignment_score, sleep_hours
    ])
    return X, final_marks

def get_model():
    global MODEL, METRICS
    if MODEL is None:
        X, y = build_demo_data()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        MODEL = RandomForestRegressor(
            n_estimators=160, max_depth=10, random_state=42
        )
        MODEL.fit(X_train, y_train)
        predictions = MODEL.predict(X_test)
        METRICS = {
            "mean_absolute_error": round(float(mean_absolute_error(y_test, predictions)), 2),
            "r2_score": round(float(r2_score(y_test, predictions)), 3),
            "test_records": int(len(y_test))
        }
    return MODEL

def predict_score(features):
    model = get_model()
    return model.predict([features])[0]

def model_metrics():
    get_model()
    return METRICS
