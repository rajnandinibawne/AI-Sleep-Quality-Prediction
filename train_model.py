"""
train_model.py
---------------
Trains the Sleep Quality classifier on the combined dataset produced by
data/merge_datasets.py. The model takes BOTH clinical/lifestyle features
(Age, Gender, Occupation, BMI, Blood Pressure, Heart Rate, Daily Steps,
Stress, Physical Activity, Sleep Duration) AND digital-wellbeing features
(Screen Time, Social Media Hours, AI Tool Usage Hours) as input, and
predicts a Sleep Quality Class (Poor / Average / Good).

Run from the project root:
    python train_model.py

Artifacts produced in models/:
    model.pkl            - trained RandomForestClassifier
    scaler.pkl            - StandardScaler fit on training features
    encoders.pkl           - dict of LabelEncoders for categorical columns
    target_encoder.pkl     - LabelEncoder for the target classes
    feature_names.pkl      - ordered list of feature column names
    feature_importances.pkl - dict {feature_name: importance} for the
                               personalization / recommendation layer
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "combined_sleep_dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RANDOM_STATE = 42

FEATURE_COLUMNS = [
    "Gender",
    "Age",
    "Occupation",
    "Sleep Duration",
    "Physical Activity Level",
    "Stress Level",
    "BMI Category",
    "Blood Pressure",
    "Heart Rate",
    "Daily Steps",
    "Screen Time Hours",
    "Social Media Hours",
    "AI Tool Usage Hours",
]

CATEGORICAL_COLUMNS = ["Gender", "Occupation", "BMI Category", "Blood Pressure"]

TARGET_COLUMN = "Sleep Quality Class"


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python data/merge_datasets.py` first "
            f"to generate the combined dataset."
        )
    os.makedirs(MODELS_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    # Defensive cleaning: strip whitespace from string columns so encoders
    # never see "Male " and "Male" as two different classes.
    for col in df.select_dtypes(include=["object", "str"]).columns:
        df[col] = df[col].astype(str).str.strip()

    X = df[FEATURE_COLUMNS].copy()
    y_raw = df[TARGET_COLUMN].astype(str)

    # ---- Encode categorical features ----
    encoders = {}
    for col in CATEGORICAL_COLUMNS:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le

    # ---- Encode target ----
    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(y_raw)

    # ---- Train/test split (stratified so all 3 classes appear in both) ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # ---- Scale numeric + encoded features ----
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ---- Train ----
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train_scaled, y_train)

    # ---- Evaluate ----
    pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, pred)
    print(f"Test accuracy: {acc:.4f}\n")
    print("Classification Report:\n")
    print(classification_report(y_test, pred, target_names=target_encoder.classes_))

    # ---- Feature importances (for the personalization layer) ----
    importances = dict(zip(FEATURE_COLUMNS, model.feature_importances_))
    sorted_importances = dict(
        sorted(importances.items(), key=lambda kv: kv[1], reverse=True)
    )
    print("Feature importances (most to least influential):")
    for feat, imp in sorted_importances.items():
        print(f"  {feat:<28s} {imp:.4f}")

    # ---- Save artifacts ----
    joblib.dump(model, os.path.join(MODELS_DIR, "model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(encoders, os.path.join(MODELS_DIR, "encoders.pkl"))
    joblib.dump(target_encoder, os.path.join(MODELS_DIR, "target_encoder.pkl"))
    joblib.dump(FEATURE_COLUMNS, os.path.join(MODELS_DIR, "feature_names.pkl"))
    joblib.dump(sorted_importances, os.path.join(MODELS_DIR, "feature_importances.pkl"))

    print(f"\n✅ Model trained and saved to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
