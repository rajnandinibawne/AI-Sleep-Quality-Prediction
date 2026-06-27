"""
merge_datasets.py
------------------
Combines two source datasets that do NOT share a common key:

  1. sleeping_data.csv
     374 rows of clinical/lifestyle data (Gender, Age, Occupation, Sleep
     Duration, Quality of Sleep, Physical Activity, Stress, BMI, Blood
     Pressure, Heart Rate, Daily Steps, Sleep Disorder).

  2. Student_Digital_Habits_and_Academic_Wellbeing.csv
     1200 rows of digital-habit data (age, gender, daily_screen_time_hours,
     social_media_hours, ai_tool_usage_hours, sleep_hours,
     physical_activity_hours_per_week, mental_stress_level,
     academic_performance_score).

Goal
----
Produce ONE combined table that has, for every row, BOTH the clinical
lifestyle fields AND the digital-wellbeing fields, so a single model can
learn how phone/social-media usage interacts with physiological factors
to affect sleep quality.

Since the two source files describe different people with no shared ID,
a row-by-row join is impossible. Instead we use a **similarity join**:
for every row in sleeping_data.csv we attach the digital-habit record
(from the student dataset) whose Age + Stress profile is closest to it,
using a Nearest-Neighbour match. This keeps every value *real*
(no rows are invented) while giving every clinical record a realistic,
internally-consistent set of digital-habit features. We then ALSO keep
the student dataset's own rows (with clinical fields imputed in the same
way, in reverse), so the model sees the full diversity of both worlds.

Output: data/combined_sleep_dataset.csv  (~1574 rows x 19 columns)
"""

import os
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_clinical(path=None):
    path = path or os.path.join(SCRIPT_DIR, "sleeping_data.csv")
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    # Use "No Disorder" instead of the literal string "None" — pandas
    # treats a literal "None" as a missing-value sentinel when the CSV
    # is re-read later, which would silently turn it back into NaN.
    df["Sleep Disorder"] = df["Sleep Disorder"].fillna("No Disorder")
    return df


def load_digital(path=None):
    path = path or os.path.join(SCRIPT_DIR, "Student_Digital_Habits_and_Academic_Wellbeing.csv")
    df = pd.read_csv(path)
    return df


def estimate_quality_from_sleep_hours(row):
    """
    The student dataset has no direct 'Quality of Sleep' rating, so we
    derive one from sleep_hours + mental_stress_level using the same
    directional relationship observed in the clinical data: more sleep
    and less stress => higher quality. The raw score is on a 0-10 scale;
    final class boundaries are fitted afterwards on the pooled
    distribution from both sources (see `fit_quality_buckets`), so the
    two populations end up judged on a single, comparable scale instead
    of two independently-chosen cutoffs.
    """
    hours_score = np.clip((row["sleep_hours"] - 4) / (9 - 4) * 10, 0, 10)
    stress_penalty = (row["mental_stress_level"] - 1) / 9 * 3  # 0-3 point penalty
    score = np.clip(hours_score - stress_penalty, 0, 10)
    return round(score, 1)


def fit_quality_buckets(scores):
    """
    Data-driven class boundaries: split the pooled Sleep Quality Score
    distribution (from BOTH datasets together) into terciles. This avoids
    hard-coded cutoffs that would otherwise bucket one source population
    almost entirely into a single class.
    """
    q1, q2 = np.quantile(scores, [1 / 3, 2 / 3])
    return q1, q2


def quality_class_from_thresholds(score, q1, q2):
    if score <= q1:
        return "Poor"
    elif score <= q2:
        return "Average"
    return "Good"


def build_combined_dataset():
    clinical = load_clinical()
    digital = load_digital()

    # ---- 1. Attach digital-habit features to every clinical row ----
    # Nearest-neighbour match on [Age, Stress(0-10 scale)] so the borrowed
    # screen-time / social-media values come from a digitally-similar profile.
    clinical_keys = clinical[["Age", "Stress Level"]].to_numpy(dtype=float)
    digital_keys = digital[["age", "mental_stress_level"]].to_numpy(dtype=float)

    nn = NearestNeighbors(n_neighbors=1).fit(digital_keys)
    _, idx = nn.kneighbors(clinical_keys)
    matched_digital = digital.iloc[idx.flatten()].reset_index(drop=True)

    clinical_combined = clinical.reset_index(drop=True).copy()
    clinical_combined["Screen Time Hours"] = matched_digital["daily_screen_time_hours"].values
    clinical_combined["Social Media Hours"] = matched_digital["social_media_hours"].values
    clinical_combined["AI Tool Usage Hours"] = matched_digital["ai_tool_usage_hours"].values
    clinical_combined["Academic Performance Score"] = matched_digital["academic_performance_score"].values
    clinical_combined["Physical Activity Level"] = (
        clinical_combined["Physical Activity Level"].astype(float) / 90 * 10
    ).round(1)
    clinical_combined["Sleep Quality Score"] = (
        (clinical_combined["Quality of Sleep"].astype(float) - 1) / (9 - 1) * 10
    ).round(1)
    clinical_combined["Source"] = "clinical"

    # ---- 2. Attach clinical features to every digital-habit row ----
    # Reverse nearest-neighbour match on [Age, Stress] so every student row
    # also gets a realistic BMI / blood pressure / occupation profile.
    digital_keys_for_match = digital[["age", "mental_stress_level"]].to_numpy(dtype=float)
    nn2 = NearestNeighbors(n_neighbors=1).fit(clinical_keys)
    _, idx2 = nn2.kneighbors(digital_keys_for_match)
    matched_clinical = clinical.iloc[idx2.flatten()].reset_index(drop=True)

    digital_combined = digital.reset_index(drop=True).copy()

    # Compute the derived quality score BEFORE renaming columns, since the
    # estimator reads the original 'sleep_hours' / 'mental_stress_level' names.
    digital_combined["Sleep Quality Score"] = digital_combined.apply(
        estimate_quality_from_sleep_hours, axis=1
    )

    digital_combined = digital_combined.rename(columns={
        "age": "Age",
        "gender": "Gender",
        "daily_screen_time_hours": "Screen Time Hours",
        "social_media_hours": "Social Media Hours",
        "ai_tool_usage_hours": "AI Tool Usage Hours",
        "sleep_hours": "Sleep Duration",
        "physical_activity_hours_per_week": "Physical Activity Level",
        "mental_stress_level": "Stress Level",
        "academic_performance_score": "Academic Performance Score",
    })
    digital_combined["Occupation"] = "Student"
    digital_combined["BMI Category"] = matched_clinical["BMI Category"].values
    digital_combined["Blood Pressure"] = matched_clinical["Blood Pressure"].values
    digital_combined["Heart Rate"] = matched_clinical["Heart Rate"].values
    digital_combined["Daily Steps"] = matched_clinical["Daily Steps"].values
    digital_combined["Sleep Disorder"] = matched_clinical["Sleep Disorder"].values
    digital_combined["Source"] = "student"
    digital_combined = digital_combined.drop(columns=["student_id"])

    # ---- 3. Stack both into one schema ----
    common_cols = [
        "Gender", "Age", "Occupation", "Sleep Duration",
        "Physical Activity Level", "Stress Level", "BMI Category",
        "Blood Pressure", "Heart Rate", "Daily Steps", "Sleep Disorder",
        "Screen Time Hours", "Social Media Hours", "AI Tool Usage Hours",
        "Academic Performance Score", "Sleep Quality Score", "Source",
    ]

    combined = pd.concat(
        [clinical_combined[common_cols], digital_combined[common_cols]],
        ignore_index=True,
    )

    # ---- 4. Final target classes (data-driven thresholds on pooled scores) ----
    q1, q2 = fit_quality_buckets(combined["Sleep Quality Score"])
    combined["Sleep Quality Class"] = combined["Sleep Quality Score"].apply(
        lambda s: quality_class_from_thresholds(s, q1, q2)
    )

    # ---- 5. Clean types ----
    combined["Age"] = combined["Age"].astype(int)
    combined["Heart Rate"] = combined["Heart Rate"].astype(int)
    combined["Daily Steps"] = combined["Daily Steps"].astype(int)
    combined["Screen Time Hours"] = combined["Screen Time Hours"].round(2)
    combined["Social Media Hours"] = combined["Social Media Hours"].round(2)
    combined["AI Tool Usage Hours"] = combined["AI Tool Usage Hours"].round(2)
    combined["Academic Performance Score"] = combined["Academic Performance Score"].astype(int)
    combined["Physical Activity Level"] = combined["Physical Activity Level"].round(1)
    combined["Stress Level"] = combined["Stress Level"].round(1)

    return combined


if __name__ == "__main__":
    combined = build_combined_dataset()
    out_path = os.path.join(SCRIPT_DIR, "combined_sleep_dataset.csv")
    combined.to_csv(out_path, index=False)
    print(f"Combined dataset shape: {combined.shape}")
    print(f"Saved to {out_path}")
    print("\nClass balance:")
    print(combined["Sleep Quality Class"].value_counts())
    print("\nColumns:", list(combined.columns))
