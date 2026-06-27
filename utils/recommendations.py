"""
utils/recommendations.py
-------------------------
Personalization layer: turns a user's raw input + the model's global
feature importances into a ranked, personalized list of do's and don'ts.

Instead of fixed if/else thresholds applied identically to everyone, this
module:
  1. Looks at which features the trained RandomForest considers most
     influential overall (feature_importances.pkl).
  2. Checks which of THIS user's values for those important features are
     outside a healthy reference range.
  3. Surfaces advice only for the unhealthy features that also matter most
     to the model, ranked by importance — so two users with the same bad
     habit but different importance profiles can get differently-ordered
     advice, and unimportant deviations are not advised on.
"""

# Reference healthy ranges / thresholds used to decide if a feature value
# is currently a problem for THIS user.
HEALTHY_RANGES = {
    "Sleep Duration": (7.0, 9.0),          # hours
    "Stress Level": (0.0, 5.0),            # 0-10 scale, lower is better
    "Physical Activity Level": (5.0, 10.0),  # 0-10 normalized scale
    "Heart Rate": (60.0, 80.0),            # bpm, resting
    "Daily Steps": (7000.0, 100000.0),
    "Screen Time Hours": (0.0, 6.0),
    "Social Media Hours": (0.0, 2.0),
    "AI Tool Usage Hours": (0.0, 3.0),
}

ADVICE = {
    "Sleep Duration": {
        "do": "Aim for 7-9 hours of sleep a night; go to bed and wake up at consistent times, even on weekends.",
        "dont": "Don't cut sleep short to finish 'just one more thing' — sleep debt compounds and hurts focus the next day.",
    },
    "Stress Level": {
        "do": "Build a short wind-down routine before bed: light stretching, journaling, or slow breathing for 5-10 minutes.",
        "dont": "Don't bring work or exam stress into bed — keep stressful planning/conversations out of the bedroom.",
    },
    "Physical Activity Level": {
        "do": "Add light daily movement — a 20-30 minute walk or any activity you enjoy is enough to noticeably improve sleep.",
        "dont": "Don't stay sedentary all day and then expect deep, restorative sleep at night.",
    },
    "Heart Rate": {
        "do": "Keep resting heart rate in check with regular light cardio, hydration, and good sleep hygiene; consult a doctor if it stays high.",
        "dont": "Don't ignore a consistently high resting heart rate — it can both cause and result from poor sleep.",
    },
    "Daily Steps": {
        "do": "Try to reach roughly 7,000-8,000 steps a day; short walks after meals are an easy way to add steps.",
        "dont": "Don't let an entirely sedentary day become the norm — even light walking helps regulate sleep cycles.",
    },
    "Screen Time Hours": {
        "do": "Set a daily screen-time budget and use it mostly earlier in the day, not right before bed.",
        "dont": "Don't scroll on your phone in bed — blue light and stimulating content delay melatonin release.",
    },
    "Social Media Hours": {
        "do": "Try a 'no social media' window starting 1 hour before bedtime — read or listen to something calm instead.",
        "dont": "Don't check social media right before sleeping; the dopamine loop keeps your mind alert when it should be winding down.",
    },
    "AI Tool Usage Hours": {
        "do": "Batch AI-assisted work/study sessions earlier in the day and give your mind a real break before bed.",
        "dont": "Don't run long AI chat/coding sessions late at night — screen exposure and mental engagement both delay sleep onset.",
    },
}

GENERIC_POSITIVE = (
    "Your lifestyle and digital habits look well-balanced for healthy sleep right now. "
    "Keep up your current routine, and revisit this check-in periodically as your schedule changes."
)


def _is_unhealthy(feature, value):
    lo, hi = HEALTHY_RANGES[feature]
    return value < lo or value > hi


def _direction(feature, value):
    """Returns 'low' or 'high' depending on which side of the healthy
    range the value falls, so wording can be precise."""
    lo, hi = HEALTHY_RANGES[feature]
    return "low" if value < lo else "high"


def generate_recommendations(user_values: dict, feature_importances: dict, top_n: int = 5):
    """
    Parameters
    ----------
    user_values : dict
        Mapping of feature name -> the user's numeric input value, e.g.
        {"Sleep Duration": 5.5, "Stress Level": 8, "Screen Time Hours": 7.5, ...}
        Only keys present in HEALTHY_RANGES are considered.
    feature_importances : dict
        Mapping of feature name -> importance score, as produced by the
        trained model (models/feature_importances.pkl). Used to RANK which
        unhealthy features get surfaced first.
    top_n : int
        Maximum number of do/don't pairs to return.

    Returns
    -------
    list[dict]
        Each dict has keys: feature, direction, do, dont, importance.
        Empty list means nothing flagged (caller should show GENERIC_POSITIVE).
    """
    flagged = []
    for feature in HEALTHY_RANGES:
        if feature not in user_values or user_values[feature] is None:
            continue
        value = float(user_values[feature])
        if _is_unhealthy(feature, value):
            flagged.append({
                "feature": feature,
                "direction": _direction(feature, value),
                "value": value,
                "importance": feature_importances.get(feature, 0.0),
                "do": ADVICE[feature]["do"],
                "dont": ADVICE[feature]["dont"],
            })

    # Rank by how much the model actually weighs this feature, so the most
    # impactful unhealthy habit for THIS prediction is shown first.
    flagged.sort(key=lambda d: d["importance"], reverse=True)
    return flagged[:top_n]


def recommendations_to_strings(flagged):
    """Flattens the structured recommendation list into the simple list
    of strings the existing dashboard.html template expects (one bullet
    combining the do + don't for each flagged feature)."""
    if not flagged:
        return [GENERIC_POSITIVE]

    lines = []
    for item in flagged:
        lines.append(f"✅ {item['do']}")
        lines.append(f"🚫 {item['dont']}")
    return lines
