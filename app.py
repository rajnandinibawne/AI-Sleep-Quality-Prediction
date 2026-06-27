"""
app.py
------
Sleep Analyzer — Flask application.

Flow:
  /            -> login page
  /signup      -> create account (hashed passwords)
  /login       -> authenticate, start session
  /home        -> landing page
  /start       -> combined input form (clinical fields + digital wellbeing fields)
  /predict     -> runs the trained model, saves history, shows dashboard
  /profile     -> quick-add manual sleep log + recent entries
  /history     -> full history of past predictions
  /logout      -> clear session

ML: RandomForestClassifier trained on the combined dataset (see
train_model.py), loaded once at startup via joblib.
"""

import os
import joblib
import pandas as pd
from flask import Flask, render_template, request, redirect, session, flash
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash

from utils.recommendations import generate_recommendations, recommendations_to_strings

# ---------------- CONFIG ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-only-fallback-key-change-me")

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(BASE_DIR, "database.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)


# ---------------- LOAD ML ARTIFACTS ----------------
def load_artifacts():
    required = [
        "model.pkl", "scaler.pkl", "encoders.pkl",
        "target_encoder.pkl", "feature_names.pkl", "feature_importances.pkl",
    ]
    missing = [f for f in required if not os.path.exists(os.path.join(MODELS_DIR, f))]
    if missing:
        raise FileNotFoundError(
            f"Missing model artifact(s) in /models: {missing}. "
            f"Run `python data/merge_datasets.py` then `python train_model.py` first."
        )
    return (
        joblib.load(os.path.join(MODELS_DIR, "model.pkl")),
        joblib.load(os.path.join(MODELS_DIR, "scaler.pkl")),
        joblib.load(os.path.join(MODELS_DIR, "encoders.pkl")),
        joblib.load(os.path.join(MODELS_DIR, "target_encoder.pkl")),
        joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl")),
        joblib.load(os.path.join(MODELS_DIR, "feature_importances.pkl")),
    )


model, scaler, encoders, target_encoder, FEATURE_ORDER, FEATURE_IMPORTANCES = load_artifacts()


# ---------------- DATABASE MODELS ----------------
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, server_default=db.func.now())

    def set_password(self, raw_password):
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password):
        return check_password_hash(self.password_hash, raw_password)


class SleepEntry(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, nullable=False)
    date = db.Column(db.DateTime, server_default=db.func.now())

    sleep_duration = db.Column(db.Float)
    stress = db.Column(db.Float)
    steps = db.Column(db.Integer)
    screen_time = db.Column(db.Float)
    social_media = db.Column(db.Float)
    result = db.Column(db.String(100))


# ---------------- HELPERS ----------------
def login_required_redirect():
    if not session.get("user"):
        return redirect("/")
    return None


def safe_transform(col_name, value):
    """Encode a categorical value, falling back to the most frequent
    trained class if the value was never seen during training (instead
    of crashing the request)."""
    le = encoders[col_name]
    if value in le.classes_:
        return le.transform([value])[0]
    fallback = le.classes_[0]
    return le.transform([fallback])[0]


def bucket_blood_pressure(raw_value):
    """Collapses arbitrary BP strings into one of the categories the
    model was trained on, instead of requiring an exact string match
    against 25 raw training values."""
    if raw_value in ("High", "140/100"):
        return "High"
    if raw_value == "Low":
        return "Low"
    try:
        systolic = int(str(raw_value).split("/")[0])
    except (ValueError, IndexError):
        return encoders["Blood Pressure"].classes_[0]
    if systolic >= 140:
        return "High" if "High" in encoders["Blood Pressure"].classes_ else encoders["Blood Pressure"].classes_[0]
    if systolic <= 110:
        return "Low" if "Low" in encoders["Blood Pressure"].classes_ else encoders["Blood Pressure"].classes_[0]
    # otherwise return the closest known training value by systolic distance
    known = encoders["Blood Pressure"].classes_
    numeric_known = [k for k in known if "/" in k]
    if not numeric_known:
        return known[0]
    closest = min(numeric_known, key=lambda k: abs(int(k.split("/")[0]) - systolic))
    return closest


def validate_inputs(data):
    """Server-side range checks; HTML min/max can be bypassed."""
    errors = []
    if not (1 <= data["Age"] <= 120):
        errors.append("Age must be between 1 and 120.")
    if not (0 <= data["Sleep Duration"] <= 24):
        errors.append("Sleep Duration must be between 0 and 24 hours.")
    if not (0 <= data["Stress Level"] <= 10):
        errors.append("Stress Level must be between 0 and 10.")
    if not (0 <= data["Physical Activity Level"] <= 10):
        errors.append("Physical Activity Level must be between 0 and 10.")
    if not (0 <= data["Heart Rate"] <= 250):
        errors.append("Heart Rate must be a realistic value (0-250 bpm).")
    if not (0 <= data["Daily Steps"] <= 100000):
        errors.append("Daily Steps must be between 0 and 100000.")
    if not (0 <= data["Screen Time Hours"] <= 24):
        errors.append("Screen Time must be between 0 and 24 hours.")
    if not (0 <= data["Social Media Hours"] <= 24):
        errors.append("Social Media Hours must be between 0 and 24 hours.")
    if not (0 <= data["AI Tool Usage Hours"] <= 24):
        errors.append("AI Tool Usage Hours must be between 0 and 24 hours.")
    return errors


# ---------------- AUTH ----------------
@app.route("/")
def home():
    if session.get("user"):
        return redirect("/home")
    return render_template("login.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]

        if not username or not password:
            flash("Username and password are required.")
            return render_template("signup.html")

        if User.query.filter_by(username=username).first():
            flash("Username already taken.")
            return render_template("signup.html")

        user = User(username=username)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        return redirect("/")
    return render_template("signup.html")


@app.route("/login", methods=["POST"])
def login():
    username = request.form["username"].strip()
    password = request.form["password"]

    user = User.query.filter_by(username=username).first()
    if user and user.check_password(password):
        session["user"] = user.id
        session["username"] = user.username
        return redirect("/home")
    return render_template("login.html", error="Invalid username or password")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")


# ---------------- MAIN PAGES ----------------
@app.route("/home")
def homepage():
    redirect_resp = login_required_redirect()
    if redirect_resp:
        return redirect_resp
    return render_template("home.html")


@app.route("/start")
def start():
    redirect_resp = login_required_redirect()
    if redirect_resp:
        return redirect_resp
    return render_template("index.html")


@app.route("/profile")
def profile():
    redirect_resp = login_required_redirect()
    if redirect_resp:
        return redirect_resp

    user = User.query.get(session["user"])
    records = (
        SleepEntry.query.filter_by(user_id=user.id)
        .order_by(SleepEntry.date.desc())
        .limit(10)
        .all()
    )

    sleep_values = [r.sleep_duration for r in records if r.sleep_duration is not None]
    stress_values = [r.stress for r in records if r.stress is not None]
    avg_sleep = round(sum(sleep_values) / len(sleep_values), 1) if sleep_values else "N/A"
    avg_stress = round(sum(stress_values) / len(stress_values), 1) if stress_values else "N/A"

    return render_template(
        "profile.html", user=user, data=records, avg_sleep=avg_sleep, avg_stress=avg_stress
    )


@app.route("/add_data", methods=["POST"])
def add_data():
    """Quick-add form on the profile page for logging a manual entry
    without going through the full prediction form."""
    redirect_resp = login_required_redirect()
    if redirect_resp:
        return redirect_resp

    try:
        entry = SleepEntry(
            user_id=session["user"],
            sleep_duration=float(request.form.get("sleep", 0)),
            stress=float(request.form.get("stress", 0)),
            steps=int(float(request.form.get("steps", 0))),
            result="Manual entry",
        )
        db.session.add(entry)
        db.session.commit()
    except (ValueError, TypeError):
        flash("Please enter valid numeric values.")

    return redirect("/profile")


@app.route("/history")
def history():
    redirect_resp = login_required_redirect()
    if redirect_resp:
        return redirect_resp

    records = (
        SleepEntry.query.filter_by(user_id=session["user"])
        .order_by(SleepEntry.date.desc())
        .all()
    )
    return render_template("history.html", data=records)


# ---------------- PREDICTION ----------------
@app.route("/predict", methods=["POST"])
def predict():
    redirect_resp = login_required_redirect()
    if redirect_resp:
        return redirect_resp

    try:
        raw_bp = request.form.get("BloodPressure")
        data = {
            "Gender": request.form.get("Gender"),
            "Age": float(request.form.get("Age")),
            "Occupation": request.form.get("Occupation"),
            "Sleep Duration": float(request.form.get("SleepDuration")),
            "Physical Activity Level": float(request.form.get("PhysicalActivity")),
            "Stress Level": float(request.form.get("StressLevel")),
            "BMI Category": request.form.get("BMICategory"),
            "Blood Pressure": bucket_blood_pressure(raw_bp),
            "Heart Rate": float(request.form.get("HeartRate")),
            "Daily Steps": float(request.form.get("DailySteps")),
            # ---- Digital wellbeing fields ----
            "Screen Time Hours": float(request.form.get("ScreenTime", 0)),
            "Social Media Hours": float(request.form.get("SocialMedia", 0)),
            "AI Tool Usage Hours": float(request.form.get("AIToolUsage", 0)),
        }
    except (TypeError, ValueError):
        return render_template("index.html", prediction_text="Please fill in all fields with valid values.")

    errors = validate_inputs(data)
    if errors:
        return render_template("index.html", prediction_text=" ".join(errors))

    try:
        df = pd.DataFrame([data])[FEATURE_ORDER]

        for col in encoders:
            df[col] = df[col].apply(lambda v, c=col: safe_transform(c, v))

        scaled = scaler.transform(df)
        pred = model.predict(scaled)
        result = target_encoder.inverse_transform(pred)[0]

        # Confidence / class probabilities for a richer dashboard
        proba = model.predict_proba(scaled)[0]
        proba_by_class = {
            cls: round(float(p) * 100, 1)
            for cls, p in zip(target_encoder.classes_, proba)
        }

        entry = SleepEntry(
            user_id=session["user"],
            sleep_duration=data["Sleep Duration"],
            stress=data["Stress Level"],
            steps=int(data["Daily Steps"]),
            screen_time=data["Screen Time Hours"],
            social_media=data["Social Media Hours"],
            result=result,
        )
        db.session.add(entry)
        db.session.commit()

        flagged = generate_recommendations(data, FEATURE_IMPORTANCES)
        rec = recommendations_to_strings(flagged)

        return render_template(
            "dashboard.html",
            prediction=result,
            proba_by_class=proba_by_class,
            recommendations=rec,
            screen_time=data["Screen Time Hours"],
            social_media=data["Social Media Hours"],
            ai_tool_usage=data["AI Tool Usage Hours"],
        )

    except Exception as exc:
        app.logger.error(f"Prediction failed: {exc}")
        return render_template(
            "index.html",
            prediction_text="Something went wrong while generating your prediction. Please try again.",
        )


# ---------------- ENTRYPOINT ----------------
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)
