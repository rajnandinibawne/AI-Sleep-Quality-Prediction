from flask import Flask, render_template, request, redirect, session
from flask_sqlalchemy import SQLAlchemy
import joblib, os, pandas as pd

app = Flask(__name__)
app.secret_key = "secret"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# DATABASE
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(BASE_DIR, 'database.db')
db = SQLAlchemy(app)

# LOAD MODELS
model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
encoders = joblib.load(os.path.join(BASE_DIR, "encoders.pkl"))
le_target = joblib.load(os.path.join(BASE_DIR, "target_encoder.pkl"))

# TABLES
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100))
    password = db.Column(db.String(100))

class History(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer)
    result = db.Column(db.String(100))


# ---------------- AUTH ----------------
@app.route('/')
def home():
    return render_template("login.html")

@app.route('/signup', methods=['GET','POST'])
def signup():
    if request.method == 'POST':
        user = User(username=request.form['username'],
                    password=request.form['password'])
        db.session.add(user)
        db.session.commit()
        return redirect('/')
    return render_template("signup.html")

@app.route('/login', methods=['POST'])
def login():
    user = User.query.filter_by(
        username=request.form['username'],
        password=request.form['password']
    ).first()

    if user:
        session['user'] = user.id
        return redirect('/home')
    return "Invalid login"


@app.route('/logout')
def logout():
    session.clear()
    return redirect('/')


# ---------------- MAIN PAGES ----------------
@app.route('/home')
def homepage():
    return render_template("home.html")

@app.route('/start')
def start():
    return render_template("index.html")

@app.route('/profile')
def profile():
    return render_template("profile.html")

@app.route('/history')
def history():
    user_id = session.get('user')
    if not user_id:
        return redirect('/')

    data = History.query.filter_by(user_id=user_id).all()
    return render_template("history.html", data=data)


# ---------------- RECOMMENDATIONS ----------------
def generate_recommendations(data):
    rec = []

    if data["Sleep Duration"] < 6:
        rec.append("Increase sleep to 7-8 hours")

    if data["Stress Level"] > 7:
        rec.append("Reduce stress using meditation")

    if data["Daily Steps"] < 5000:
        rec.append("Walk more (8000 steps)")

    if data["Heart Rate"] > 100:
        rec.append("Consult doctor for heart rate")

    if not rec:
        rec.append("Great lifestyle!")

    return rec


# ---------------- PREDICTION ----------------
@app.route('/predict', methods=['POST'])
def predict():
    data = {
        "Gender": request.form.get("Gender"),
        "Age": float(request.form.get("Age")),
        "Occupation": request.form.get("Occupation"),
        "Sleep Duration": float(request.form.get("SleepDuration")),
        "Physical Activity Level": float(request.form.get("PhysicalActivity")),
        "Stress Level": float(request.form.get("StressLevel")),
        "BMI Category": request.form.get("BMICategory"),
        "Blood Pressure": request.form.get("BloodPressure"),
        "Heart Rate": float(request.form.get("HeartRate")),
        "Daily Steps": float(request.form.get("DailySteps"))
    }

    df = pd.DataFrame([data])

    for col in encoders:
        df[col] = encoders[col].transform(df[col])

    df = scaler.transform(df)

    pred = model.predict(df)
    result = le_target.inverse_transform(pred)[0]

    # Save history
    new = History(user_id=session['user'], result=result)
    db.session.add(new)
    db.session.commit()

    rec = generate_recommendations(data)

    return render_template("dashboard.html",
                           prediction=result,
                           recommendations=rec)


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)