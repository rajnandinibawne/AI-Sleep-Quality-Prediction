# import pandas as pd
# import joblib
# from sklearn.preprocessing import LabelEncoder, StandardScaler
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.metrics import classification_report

# # Load dataset
# df = pd.read_csv("sleeping_data.csv")

# # Clean string columns
# for col in df.select_dtypes(include='object').columns:
#     df[col] = df[col].astype(str).str.strip()

# # Convert numeric Quality of Sleep into categories
# def convert_quality(val):
#     if val <= 4:
#         return "Poor"
#     elif val <= 7:
#         return "Average"
#     else:
#         return "Good"

# df["SleepQualityClass"] = df["Quality of Sleep"].apply(convert_quality)

# # Feature set
# X = df[[
#     "Gender",
#     "Age",
#     "Occupation",
#     "Sleep Duration",
#     "Physical Activity Level",
#     "Stress Level",
#     "BMI Category",
#     "Blood Pressure",
#     "Heart Rate",
#     "Daily Steps"
# ]]

# # Target
# y = df["SleepQualityClass"]

# # Encode categorical columns
# encoders = {}
# cat_cols = ["Gender", "Occupation", "BMI Category", "Blood Pressure"]
# for col in cat_cols:
#     le = LabelEncoder()
#     X[col] = le.fit_transform(X[col])
#     encoders[col] = le

# # Encode target (Poor, Average, Good)
# le_target = LabelEncoder()
# y = le_target.fit_transform(y)

# # Train-test split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )

# # Scaling
# scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)

# # Train model
# model = RandomForestClassifier(
#     n_estimators=200,
#     class_weight="balanced",
#     random_state=42
# )
# model.fit(X_train_scaled, y_train)

# # Evaluate
# pred = model.predict(X_test_scaled)
# print("\nClassification Report:\n")
# print(classification_report(y_test, pred, target_names=le_target.classes_))

# # Save files
# joblib.dump(model, "model.pkl")
# joblib.dump(scaler, "scaler.pkl")
# joblib.dump(encoders, "encoders.pkl")
# joblib.dump(le_target, "target_encoder.pkl")

# print("\n✅ Model trained and saved successfully!")
# train_model.py
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# Load dataset
df = pd.read_csv("sleeping_data.csv")

# Clean string columns
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].astype(str).str.strip()

# Convert numeric Quality of Sleep into categories
def convert_quality(val):
    if val <= 4:
        return "Poor"
    elif val <= 7:
        return "Average"
    else:
        return "Good"

df["SleepQualityClass"] = df["Quality of Sleep"].apply(convert_quality)

# Feature set
X = df[[
    "Gender",
    "Age",
    "Occupation",
    "Sleep Duration",
    "Physical Activity Level",
    "Stress Level",
    "BMI Category",
    "Blood Pressure",
    "Heart Rate",
    "Daily Steps"
]].copy()

# Target
y = df["SleepQualityClass"].copy()

# Encode categorical columns
encoders = {}
cat_cols = ["Gender", "Occupation", "BMI Category", "Blood Pressure"]
for col in cat_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = le

# Encode target (Poor, Average, Good)
le_target = LabelEncoder()
y = le_target.fit_transform(y.astype(str))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42
)
model.fit(X_train_scaled, y_train)

# Evaluate
pred = model.predict(X_test_scaled)
print("\nClassification Report:\n")
print(classification_report(y_test, pred, target_names=le_target.classes_))

# Save files
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(encoders, "encoders.pkl")
joblib.dump(le_target, "target_encoder.pkl")

print("\n✅ Model trained and saved successfully!")
