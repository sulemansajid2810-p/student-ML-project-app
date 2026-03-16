import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score


os.makedirs("model", exist_ok=True)


df = pd.read_csv("data/ai_impact_student_performance_dataset.csv")


df = df.drop(columns=["student_id", "performance_category"])


label_encoders = {}
for col in df.select_dtypes(include="object").columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le


X = df.drop("passed", axis=1)
y = df["passed"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))


joblib.dump(model, "model/student_model.pkl")
joblib.dump(label_encoders, "model/label_encoders.pkl")

print("✅ Model saved successfully in model/ folder")
