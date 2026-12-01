from data_loader import load_heart

df = load_heart()

# 1. drop the id column (it has no meaning for prediction)
df = df.drop(columns=["id"])

# 2. convert age from days to years
df["age"] = (df["age"] / 365).round().astype(int)

# 3. remove duplicate rows
print("duplicates:", df.duplicated().sum())
df = df.drop_duplicates()

# 4. remove unrealistic values (data entry errors)
df = df[
    (df["ap_hi"].between(70, 250))
    & (df["ap_lo"].between(40, 150))
    & (df["ap_hi"] > df["ap_lo"])
    & (df["height"].between(120, 220))
    & (df["weight"].between(30, 200))
]
print("after removing outliers:", df.shape)

print(df.describe())
print(df[["height", "weight", "ap_hi", "ap_lo"]].describe().T)
from sklearn.model_selection import train_test_split

X = df.drop(columns=["cardio"])
y = df["cardio"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("train:", X_train.shape, "test:", X_test.shape)
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("first 10 predictions:", list(y_pred[:10]))
print("first 10 actual:     ", list(y_test[:10]))
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)

y_prob = model.predict_proba(X_test)[:, 1]

print("Accuracy :", round(accuracy_score(y_test, y_pred), 3))
print("Precision:", round(precision_score(y_test, y_pred), 3))
print("Recall   :", round(recall_score(y_test, y_pred), 3))
print("F1       :", round(f1_score(y_test, y_pred), 3))
print("ROC-AUC  :", round(roc_auc_score(y_test, y_prob), 3))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=axes[0])
axes[0].set_title("Confusion Matrix")
RocCurveDisplay.from_predictions(y_test, y_prob, ax=axes[1])
axes[1].set_title("ROC Curve")
plt.tight_layout()
plt.show()
import pandas as pd

new_patient = pd.DataFrame([{
    "age": 55, "gender": 1, "height": 165, "weight": 85,
    "ap_hi": 150, "ap_lo": 95, "cholesterol": 3, "gluc": 1,
    "smoke": 0, "alco": 0, "active": 0,
}])

result = model.predict(new_patient[X.columns])[0]
prob = model.predict_proba(new_patient[X.columns])[0][1]
print("Prediction:", "Has heart disease" if result == 1 else "No heart disease")
print("Probability:", round(prob, 2))