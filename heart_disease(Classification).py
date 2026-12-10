import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from data_loader import load_heart
from sklearn.model_selection import (
    train_test_split, cross_val_score, learning_curve,
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    ConfusionMatrixDisplay, RocCurveDisplay,
)

df = load_heart()

 # check missing values
print("missing values:", df.isnull().sum().sum())
df = df.dropna()

# 1. drop the id column (it has no meaning for prediction)
df = df.drop(columns=["id"])

# 2. convert age from days to years
df["age"] = (df["age"] / 365).round().astype(int)

# 3. remove duplicate rows
print("duplicates:", df.duplicated().sum())
df = df.drop_duplicates()

# [new] keep a copy before removing outliers (used for the boxplots at the end)
df_before = df.copy()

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

# [new] all columns are already numeric, so no encoding is needed
print(df.dtypes)

X = df.drop(columns=["cardio"])
y = df["cardio"]

# [new] check class imbalance
print(y.value_counts(normalize=True))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("train:", X_train.shape, "test:", X_test.shape)

# [new] feature selection (top 8 features by ANOVA F-score)
selector = SelectKBest(f_classif, k=8).fit(X_train, y_train)
scores = pd.Series(selector.scores_, index=X.columns).sort_values()

selected = X.columns[selector.get_support()].tolist()
print("selected features:", selected)

# [new] compare models (scaled, limited depth to reduce overfitting, balanced classes)
models = {
    "Random Forest (tuned)": make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=20,
            class_weight="balanced", random_state=42,
        ),
    ),
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    ),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
}

rows = {}
for name, m in models.items():
    cv_acc = cross_val_score(m, X_train[selected], y_train, cv=5).mean()
    m.fit(X_train[selected], y_train)
    rows[name] = {
        "CV acc": cv_acc,
        "train acc": m.score(X_train[selected], y_train),
        "test acc": m.score(X_test[selected], y_test),
        "ROC-AUC": roc_auc_score(y_test, m.predict_proba(X_test[selected])[:, 1]),
    }
print(pd.DataFrame(rows).T.round(3))

# final model: the tuned Random Forest on the selected features
model = models["Random Forest (tuned)"]
y_pred = model.predict(X_test[selected])
y_prob = model.predict_proba(X_test[selected])[:, 1]

print("first 10 predictions:", y_pred[:10].tolist())
print("first 10 actual:     ", y_test[:10].tolist())

print("Accuracy :", round(accuracy_score(y_test, y_pred), 3))
print("Precision:", round(precision_score(y_test, y_pred), 3))
print("Recall   :", round(recall_score(y_test, y_pred), 3))
print("F1       :", round(f1_score(y_test, y_pred), 3))
print("ROC-AUC  :", round(roc_auc_score(y_test, y_prob), 3))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

new_patient = pd.DataFrame([{
    "age": 55, "gender": 1, "height": 165, "weight": 85,
    "ap_hi": 150, "ap_lo": 95, "cholesterol": 3, "gluc": 1,
    "smoke": 0, "alco": 0, "active": 0,
}])

result = model.predict(new_patient[selected])[0]
prob = model.predict_proba(new_patient[selected])[0][1]
print("Prediction:", "Has heart disease" if result == 1 else "No heart disease")
print("Probability:", round(prob, 2))

# [new] second patient (healthy profile)
new_patient2 = pd.DataFrame([{
    "age": 30, "gender": 2, "height": 178, "weight": 70,
    "ap_hi": 115, "ap_lo": 75, "cholesterol": 1, "gluc": 1,
    "smoke": 0, "alco": 0, "active": 1,
}])

result2 = model.predict(new_patient2[selected])[0]
prob2 = model.predict_proba(new_patient2[selected])[0][1]
print("Prediction:", "Has heart disease" if result2 == 1 else "No heart disease")
print("Probability:", round(prob2, 2))

# mn awwel hena m4 mohem
# ==================== Visualizations ====================

#  boxplots before removing outliers
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, col in zip(axes, ["height", "weight", "ap_hi", "ap_lo"]):
    sns.boxplot(y=df_before[col], ax=ax)
    ax.set_title(col)
plt.suptitle("Outliers before cleaning")
plt.tight_layout()
plt.show()

#  EDA: feature distributions
df[["age", "height", "weight", "ap_hi", "ap_lo"]].hist(bins=30, figsize=(12, 6))
plt.suptitle("Feature distributions")
plt.tight_layout()
plt.show()

# EDA: features vs target
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["cholesterol", "gluc", "smoke"]):
    sns.countplot(x=col, hue="cardio", data=df, ax=ax)
    ax.set_title(f"{col} vs cardio")
plt.tight_layout()
plt.show()

# correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# [new] target distribution
sns.countplot(x=y)
plt.title("Target distribution")
plt.show()

# [new] feature scores
scores.plot(kind="barh", figsize=(8, 5), title="Feature scores (F-score)")
plt.show()

# confusion matrix and ROC curve
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=axes[0])
axes[0].set_title("Confusion Matrix")
RocCurveDisplay.from_predictions(y_test, y_prob, ax=axes[1])
axes[1].set_title("ROC Curve")
plt.tight_layout()
plt.show()

# predicted vs actual
comp = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred})

pd.DataFrame({
    "Actual": comp["Actual"].value_counts(),
    "Predicted": comp["Predicted"].value_counts(),
}).plot(kind="bar", figsize=(6, 4))
plt.title("Actual vs Predicted counts")
plt.xticks(rotation=0)
plt.show()

plt.figure(figsize=(12, 4))
plt.plot(comp["Actual"][:50].values, "o-", label="Actual")
plt.plot(comp["Predicted"][:50].values, "x--", label="Predicted")
plt.title("Actual vs Predicted (first 50 samples)")
plt.legend()
plt.show()

# learning curve (train vs validation)
sizes, train_sc, val_sc = learning_curve(
    model, X_train[selected], y_train, cv=5,
    train_sizes=np.linspace(0.1, 1.0, 5), n_jobs=-1,
)
plt.plot(sizes, train_sc.mean(axis=1), "o-", label="Train")
plt.plot(sizes, val_sc.mean(axis=1), "o-", label="Validation")
plt.title("Learning Curve")
plt.xlabel("Training size")
plt.ylabel("Accuracy")
plt.legend()
plt.show()
