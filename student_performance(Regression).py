# %% 
# # Student Performance Prediction (Regression)
# Predict a student's final exam score from study habits and demographic factors.

# %% 
# ## 1. Imports & Settings

# %%
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

from data_loader import load_student

sns.set_theme(style="whitegrid")
RANDOM_STATE = 42
print("Libraries imported successfully")

# %% 
# ## 2. Dataset Loading

# %%
df = load_student()

print("number of rows:", df.shape[0])
print("number of columns:", df.shape[1])
df.head()

# %% 
# ## 3. Data Understanding

# %%
df.info()

# %%
df.describe()

# %% 
# ### Missing Values Analysis

# %%
missing_values = df.isnull().sum()
missing_summary = pd.DataFrame({
    'Missing Values': missing_values,
    'Missing Percentage': (missing_values / len(df)) * 100
})
missing_summary[missing_summary['Missing Values'] > 0]

# %% 
# ### Duplicate Detection

# %%
print("Number of Duplicate Rows:", df.duplicated().sum())

# %% 
# ### Categorical Features Analysis

# %%
categorical_features = df.select_dtypes(include='object').columns

print("Categorical Columns:", categorical_features.tolist())
print("Number of Categorical Features:", len(categorical_features))

for col in categorical_features:
    print(f"\n--- {col} ---")
    print(df[col].value_counts(dropna=False).to_string())

# %% 
# ## 4. Outlier Detection (IQR method)

# %%
numerical_features = df.select_dtypes(include=np.number).columns.drop('Exam_Score')

Q1 = df[numerical_features].quantile(0.25)
Q3 = df[numerical_features].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers_count = ((df[numerical_features] < lower_bound) | (df[numerical_features] > upper_bound)).sum()

iqr_summary = pd.DataFrame({
    'Q1': Q1, 'Q3': Q3, 'IQR': IQR,
    'Lower Bound': lower_bound, 'Upper Bound': upper_bound,
    'Outliers': outliers_count
})
iqr_summary

# %%
plt.figure(figsize=(14, 6))
sns.boxplot(data=df[numerical_features])
plt.title("Boxplot of Numerical Features")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# %%
for col in ['Hours_Studied', 'Tutoring_Sessions']:
    print(f"\n--- {col} ---")
    print("Values below lower bound:")
    print(df[df[col] < lower_bound[col]][col].value_counts().sort_index().to_string())
    print("Values above upper bound:")
    print(df[df[col] > upper_bound[col]][col].value_counts().sort_index().to_string())

# %% 
# **Outlier decision**
# 
# - `Tutoring_Sessions` (4 to 8 sessions): flagged by IQR only because most students attend 0-3 sessions. These are valid counts, so they are **kept**.
# - `Hours_Studied` (a few values below 4 or above 36): extreme but possible, so instead of deleting rows they are **winsorized (clipped)** to the IQR bounds. The bounds are computed from the training set only, after the split.
# - `Exam_Score` above 100 is impossible, so those rows are removed in the cleaning step.

# %% 
# ## 5. Data Cleaning

# %%
# 1) Remove duplicates
df_clean = df.drop_duplicates().copy()
print("Rows after removing duplicates:", len(df_clean), "| removed:", len(df) - len(df_clean))

# 2) Remove impossible exam scores (must be between 0 and 100)
print("Invalid Exam Scores:", (~df_clean['Exam_Score'].between(0, 100)).sum())
df_clean = df_clean[df_clean['Exam_Score'].between(0, 100)].copy()
print("Shape after cleaning:", df_clean.shape)

# %% 
# ## 6. Features and Target Separation

# %%
x = df_clean.drop('Exam_Score', axis=1)
y = df_clean['Exam_Score']

print("Features Shape:", x.shape)
print("Target Shape:", y.shape)

# %% 
# The target `Exam_Score` is already numeric, so it does not need encoding. Class imbalance handling is **not applicable** to regression because the target is continuous (it is only relevant for classification).

# %% 
# ## 7. Train-Test Split (80/20)

# %%
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=RANDOM_STATE
)
x_train, x_test = x_train.copy(), x_test.copy()

print("X_train:", x_train.shape)
print("X_test:", x_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# %% 
# All the steps below learn their values (bounds, modes, scaling parameters) from the **training set only** and then apply them to the test set, to avoid data leakage.

# %% 
# ## 8. Outlier Handling (Hours_Studied)

# %%
q1, q3 = x_train['Hours_Studied'].quantile([0.25, 0.75])
hours_lo = q1 - 1.5 * (q3 - q1)
hours_hi = q3 + 1.5 * (q3 - q1)

changed = ((x_train['Hours_Studied'] < hours_lo) | (x_train['Hours_Studied'] > hours_hi)).sum()
x_train['Hours_Studied'] = x_train['Hours_Studied'].clip(hours_lo, hours_hi)
x_test['Hours_Studied'] = x_test['Hours_Studied'].clip(hours_lo, hours_hi)

print(f"Bounds: [{hours_lo}, {hours_hi}] | train values clipped: {changed}")

# %% 
# ## 9. Missing Values Imputation (mode, learned from train)

# %%
missing_cols = ['Teacher_Quality', 'Parental_Education_Level', 'Distance_from_Home']

imputation_values = {col: x_train[col].mode()[0] for col in missing_cols}
print("Imputation values:", imputation_values)

for col in missing_cols:
    x_train[col] = x_train[col].fillna(imputation_values[col])
    x_test[col] = x_test[col].fillna(imputation_values[col])

print("\nMissing values in train:", x_train.isnull().sum().sum())
print("Missing values in test :", x_test.isnull().sum().sum())

# %% 
# ## 10. Categorical Encoding

# %% 
# Features with a natural order (Low < Medium < High) use **ordinal encoding**, and Yes/No style features use **binary encoding**.

# %%
ordinal_mappings = {
    'Parental_Involvement': {'Low': 0, 'Medium': 1, 'High': 2},
    'Access_to_Resources': {'Low': 0, 'Medium': 1, 'High': 2},
    'Motivation_Level': {'Low': 0, 'Medium': 1, 'High': 2},
    'Family_Income': {'Low': 0, 'Medium': 1, 'High': 2},
    'Teacher_Quality': {'Low': 0, 'Medium': 1, 'High': 2},
    'Peer_Influence': {'Negative': 0, 'Neutral': 1, 'Positive': 2},
    'Parental_Education_Level': {'High School': 0, 'College': 1, 'Postgraduate': 2},
    'Distance_from_Home': {'Near': 0, 'Moderate': 1, 'Far': 2},
}
binary_mappings = {
    'Extracurricular_Activities': {'No': 0, 'Yes': 1},
    'Internet_Access': {'No': 0, 'Yes': 1},
    'Learning_Disabilities': {'No': 0, 'Yes': 1},
    'School_Type': {'Public': 0, 'Private': 1},
    'Gender': {'Female': 0, 'Male': 1},
}
all_mappings = {**ordinal_mappings, **binary_mappings}


def encode(frame):
    out = frame.copy()
    for col, mapping in all_mappings.items():
        out[col] = out[col].map(mapping)
    return out


x_train_encoded = encode(x_train)
x_test_encoded = encode(x_test)

print("Remaining categorical columns:", x_train_encoded.select_dtypes(include='object').columns.tolist())
print("Missing values after encoding (train/test):",
      x_train_encoded.isnull().sum().sum(), "/", x_test_encoded.isnull().sum().sum())

# %% 
# ## 11. Feature Scaling (StandardScaler)

# %%
numeric_features = ['Hours_Studied', 'Attendance', 'Sleep_Hours',
                    'Previous_Scores', 'Tutoring_Sessions', 'Physical_Activity']

scaler = StandardScaler()

x_train_scaled = x_train_encoded.copy()
x_test_scaled = x_test_encoded.copy()
x_train_scaled[numeric_features] = scaler.fit_transform(x_train_encoded[numeric_features])
x_test_scaled[numeric_features] = scaler.transform(x_test_encoded[numeric_features])

x_train_scaled.head()

# %% 
# ### Final Data Validation

# %%
print("Training Features Shape:", x_train_scaled.shape)
print("Testing Features Shape :", x_test_scaled.shape)
print("Missing Values in Training:", x_train_scaled.isnull().sum().sum())
print("Missing Values in Testing :", x_test_scaled.isnull().sum().sum())
print("Training Target Shape:", y_train.shape)
print("Testing Target Shape :", y_test.shape)

# %% 
# ## 12. Exploratory Visualizations

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(df_clean['Exam_Score'], bins=30, kde=True, ax=ax[0])
ax[0].set_title('Distribution of Exam Scores')
ax[0].set_xlabel('Exam Score')
ax[0].set_ylabel('Number of Students')
sns.boxplot(x=df_clean['Exam_Score'], ax=ax[1])
ax[1].set_title('Boxplot of Exam Scores')
ax[1].set_xlabel('Exam Score')
plt.tight_layout()
plt.show()

# %% 
# ### Correlation Heatmap (all features after encoding, training set)

# %%
corr_df = x_train_encoded.copy()
corr_df['Exam_Score'] = y_train

plt.figure(figsize=(16, 12))
sns.heatmap(corr_df.corr(), annot=True, fmt='.2f', cmap='coolwarm', annot_kws={'size': 7})
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()

print("Correlation with Exam_Score:")
print(corr_df.corr()['Exam_Score'].drop('Exam_Score').sort_values(ascending=False).round(3).to_string())

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
sns.scatterplot(data=df_clean, x='Hours_Studied', y='Exam_Score', alpha=0.5, ax=ax[0])
ax[0].set_title('Study Hours vs Exam Score')
sns.scatterplot(data=df_clean, x='Attendance', y='Exam_Score', alpha=0.5, ax=ax[1])
ax[1].set_title('Attendance vs Exam Score')
plt.tight_layout()
plt.show()

# %%
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for a, col in zip(ax, ['Parental_Involvement', 'Motivation_Level', 'Teacher_Quality']):
    sns.boxplot(data=df_clean, x=col, y='Exam_Score', order=['Low', 'Medium', 'High'], ax=a)
    a.set_title(f'{col} vs Exam Score')
plt.tight_layout()
plt.show()

# %% 
# ## 13. Regression Modeling

# %%
results = []


def evaluate(name, y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f"{name}\n  MSE : {mse:.4f}\n  RMSE: {rmse:.4f}\n  R2  : {r2:.4f}")
    results.append({'Model': name, 'MSE': mse, 'RMSE': rmse, 'R2 Score': r2})
    return r2


def plot_actual_vs_predicted(y_true, y_pred, title):
    plt.figure(figsize=(8, 5))
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
    plt.xlabel('Actual Exam Scores')
    plt.ylabel('Predicted Exam Scores')
    plt.title(title)
    plt.show()


def predictions_table(y_true, y_pred):
    return pd.DataFrame({'Actual Exam Score': y_true.values,
                         'Predicted Exam Score': np.round(y_pred, 2)}).head(10)

# %% 
# ### 13.1 Linear Regression

# %%
linear_model = LinearRegression()
linear_model.fit(x_train_scaled, y_train)
y_pred = linear_model.predict(x_test_scaled)

linear_r2 = evaluate("Linear Regression", y_test, y_pred)
predictions_table(y_test, y_pred)

# %%
plot_actual_vs_predicted(y_test, y_pred, 'Linear Regression: Actual vs Predicted Exam Scores')

# %% 
# ### 13.2 Random Forest Regression (default)

# %%
rf_model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
rf_model.fit(x_train_scaled, y_train)
rf_pred = rf_model.predict(x_test_scaled)

rf_r2 = evaluate("Random Forest (default)", y_test, rf_pred)
predictions_table(y_test, rf_pred)

# %%
plot_actual_vs_predicted(y_test, rf_pred, 'Random Forest: Actual vs Predicted Exam Scores')

# %% 
# ### 13.3 Decision Tree Regression (default)
# Without a depth limit the tree memorizes the training data (overfitting), which explains its low test R².

# %%
dt_model = DecisionTreeRegressor(random_state=RANDOM_STATE)
dt_model.fit(x_train_scaled, y_train)
dt_pred = dt_model.predict(x_test_scaled)

print("Train R2:", round(dt_model.score(x_train_scaled, y_train), 4))
dt_r2 = evaluate("Decision Tree (default)", y_test, dt_pred)
predictions_table(y_test, dt_pred)

# %%
plot_actual_vs_predicted(y_test, dt_pred, 'Decision Tree: Actual vs Predicted Exam Scores')

# %% 
# ### 13.4 Hyperparameter Tuning (GridSearchCV, 5-fold cross-validation on the training set)

# %%
dt_grid = GridSearchCV(
    DecisionTreeRegressor(random_state=RANDOM_STATE),
    {'max_depth': [3, 5, 7, 10], 'min_samples_leaf': [5, 10, 20]},
    cv=5, scoring='r2', n_jobs=-1
)
dt_grid.fit(x_train_scaled, y_train)
dt_best = dt_grid.best_estimator_
print("Decision Tree best params:", dt_grid.best_params_)
dt_best_pred = dt_best.predict(x_test_scaled)
evaluate("Decision Tree (tuned)", y_test, dt_best_pred)

rf_grid = GridSearchCV(
    RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    {'max_depth': [5, 10, None], 'min_samples_leaf': [1, 5, 10]},
    cv=5, scoring='r2', n_jobs=1
)
rf_grid.fit(x_train_scaled, y_train)
rf_best = rf_grid.best_estimator_
print("\nRandom Forest best params:", rf_grid.best_params_)
rf_best_pred = rf_best.predict(x_test_scaled)
evaluate("Random Forest (tuned)", y_test, rf_best_pred)

# %%
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for a, pred, title in zip(ax, [rf_best_pred, dt_best_pred],
                          ['Random Forest (tuned)', 'Decision Tree (tuned)']):
    a.scatter(y_test, pred, alpha=0.5)
    a.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    a.set_xlabel('Actual Exam Scores')
    a.set_ylabel('Predicted Exam Scores')
    a.set_title(f'{title}: Actual vs Predicted')
plt.tight_layout()
plt.show()

# %% 
# ## 14. Models Performance Comparison

# %%
results_df = pd.DataFrame(results).round(4)
results_df

# %%
plt.figure(figsize=(10, 5))
bars = plt.bar(results_df['Model'], results_df['R2 Score'],
               color=['green', 'orange', 'red', 'tomato', 'gold'])
for i, v in enumerate(results_df['R2 Score']):
    plt.text(i, max(v, 0) + 0.02, f"{v:.2f}", ha='center')
plt.xlabel('Regression Models')
plt.ylabel('R² Score')
plt.title('Regression Models Performance Comparison')
plt.xticks(rotation=15)
plt.ylim(0, 1)
plt.tight_layout()
plt.show()

# %%
best = results_df.loc[results_df['R2 Score'].idxmax()]
print(f"Best model: {best['Model']} (R2 = {best['R2 Score']:.4f}, RMSE = {best['RMSE']:.4f})")

# %% 
# ## 15. Feature Importance (Random Forest)

# %%
feature_importance = pd.Series(
    rf_model.feature_importances_, index=x_train_scaled.columns
).sort_values(ascending=True)

plt.figure(figsize=(10, 7))
feature_importance.plot(kind='barh')
plt.xlabel('Importance Score')
plt.ylabel('Features')
plt.title('Random Forest Feature Importance')
plt.tight_layout()
plt.show()

# %% 
# ## 16. Feature Selection
# Keep the 10 most important features (from the Random Forest) and check whether Linear Regression still performs as well.

# %%
top_features = feature_importance.sort_values(ascending=False).head(10).index.tolist()
print("Selected features:", top_features)

lr_sel = LinearRegression().fit(x_train_scaled[top_features], y_train)
pred_sel = lr_sel.predict(x_test_scaled[top_features])

mse_sel = mean_squared_error(y_test, pred_sel)
r2_sel = r2_score(y_test, pred_sel)
print(f"\nSelected 10 features -> MSE: {mse_sel:.4f} | RMSE: {np.sqrt(mse_sel):.4f} | R2: {r2_sel:.4f}")
print(f"All 19 features      -> R2: {linear_r2:.4f}")

if r2_sel < linear_r2:
    print("\nDecision: feature selection reduced performance, so ALL features are kept for the final models.")
else:
    print("\nDecision: the reduced feature set performs as well, so it can replace the full set.")

# %% 
# ## 17. Predicting Exam Scores for New Students

# %%
final_models = {
    'Linear Regression': linear_model,
    'Random Forest (tuned)': rf_best,
    'Decision Tree (tuned)': dt_best,
}


def predict_student(student_df):
    """Apply the same preprocessing as training (clip -> encode -> scale) and predict with every model."""
    s = student_df.copy()
    s['Hours_Studied'] = s['Hours_Studied'].clip(hours_lo, hours_hi)
    s = encode(s)
    s[numeric_features] = scaler.transform(s[numeric_features])
    s = s[x_train_scaled.columns]
    return {name: round(float(model.predict(s)[0]), 2) for name, model in final_models.items()}

# %% 
# ### Strong student

# %%
new_student = pd.DataFrame([{
    'Hours_Studied': 25, 'Attendance': 90,
    'Parental_Involvement': 'High', 'Access_to_Resources': 'High',
    'Extracurricular_Activities': 'Yes', 'Sleep_Hours': 8, 'Previous_Scores': 85,
    'Motivation_Level': 'High', 'Internet_Access': 'Yes', 'Tutoring_Sessions': 2,
    'Family_Income': 'Medium', 'Teacher_Quality': 'High', 'School_Type': 'Public',
    'Peer_Influence': 'Positive', 'Physical_Activity': 4, 'Learning_Disabilities': 'No',
    'Parental_Education_Level': 'College', 'Distance_from_Home': 'Near', 'Gender': 'Female'
}])
print("Predicted Exam Scores:", predict_student(new_student))
new_student

# %% 
# ### Weak student

# %%
weak_student = new_student.copy()
weak_student['Hours_Studied'] = 8
weak_student['Attendance'] = 65
weak_student['Previous_Scores'] = 55
weak_student['Parental_Involvement'] = 'Low'
weak_student['Motivation_Level'] = 'Low'
weak_student['Access_to_Resources'] = 'Low'
print("Predicted Exam Scores:", predict_student(weak_student))
weak_student


# %%
comparison = pd.DataFrame({
    'Strong student': predict_student(new_student),
    'Weak student': predict_student(weak_student),
})
comparison


