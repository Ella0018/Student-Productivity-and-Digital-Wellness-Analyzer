from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("dataset/student_productivity_distraction.csv")

print(data.head())

print("\nDataset Shape:")
print(data.shape)

print("\nColumn Names:")
print(data.columns.tolist())

print("\nDataset Information:")
data.info()

print("\nMissing Values:")
print(data.isnull().sum())

print("\nStatistical Summary:")
print(data.describe())
print("\nAI Tool Usage Frequency:")
print(data["AI_Tool_Usage_Frequency"].value_counts().sort_index())

print("\nStress Level:")
print(data["Stress_Level"].value_counts().sort_index())
# Study Hours Distribution

plt.figure(figsize=(8, 5))

sns.histplot(data["Study_Hours_Per_Week"], bins=15, kde=True)

plt.title("Distribution of Weekly Study Hours")
plt.xlabel("Study Hours Per Week")
plt.ylabel("Number of Students")

plt.show()
# Social Media Usage Distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    data["Social_Media_Hours_Per_Day"],
    bins=15,
    kde=True
)

plt.title("Distribution of Daily Social Media Usage")
plt.xlabel("Social Media Hours Per Day")
plt.ylabel("Number of Students")

plt.tight_layout()
plt.show()
# Sleep Hours Distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    data["Sleep_Hours_Per_Night"],
    bins=15,
    kde=True
)

plt.title("Distribution of Sleep Hours Per Night")
plt.xlabel("Sleep Hours Per Night")
plt.ylabel("Number of Students")

plt.tight_layout()
plt.show()
# GPA Distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    data["GPA"],
    bins=15,
    kde=True
)

plt.title("Distribution of Student GPA")
plt.xlabel("GPA")
plt.ylabel("Number of Students")

plt.tight_layout()
plt.show()
# Stress Level Distribution


plt.figure(figsize=(8, 5))

sns.countplot(
    data=data,
    x="Stress_Level"
)

plt.title("Distribution of Student Stress Levels")
plt.xlabel("Stress Level")
plt.ylabel("Number of Students")

plt.tight_layout()
plt.show()
# AI Tool Usage Distribution
plt.figure(figsize=(8, 5))

sns.countplot(
    data=data,
    x="AI_Tool_Usage_Frequency"
)

plt.title("Distribution of AI Tool Usage Among Students")
plt.xlabel("AI Tool Usage Frequency")
plt.ylabel("Number of Students")

plt.tight_layout()
plt.show()
# Exact AI Tool Usage Frequency Counts

usage_counts = data["AI_Tool_Usage_Frequency"].value_counts().sort_index()

print("\nAI Tool Usage Frequency Counts:")
print(usage_counts)

print("\nTotal Students:", usage_counts.sum())
# Correlation Analysis

correlation_columns = [
    "Study_Hours_Per_Week",
    "Social_Media_Hours_Per_Day",
    "Sleep_Hours_Per_Night",
    "AI_Tool_Usage_Frequency",
    "Stress_Level",
    "GPA"
]

correlation_matrix = data[correlation_columns].corr(
    method="spearman"
)

print("\nFull Correlation Matrix:")
print(correlation_matrix.round(2).to_string())

# Correlation Heatmap
plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1
)

plt.title("Correlation Between Student Productivity Factors")

plt.tight_layout()
plt.show()
# AI Tool Usage vs GPA and Stress Analysis

ai_summary = data.groupby("AI_Tool_Usage_Frequency").agg(
    Student_Count=("AI_Tool_Usage_Frequency", "size"),
    Average_GPA=("GPA", "mean"),
    Average_Stress=("Stress_Level", "mean")
).round(2)

# Replace numerical categories with readable labels
ai_summary.index = ai_summary.index.map({
    0: "Never",
    1: "Rarely",
    2: "Sometimes",
    3: "Frequently"
})

print("\nAI Tool Usage vs GPA and Stress Analysis:")
print(ai_summary.to_string())
# Save Comparison Graphs

output_dir = Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)


# Graph 1: AI Usage vs Average GPA
plt.figure(figsize=(8, 5))

sns.barplot(
    x=ai_summary.index,
    y=ai_summary["Average_GPA"]
)

plt.title("AI Tool Usage vs Average GPA")
plt.xlabel("AI Tool Usage Frequency")
plt.ylabel("Average GPA")
plt.ylim(0, 4)

plt.tight_layout()
plt.savefig(output_dir / "ai_usage_vs_gpa.png", dpi=300)
plt.show()
plt.close()


# Graph 2: AI Usage vs Average Stress
plt.figure(figsize=(8, 5))

sns.barplot(
    x=ai_summary.index,
    y=ai_summary["Average_Stress"]
)

plt.title("AI Tool Usage vs Average Stress")
plt.xlabel("AI Tool Usage Frequency")
plt.ylabel("Average Stress Level")
plt.ylim(0, 10)

plt.tight_layout()
plt.savefig(output_dir / "ai_usage_vs_stress.png", dpi=300)
plt.show()
plt.close()

print("\nComparison graphs saved successfully!")
# Study Hours vs GPA

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=data,
    x="Study_Hours_Per_Week",
    y="GPA",
    alpha=0.4
)

# Add a trend line
sns.regplot(
    data=data,
    x="Study_Hours_Per_Week",
    y="GPA",
    scatter=False,
    ci=None,
    color="red"
)

plt.title("Relationship Between Study Hours and GPA")
plt.xlabel("Study Hours Per Week")
plt.ylabel("GPA")

plt.tight_layout()

plt.savefig(
    "outputs/study_hours_vs_gpa.png",
    dpi=300
)

plt.show()
plt.close()

print("Study Hours vs GPA graph saved successfully!")
# Social Media Usage vs GPA

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=data,
    x="Social_Media_Hours_Per_Day",
    y="GPA",
    alpha=0.4
)

# Add trend line
sns.regplot(
    data=data,
    x="Social_Media_Hours_Per_Day",
    y="GPA",
    scatter=False,
    ci=None,
    color="red"
)

plt.title("Relationship Between Social Media Usage and GPA")
plt.xlabel("Social Media Hours Per Day")
plt.ylabel("GPA")

plt.tight_layout()

plt.savefig(
    "outputs/social_media_vs_gpa.png",
    dpi=300
)

plt.show()
plt.close()

print("Social Media vs GPA graph saved successfully!")
# Compare Pearson and Spearman Correlations

social_gpa_pearson = data["Social_Media_Hours_Per_Day"].corr(
    data["GPA"],
    method="pearson"
)

social_gpa_spearman = data["Social_Media_Hours_Per_Day"].corr(
    data["GPA"],
    method="spearman"
)

print("\nSocial Media Usage vs GPA:")
print("Pearson Correlation:", round(social_gpa_pearson, 2))
print("Spearman Correlation:", round(social_gpa_spearman, 2))
# Sleep Hours vs GPA

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=data,
    x="Sleep_Hours_Per_Night",
    y="GPA",
    alpha=0.4
)

# Add regression trend line
sns.regplot(
    data=data,
    x="Sleep_Hours_Per_Night",
    y="GPA",
    scatter=False,
    ci=None,
    color="red"
)

plt.title("Relationship Between Sleep Hours and GPA")
plt.xlabel("Sleep Hours Per Night")
plt.ylabel("GPA")

plt.tight_layout()

plt.savefig(
    "outputs/sleep_hours_vs_gpa.png",
    dpi=300
)

plt.show()
plt.close()

print("Sleep Hours vs GPA graph saved successfully!")
# Sleep Hours vs Stress Level

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=data,
    x="Sleep_Hours_Per_Night",
    y="Stress_Level",
    alpha=0.4
)

# Add regression trend line
sns.regplot(
    data=data,
    x="Sleep_Hours_Per_Night",
    y="Stress_Level",
    scatter=False,
    ci=None,
    color="red"
)

plt.title("Relationship Between Sleep Hours and Stress Level")
plt.xlabel("Sleep Hours Per Night")
plt.ylabel("Stress Level")

plt.tight_layout()

plt.savefig(
    "outputs/sleep_hours_vs_stress.png",
    dpi=300
)

plt.show()
plt.close()

print("Sleep Hours vs Stress graph saved successfully!")
# Study Hours vs Stress Level

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=data,
    x="Study_Hours_Per_Week",
    y="Stress_Level",
    alpha=0.4
)

# Add regression trend line
sns.regplot(
    data=data,
    x="Study_Hours_Per_Week",
    y="Stress_Level",
    scatter=False,
    ci=None,
    color="red"
)

plt.title("Relationship Between Study Hours and Stress Level")
plt.xlabel("Study Hours Per Week")
plt.ylabel("Stress Level")

plt.tight_layout()

plt.savefig(
    "outputs/study_hours_vs_stress.png",
    dpi=300
)

plt.show()
plt.close()

print("Study Hours vs Stress graph saved successfully!")
# AI Tool Usage vs GPA

plt.figure(figsize=(9, 6))

sns.stripplot(
    data=data,
    x="AI_Tool_Usage_Frequency",
    y="GPA",
    alpha=0.35,
    jitter=0.25
)

plt.title("AI Tool Usage vs GPA")
plt.xlabel("AI Tool Usage Frequency (0=Never, 3=Frequently)")
plt.ylabel("GPA")

plt.xticks(
    [0, 1, 2, 3],
    ["Never", "Rarely", "Sometimes", "Frequently"]
)

plt.tight_layout()

plt.savefig(
    "outputs/ai_usage_vs_gpa_scatter.png",
    dpi=300
)

plt.show()
plt.close()

print("AI Usage vs GPA scatter plot saved successfully!")
# AI Tool Usage vs Stress Level

plt.figure(figsize=(9, 6))

sns.stripplot(
    data=data,
    x="AI_Tool_Usage_Frequency",
    y="Stress_Level",
    alpha=0.35,
    jitter=0.25
)

plt.title("AI Tool Usage vs Stress Level")
plt.xlabel("AI Tool Usage Frequency")
plt.ylabel("Stress Level")

plt.xticks(
    [0, 1, 2, 3],
    ["Never", "Rarely", "Sometimes", "Frequently"]
)

plt.tight_layout()

plt.savefig(
    "outputs/ai_usage_vs_stress_scatter.png",
    dpi=300
)

plt.show()
plt.close()

print("AI Usage vs Stress graph saved successfully!")

# Machine Learning Preparation

# Input Features (X)
X = data[
    [
        "Age",
        "Study_Hours_Per_Week",
        "Social_Media_Hours_Per_Day",
        "Sleep_Hours_Per_Night",
        "AI_Tool_Usage_Frequency",
        "Stress_Level"
    ]
]

# Target Variable (y)
y = data["GPA"]

# Display the shapes
print("\nMachine Learning Preparation:")
print("Input Features Shape:", X.shape)
print("Target Variable Shape:", y.shape)

# Split Dataset into Training and Testing Sets

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nDataset Splitting:")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)
# Linear Regression Model

from sklearn.linear_model import LinearRegression

# Create the model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)
# Linear Regression Coefficient Analysis
# Save Trained Linear Regression Model

import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

joblib.dump(
    model,
    MODEL_DIR / "linear_regression_model.pkl"
)

print("Linear Regression model saved successfully!")
import pandas as pd

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

coefficients["Direction"] = coefficients["Coefficient"].apply(
    lambda x: "Positive" if x > 0 else "Negative"
)

print("\nLinear Regression Coefficients:")
print(coefficients.to_string(index=False))

print("\nIntercept:", model.intercept_)
# Coefficient Visualization

plt.figure(figsize=(10, 6))

sns.barplot(
    data=coefficients,
    x="Coefficient",
    y="Feature",
    hue="Direction",
    dodge=False
)

plt.axvline(x=0, color="black", linestyle="--")

plt.title("Linear Regression Coefficients")
plt.xlabel("Coefficient Value")
plt.ylabel("Features")

plt.tight_layout()

plt.savefig("outputs/linear_regression_coefficients.png")

plt.show()

print("Coefficient graph saved successfully!")
# Standardized Coefficient Analysis

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# Standardize input features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model using standardized features
scaled_model = LinearRegression()

scaled_model.fit(X_train_scaled, y_train)

# Extract standardized coefficients
standardized_coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Standardized_Coefficient": scaled_model.coef_
})

print("\nStandardized Linear Regression Coefficients:")
print(standardized_coefficients.to_string(index=False))
# Standardized Coefficient Visualization

plt.figure(figsize=(10, 6))

sns.barplot(
    data=standardized_coefficients,
    x="Standardized_Coefficient",
    y="Feature"
)

plt.axvline(x=0, color="red", linestyle="--")

plt.title("Standardized Linear Regression Coefficients")
plt.xlabel("Standardized Coefficient")
plt.ylabel("Features")

plt.tight_layout()

plt.savefig("outputs/standardized_coefficients.png")

plt.show()

print("Standardized coefficient graph saved successfully!")


print("\nLinear Regression Model:")
print("Model trained successfully!")
# Model Predictions

y_pred = model.predict(X_test)

print("\nModel Predictions:")
print("First 10 Actual GPA Values:")
print(y_test.head(10).values)

print("First 10 Predicted GPA Values:")
print(y_pred[:10])
# Model Evaluation - MAE

from sklearn.metrics import mean_absolute_error

mae = mean_absolute_error(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Absolute Error (MAE):", mae)
# Mean Squared Error (MSE)

from sklearn.metrics import mean_squared_error

mse = mean_squared_error(y_test, y_pred)

print("Mean Squared Error (MSE):", mse)
# Root Mean Squared Error (RMSE)

import numpy as np

rmse = np.sqrt(mse)

print("Root Mean Squared Error (RMSE):", rmse)
# R-squared Score

from sklearn.metrics import r2_score

r2 = r2_score(y_test, y_pred)

print("R-squared Score:", r2)
# Actual vs Predicted GPA Visualization

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8, 6))

sns.scatterplot(x=y_test, y=y_pred, alpha=0.6)

# Perfect prediction reference line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linestyle="--"
)

plt.xlabel("Actual GPA")
plt.ylabel("Predicted GPA")
plt.title("Actual vs Predicted GPA")

plt.savefig("outputs/actual_vs_predicted_gpa.png")

plt.show()

print("Actual vs Predicted GPA graph saved successfully!")
# Residual Analysis

residuals = y_test - y_pred

plt.figure(figsize=(8, 6))

sns.scatterplot(x=y_pred, y=residuals, alpha=0.6)

# Reference line at zero
plt.axhline(y=0, color="red", linestyle="--")

plt.xlabel("Predicted GPA")
plt.ylabel("Residuals")
plt.title("Residual Plot")

plt.savefig("outputs/residual_plot.png")

plt.show()

print("Residual Plot saved successfully!")
# Residual Distribution

plt.figure(figsize=(8, 6))

sns.histplot(residuals, bins=30, kde=True)

plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.title("Distribution of Residuals")

plt.savefig("outputs/residual_distribution.png")

plt.show()

print("Residual Distribution graph saved successfully!")
# Q-Q Plot for Residuals

import scipy.stats as stats

plt.figure(figsize=(8, 6))

stats.probplot(residuals, dist="norm", plot=plt)

plt.title("Q-Q Plot of Residuals")
plt.savefig("outputs/qq_plot.png")

plt.show()

print("Q-Q Plot saved successfully!")
# Random Forest Regression

from sklearn.ensemble import RandomForestRegressor

# Create the Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

# Train the model
rf_model.fit(X_train, y_train)

print("\nRandom Forest Model:")
print("Model trained successfully!")
# Random Forest Predictions

rf_predictions = rf_model.predict(X_test)

print("\nRandom Forest Predictions:")

print("First 10 Actual GPA Values:")
print(y_test.head(10).values)

print("First 10 Random Forest Predicted GPA Values:")
print(rf_predictions[:10])
# Random Forest - MAE

from sklearn.metrics import mean_absolute_error

rf_mae = mean_absolute_error(y_test, rf_predictions)

print("\nRandom Forest Model Evaluation:")
print("Random Forest MAE:", rf_mae)
# Random Forest - MSE

from sklearn.metrics import mean_squared_error

rf_mse = mean_squared_error(y_test, rf_predictions)

print("Random Forest MSE:", rf_mse)
# Random Forest - RMSE
import numpy as np

rf_rmse = np.sqrt(rf_mse)

print("Random Forest RMSE:", rf_rmse)
# Random Forest - R2 Score
from sklearn.metrics import r2_score

rf_r2 = r2_score(y_test, rf_predictions)

print("Random Forest R2 Score:", rf_r2)
# Random Forest - Feature Importance

import pandas as pd

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nRandom Forest Feature Importance:")
print(feature_importance)
# Random Forest - Feature Importance Visualization

plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest - Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    "outputs/random_forest_feature_importance.png"
)

plt.show()

print("Feature importance graph saved successfully!")
# Permutation Feature Importance

from sklearn.inspection import permutation_importance

perm_importance = permutation_importance(
    rf_model,
    X_test,
    y_test,
    n_repeats=10,
    random_state=42,
    scoring="r2",
    n_jobs=-1
)

permutation_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": perm_importance.importances_mean,
    "Std": perm_importance.importances_std
})

permutation_df = permutation_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nPermutation Feature Importance:")
print(permutation_df)
# Permutation Importance Visualization

plt.figure(figsize=(10, 6))

sns.barplot(
    data=permutation_df,
    x="Importance",
    y="Feature"
)

plt.title("Permutation Feature Importance")
plt.xlabel("Mean Decrease in R2 Score")
plt.ylabel("Features")
plt.axvline(x=0, color="red", linestyle="--")

plt.tight_layout()

plt.savefig(
    "outputs/permutation_feature_importance.png"
)

plt.show()

print("Permutation importance graph saved successfully!")
# Model Performance Comparison

comparison = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MAE": [mae, rf_mae],
    "MSE": [mse, rf_mse],
    "RMSE": [rmse, rf_rmse],
    "R2 Score": [r2, rf_r2]
})

print("\nModel Performance Comparison:")
print(comparison)

# Visualize comparison
comparison_melted = comparison.melt(
    id_vars="Model",
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=comparison_melted,
    x="Metric",
    y="Score",
    hue="Model"
)

plt.title("Linear Regression vs Random Forest")
plt.tight_layout()

plt.savefig("outputs/model_comparison.png")
plt.show()

print("Model comparison graph saved successfully!")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    