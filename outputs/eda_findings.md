# Exploratory Data Analysis (EDA) Findings Report

## 1. Dataset Overview

- Total records: 5,000
- Total columns: 8
- Dataset type: Synthetic student data
- Missing values: 0
- Age range: 18–25 years

## 2. Key Observations

### Study Hours and GPA
- Correlation: +0.55
- A moderate positive relationship was observed.
- Students with higher study hours tend to have higher GPA values in this dataset.

### Social Media Usage and GPA
- Pearson correlation: -0.33
- Spearman correlation: -0.32
- A negative relationship was observed.
- Higher social media usage tends to be associated with lower GPA values.

### Sleep Hours and GPA
- Correlation: +0.09
- A very weak positive relationship was observed.

### Sleep Hours and Stress
- Correlation: -0.36
- A moderate negative relationship was observed.
- Higher sleep duration tends to be associated with lower stress scores.

### Study Hours and Stress
- Correlation: +0.40
- A moderate positive relationship was observed.
- Higher study hours tend to be associated with higher stress scores.

### AI Tool Usage and GPA
Average GPA by AI usage frequency:

| AI Usage | Average GPA |
|---|---:|
| Never | 2.79 |
| Rarely | 2.95 |
| Sometimes | 3.09 |
| Frequently | 3.23 |

The average GPA increases across the AI usage categories in this dataset.

### AI Tool Usage and Stress
- Correlation: +0.01
- Average stress scores range from 3.63 to 3.70 across the four categories.
- No meaningful linear relationship was observed.

## 3. Data Quality

- No missing values were found.
- All eight columns contained valid numeric values.
- The dataset contains 5,000 records.

## 4. Important Limitations

- The dataset is synthetically generated, not collected from real students.
- Correlation does not establish causation.
- Findings describe patterns in this dataset and should not be generalized to all students.
- The dataset description mentions a stress scale of 1–10, but the actual CSV values range from 1–8.

## 5. Overall Conclusion

The analysis identified several patterns involving study hours, social media usage, sleep, AI tool usage, stress and GPA.

The strongest positive correlation with GPA was observed for study hours (+0.55). Social media usage showed a negative correlation with GPA (-0.32 in the correlation matrix).

These findings provide a foundation for the next stage of the Student Productivity and Digital Wellness Analyzer project.

## Machine Learning Model Evaluation

### Model Used
Linear Regression

### Dataset Splitting
- Total records: 5,000
- Training records: 4,000 (80%)
- Testing records: 1,000 (20%)
- Input features: 6
- Target variable: GPA

### Evaluation Metrics

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 0.2324 |
| Mean Squared Error (MSE) | 0.0833 |
| Root Mean Squared Error (RMSE) | 0.2886 |
| R-squared Score (R²) | 0.5456 |

### Interpretation

The Linear Regression model achieved an R² score of approximately 0.5456, indicating that it explains 54.56% of the variation in GPA in the test dataset.

The model achieved an MAE of 0.2324 and an RMSE of 0.2886 GPA points.

These results provide a baseline for evaluating future improvements to the model.

Since the dataset is synthetically generated, these findings should not be interpreted as evidence of real-world student behaviour or used to make causal conclusions.

### Actual vs Predicted GPA Visualization

An Actual vs Predicted GPA scatter plot was created to evaluate the performance of the Linear Regression model.

**Observations:**
- The graph shows a positive relationship between actual and predicted GPA values.
- Many data points are distributed relatively close to the reference line, indicating reasonably close predictions.
- Some predictions show noticeable deviations from the reference line.
- The model tends to overestimate some lower GPA values and underestimate some higher GPA values.

**Conclusion:**

The visualization indicates that the Linear Regression model captures a meaningful relationship between the selected input features and GPA. However, prediction errors remain, suggesting opportunities for further model improvement.

### Residual Analysis

A residual plot was generated to examine the prediction errors of the Linear Regression model.

**Observations:**
- Residuals are distributed around the zero reference line.
- No strong curved pattern is visible.
- Some observations show relatively large prediction errors.
- No pronounced funnel-shaped pattern is visible.

**Conclusion:**

The residual plot suggests that the model does not exhibit an obvious systematic prediction pattern. However, some prediction errors remain, indicating that the model could potentially be improved.

### Residual Distribution Analysis

A histogram with a KDE curve was generated to examine the distribution of residuals.

**Observations:**
- The residual distribution is approximately bell-shaped.
- Most residuals are concentrated around zero.
- Both positive and negative residuals are present.
- A few observations have relatively extreme residual values.

**Conclusion:**

The residual distribution appears approximately normal and centred around zero. This is encouraging for the Linear Regression model, although further statistical checks would be required to assess normality more rigorously.

### Q-Q Plot Analysis

A Q-Q plot was generated to compare the residual distribution with a theoretical normal distribution.

**Observations:**
- Most points follow the reference line closely, particularly in the central region.
- Some deviations are visible in the lower and upper tails.
- The overall distribution appears approximately normal.

**Conclusion:**

The Q-Q plot suggests that the residuals are approximately normally distributed, although some deviations occur at the extremes. This provides preliminary support for the normality assumption of the Linear Regression model.

### Linear Regression Coefficient Analysis

The coefficients of all six input features were extracted from the trained Linear Regression model.

| Feature | Coefficient | Direction |
|---|---:|---|
| Age | -0.003046 | Negative |
| Study Hours per Week | +0.050378 | Positive |
| Social Media Hours per Day | -0.095155 | Negative |
| Sleep Hours per Night | +0.039851 | Positive |
| AI Tool Usage Frequency | +0.147886 | Positive |
| Stress Level | -0.003644 | Negative |

**Key Observations:**

- Study hours and sleep hours have positive coefficients.
- Social media usage has a negative coefficient.
- AI tool usage has the largest positive coefficient by absolute numerical value.
- Social media usage has the largest negative coefficient by absolute numerical value.
- Age and stress level have relatively small coefficients.

**Conclusion:**

The coefficient analysis shows how the six selected features contribute to the GPA predictions made by the Linear Regression model. These coefficients represent conditional associations and should not be interpreted as causal effects. Since the features have different measurement scales, their raw magnitudes cannot independently establish feature importance.
### Linear Regression Coefficient Visualization

A horizontal bar chart was created to visualize the six Linear Regression coefficients.

**Observations:**
- AI Tool Usage Frequency has the largest positive coefficient.
- Social Media Hours per Day has the largest negative coefficient.
- Study Hours per Week and Sleep Hours per Night have positive coefficients.
- Age and Stress Level have small negative coefficients.

**Conclusion:**

The visualization provides a clear comparison of the direction and numerical magnitude of the six coefficients. However, since the features have different measurement scales, raw coefficient magnitudes should not be treated as direct measures of feature importance.
### Standardized Linear Regression Coefficient Analysis

The six input features were standardized using StandardScaler before training a second Linear Regression model.

| Feature | Standardized Coefficient |
|---|---:|
| Age | -0.006940 |
| Study Hours per Week | +0.253700 |
| Social Media Hours per Day | -0.139638 |
| Sleep Hours per Night | +0.047200 |
| AI Tool Usage Frequency | +0.138185 |
| Stress Level | -0.004548 |

**Key Observations:**

- Study Hours per Week has the largest positive standardized coefficient.
- Social Media Hours per Day has the largest negative standardized coefficient.
- AI Tool Usage Frequency also has a positive standardized coefficient.
- Sleep Hours per Night has a relatively small positive coefficient.
- Age and Stress Level have very small negative coefficients.

**Conclusion:**

After standardization, Study Hours per Week shows the largest positive conditional association with GPA predictions, followed by AI Tool Usage Frequency. Social Media Hours per Day shows the largest negative conditional association.

These results describe relationships within the synthetic dataset and should not be interpreted as causal effects.
### Standardized Coefficient Visualization

A horizontal bar chart was generated to visualize the standardized coefficients of all six input features.

**Observations:**
- Study Hours per Week has the largest positive standardized coefficient (+0.253700).
- Social Media Hours per Day has the largest negative standardized coefficient (-0.139638).
- AI Tool Usage Frequency has a positive standardized coefficient (+0.138185).
- Sleep Hours per Night has a relatively small positive coefficient (+0.047200).
- Age and Stress Level have very small negative coefficients.

**Conclusion:**

The standardized coefficient visualization provides a more meaningful comparison of the conditional associations between the six input features and predicted GPA because the features have been placed on comparable scales. Study Hours per Week has the largest absolute standardized coefficient in this model.
### Random Forest Regression – Model Evaluation

A Random Forest Regressor was trained using 200 decision trees to predict student GPA.

**Evaluation Results:**
- Mean Absolute Error (MAE): 0.2441
- Mean Squared Error (MSE): 0.0918
- Root Mean Squared Error (RMSE): 0.3030
- R² Score: 0.4993

The model explains approximately 49.93% of the variation in GPA in the test dataset.

### Model Comparison

Linear Regression and Random Forest Regression were evaluated using the same training and testing datasets.

Linear Regression achieved:
- MAE: 0.2324
- MSE: 0.0833
- RMSE: 0.2886
- R² Score: 0.5456

Random Forest achieved:
- MAE: 0.2441
- MSE: 0.0918
- RMSE: 0.3030
- R² Score: 0.4993

**Conclusion:**

Linear Regression performed slightly better than Random Forest across all four evaluation metrics. This suggests that the linear model captures the patterns in this synthetic dataset more effectively than the tested Random Forest configuration.

Further analysis, including feature importance, will help us understand which input variables contribute most to the models' predictions.
### Random Forest – Feature Importance Analysis

Feature importance analysis was performed to identify which input variables contributed most to the Random Forest model's GPA predictions.

**Feature Importance Ranking:**

1. Study Hours Per Week – 44.98%
2. Social Media Hours Per Day – 20.75%
3. Sleep Hours Per Night – 12.48%
4. AI Tool Usage Frequency – 10.68%
5. Age – 6.36%
6. Stress Level – 4.75%

**Interpretation:**

Study hours per week was the most influential feature, followed by social media usage. Sleep hours and AI tool usage also contributed to the model's predictions, while age and stress level had lower importance scores.

These values represent the Random Forest model's impurity-based feature importance. They do not establish causal relationships or indicate whether a feature has a positive or negative relationship with GPA.
### Permutation Feature Importance Analysis

Permutation importance was performed using the Random Forest model and the test dataset. The analysis used 10 repetitions and R² as the scoring metric.

**Results:**

1. Study Hours Per Week – 0.628510
2. Social Media Hours Per Day – 0.229752
3. AI Tool Usage Frequency – 0.196283
4. Sleep Hours Per Night – 0.028578
5. Age – 0.002329
6. Stress Level – -0.007257

**Interpretation:**

Study hours had the greatest influence on the Random Forest model's predictive performance, followed by social media usage and AI tool usage.

Sleep hours showed a relatively small contribution, while age had almost no measurable contribution. Stress level had a slightly negative importance score, indicating that shuffling this feature marginally improved model performance on average.

**Comparison of Feature Importance Methods:**

The tree-based and permutation importance methods produced different rankings for sleep hours and AI tool usage. Although sleep hours had a higher tree-based importance score, AI tool usage had a greater permutation importance score.

This demonstrates why multiple feature importance techniques can provide a more complete understanding of model behaviour.

These findings describe predictive patterns in the synthetic dataset and do not establish causal relationships.
### Machine Learning Model Comparison

Two regression models were developed and evaluated: Linear Regression and Random Forest Regression.

**Performance Comparison:**

| Metric | Linear Regression | Random Forest |
|---|---:|---:|
| MAE | 0.2324 | 0.2441 |
| MSE | 0.0833 | 0.0918 |
| RMSE | 0.2886 | 0.3030 |
| R² Score | 0.5456 | 0.4993 |

**Conclusion:**

Linear Regression performed better than Random Forest across all four evaluation metrics on the test dataset.

It achieved lower prediction errors and a higher R² score. Therefore, Linear Regression is selected as the better-performing model among the two models evaluated.

The model explains approximately 54.56% of the variation in GPA in the test dataset.

This comparison is based on the current dataset and model configurations. Further validation would be needed before making broader conclusions.