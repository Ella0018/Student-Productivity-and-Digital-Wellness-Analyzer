
# Student Productivity and Digital Wellness Analyzer

## Project Overview

The Student Productivity and Digital Wellness Analyzer is a Data Science and Machine Learning project that explores relationships between student productivity, digital habits, sleep patterns, stress levels, and academic performance.

The project includes an interactive Streamlit dashboard and a Machine Learning model that estimates GPA based on user inputs.

## Objectives

- Analyze student productivity patterns.
- Explore the relationship between study hours and GPA.
- Examine social media usage and academic performance.
- Investigate sleep patterns and stress levels.
- Explore AI tool usage patterns.
- Develop a Machine Learning model to estimate GPA.
- Build an interactive web dashboard.

## Dataset

- Total records: 5,000
- Total columns: 8
- Dataset type: Synthetic
- Target variable: GPA

### Features

- Age
- Study Hours Per Week
- Social Media Hours Per Day
- Sleep Hours Per Night
- AI Tool Usage Frequency
- Stress Level

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Models

1. Linear Regression
2. Random Forest Regression

### Model Performance

| Metric | Linear Regression | Random Forest |
|---|---:|---:|
| MAE | 0.2324 | 0.2441 |
| MSE | 0.0833 | 0.0918 |
| RMSE | 0.2886 | 0.3030 |
| R² | 0.5456 | 0.4993 |

Linear Regression performed slightly better on the evaluated test dataset.

## Interactive Dashboard Features

- Dataset overview and summary statistics.
- Interactive AI usage filters.
- Four data visualizations.
- Dynamic summary metrics.
- Student record exploration.
- GPA prediction using Linear Regression.

## Project Structure

Student_Productivity_Analyzer/
- dataset/
- src/
- dashboard/
- models/
- outputs/
- notebooks/
- requirements.txt
- README.md

## How to Run the Project

1. Clone the repository.
2. Install the required libraries:

   pip install -r requirements.txt

3. Run the Streamlit application:

   python -m streamlit run dashboard/app.py

## Important Note

The dataset is synthetic and does not represent actual student survey responses.

The relationships identified are associations, not evidence of causation. GPA predictions are estimates and should not be treated as guaranteed academic outcomes.
