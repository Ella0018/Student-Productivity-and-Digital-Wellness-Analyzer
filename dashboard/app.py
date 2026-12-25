
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Productivity Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# LOAD DATASET AND MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "student_productivity_distraction.csv"
MODEL_PATH = BASE_DIR / "models" / "linear_regression_model.pkl"

data = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

ai_usage_options = {
    0: "Never",
    1: "Rarely",
    2: "Sometimes",
    3: "Frequently"
}

# ==========================================
# SIDEBAR AND NAVIGATION
# ==========================================

st.sidebar.title("📊 Dashboard Navigation")

page = st.sidebar.radio(
    "Select a Section",
    [
        "Overview",
        "Data Visualizations",
        "GPA Prediction",
        "Explore Student Data"
    ]
)

st.sidebar.divider()

st.sidebar.header("Dashboard Filters")

selected_usage = st.sidebar.multiselect(
    "AI Tool Usage Frequency",
    options=list(ai_usage_options.keys()),
    default=list(ai_usage_options.keys()),
    format_func=lambda x: ai_usage_options[x]
)

filtered_data = data[
    data["AI_Tool_Usage_Frequency"].isin(selected_usage)
]

st.sidebar.success("Dataset and model loaded successfully!")

# ==========================================
# MAIN TITLE
# ==========================================

st.title("📊 Student Productivity and Digital Wellness Analyzer")

st.write(
    "Explore student productivity, digital habits, "
    "sleep patterns, and academic performance."
)

st.caption(
    "This project uses a synthetic dataset of 5,000 student records."
)

# ==========================================
# PAGE 1: OVERVIEW
# ==========================================

if page == "Overview":

    st.header("📌 Dataset Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Student Records", len(data))

    with col2:
        st.metric("Average GPA", round(data["GPA"].mean(), 2))

    with col3:
        st.metric(
            "Average Study Hours",
            round(data["Study_Hours_Per_Week"].mean(), 2)
        )

    st.divider()

    st.subheader("Filtered Dataset Insights")

    if not filtered_data.empty:

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Filtered Students",
                len(filtered_data)
            )

        with col2:
            st.metric(
                "Average GPA",
                round(filtered_data["GPA"].mean(), 2)
            )

        with col3:
            st.metric(
                "Average Sleep Hours",
                round(
                    filtered_data["Sleep_Hours_Per_Night"].mean(), 2
                )
            )

    else:
        st.warning("Please select at least one AI usage category.")

    st.divider()

    st.subheader("About This Project")

    st.write(
        "This application explores the relationships between "
        "study habits, social media usage, sleep, AI tool usage, "
        "stress levels, and academic performance."
    )

    st.info(
        "The visualizations and predictions describe patterns "
        "in the synthetic dataset. They do not establish causation."
    )

# ==========================================
# PAGE 2: DATA VISUALIZATIONS
# ==========================================

elif page == "Data Visualizations":

    st.header("📈 Student Productivity Analysis")

    st.write(
        "Explore relationships between student habits "
        "and academic performance."
    )

    if filtered_data.empty:

        st.warning("Select at least one AI usage category to view charts.")

    else:

        # Chart 1: Study Hours vs GPA

        st.subheader("1. Study Hours vs GPA")

        fig1, ax1 = plt.subplots(figsize=(8, 4))

        sns.scatterplot(
            data=filtered_data,
            x="Study_Hours_Per_Week",
            y="GPA",
            ax=ax1
        )

        ax1.set_title("Study Hours vs GPA")

        st.pyplot(fig1)
        plt.close(fig1)

        # Chart 2: Social Media vs GPA

        st.subheader("2. Social Media Usage vs GPA")

        fig2, ax2 = plt.subplots(figsize=(8, 4))

        sns.scatterplot(
            data=filtered_data,
            x="Social_Media_Hours_Per_Day",
            y="GPA",
            ax=ax2
        )

        ax2.set_title("Social Media Usage vs GPA")

        st.pyplot(fig2)
        plt.close(fig2)

        # Chart 3: Sleep Hours vs Stress

        st.subheader("3. Sleep Hours vs Stress")

        fig3, ax3 = plt.subplots(figsize=(8, 4))

        sns.scatterplot(
            data=filtered_data,
            x="Sleep_Hours_Per_Night",
            y="Stress_Level",
            ax=ax3
        )

        ax3.set_title("Sleep Hours vs Stress")

        st.pyplot(fig3)
        plt.close(fig3)

        # Chart 4: AI Usage vs Average GPA

        st.subheader("4. AI Tool Usage vs Average GPA")

        ai_gpa = (
            filtered_data
            .groupby("AI_Tool_Usage_Frequency")["GPA"]
            .mean()
            .rename(index=ai_usage_options)
            .reindex(["Never", "Rarely", "Sometimes", "Frequently"])
            .dropna()
        )

        fig4, ax4 = plt.subplots(figsize=(8, 4))

        sns.barplot(
            x=ai_gpa.index,
            y=ai_gpa.values,
            order=ai_gpa.index.tolist(),
            ax=ax4
        )

        ax4.set_title("AI Tool Usage vs Average GPA")
        ax4.set_xlabel("AI Tool Usage Frequency")
        ax4.set_ylabel("Average GPA")

        st.pyplot(fig4)
        plt.close(fig4)

# ==========================================
# PAGE 3: GPA PREDICTION
# ==========================================

elif page == "GPA Prediction":

    st.header("🎯 Interactive GPA Prediction")

    st.write(
        "Enter student details to estimate GPA "
        "using our trained Linear Regression model."
    )

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=25,
            value=21
        )

        study_hours = st.number_input(
            "Study Hours Per Week",
            min_value=0.0,
            max_value=34.6,
            value=15.0,
            step=0.5
        )

        social_media = st.number_input(
            "Social Media Hours Per Day",
            min_value=0.0,
            max_value=24.0,
            value=3.0,
            step=0.5
        )

    with col2:

        sleep_hours = st.number_input(
            "Sleep Hours Per Night",
            min_value=0.0,
            max_value=24.0,
            value=7.0,
            step=0.5
        )

        ai_usage = st.selectbox(
            "AI Tool Usage Frequency",
            options=list(ai_usage_options.values())
        )

        stress = st.slider(
            "Stress Level",
            min_value=1,
            max_value=8,
            value=4
        )

    if st.button("Predict GPA", type="primary"):

        input_data = pd.DataFrame([{
            "Age": age,
            "Study_Hours_Per_Week": study_hours,
            "Social_Media_Hours_Per_Day": social_media,
            "Sleep_Hours_Per_Night": sleep_hours,
            "AI_Tool_Usage_Frequency": list(ai_usage_options.keys())[
                list(ai_usage_options.values()).index(ai_usage)
            ],
            "Stress_Level": stress
        }])

        prediction = model.predict(input_data)[0]

        prediction = max(0, min(4, prediction))

        st.success("GPA Prediction Completed!")

        st.metric(
            "Predicted GPA",
            f"{prediction:.2f} / 4.00"
        )

        st.caption(
            "This is an estimate based on patterns in our "
            "synthetic dataset, not a guaranteed academic result."
        )

# ==========================================
# PAGE 4: EXPLORE STUDENT DATA
# ==========================================

elif page == "Explore Student Data":

    st.header("🔍 Explore Student Records")

    if not filtered_data.empty:

        st.subheader("Filtered Dataset Insights")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Filtered Student Count", len(filtered_data))

        with col2:
            st.metric(
                "Filtered Average GPA",
                round(filtered_data["GPA"].mean(), 2)
            )

        st.subheader("Student Records")

        st.dataframe(
            filtered_data.head(100),
            use_container_width=True
        )

        st.caption("Showing the first 100 matching records.")

    else:

        st.warning("No records match the selected filters.")
