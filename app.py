
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Walking Route Time Prediction",
    page_icon="🚶",
    layout="wide"
)

BASE = Path(__file__).resolve().parent

# Load dataset and trained models
@st.cache_resource
def load_models():
    return {
        "Linear Regression": joblib.load(
            BASE / "linear_regression.pkl"
        ),
        "Decision Tree": joblib.load(
            BASE / "decision_tree.pkl"
        ),
        "Random Forest": joblib.load(
            BASE / "random_forest.pkl"
        )
    }

models = load_models()

df = pd.read_csv(BASE / "walking_route_cleaned.csv")
results = pd.read_csv(BASE / "model_comparison.csv")
feature_columns = joblib.load(BASE / "feature_columns.pkl")

slot_order = [
    "Early morning",
    "Late morning",
    "Noon",
    "Afternoon",
    "Late afternoon"
]

# Dashboard heading
st.title("🚶 Walking Route Time Prediction")

st.markdown(
    "**Route:** Shangrila Hostel, Farrukh Street No. 1 "
    "to Main University Road, Abbottabad"
)

st.caption(
    "DSC293 | Pakistan Field Capstone | Transport"
)

st.info(
    "This dashboard uses synthetic walking observations "
    "based on reported walking durations."
)

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Overview",
        "Walking Time Prediction",
        "Data Analysis",
        "Model Comparison",
        "Dataset"
    ]
)

# Overview page
if page == "Overview":

    st.header("Project Overview")

    st.write(
        "This project estimates walking time based "
        "on time of day and crowd level."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Observations", len(df))

    c2.metric(
        "Average Time",
        f"{df['elapsed_min'].mean():.2f} min"
    )

    c3.metric(
        "Minimum Time",
        f"{df['elapsed_min'].min():.2f} min"
    )

    c4.metric(
        "Maximum Time",
        f"{df['elapsed_min'].max():.2f} min"
    )

    st.subheader("Average Walking Time by Crowd")

    crowd_avg = df.groupby(
        "crowd_band"
    )["elapsed_min"].mean()

    st.bar_chart(crowd_avg)

    st.subheader("Machine Learning Models")

    st.write("""
    - Linear Regression
    - Decision Tree Regression
    - Random Forest Regression
    """)

# Prediction page
elif page == "Walking Time Prediction":

    st.header("Predict Your Walking Time")

    col1, col2 = st.columns(2)

    with col1:
        slot = st.selectbox(
            "Select time of day",
            slot_order
        )

    with col2:
        crowd = st.selectbox(
            "Select crowd level",
            ["Low", "Medium", "High"]
        )

    model_name = st.selectbox(
        "Select machine learning model",
        list(models.keys())
    )

    if st.button("Predict Walking Time", type="primary"):

        new_data = pd.DataFrame({
            "slot": [slot],
            "crowd_band": [crowd]
        })

        new_data = pd.get_dummies(
            new_data, dtype=int
        )

        new_data = new_data.reindex(
            columns=feature_columns,
            fill_value=0
        )

        prediction = models[model_name].predict(
            new_data
        )[0]

        total_seconds = round(prediction * 60)

        minutes = total_seconds // 60
        seconds = total_seconds % 60

        st.success(
            f"Estimated walking time: "
            f"{minutes} minutes and {seconds} seconds"
        )

        st.metric(
            "Predicted Time",
            f"{prediction:.2f} minutes"
        )

        st.write("Model used:", model_name)
        st.write("Time slot:", slot)
        st.write("Crowd level:", crowd)

# Data analysis page
elif page == "Data Analysis":

    st.header("Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Walking Time Distribution")

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.histplot(
            data=df,
            x="elapsed_min",
            bins=10,
            kde=True,
            color="mediumpurple",
            ax=ax
        )

        ax.set_xlabel("Walking Time (Minutes)")
        st.pyplot(fig)
        plt.close(fig)

    with col2:

        st.subheader("Walking Time by Crowd")

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.boxplot(
            data=df,
            x="crowd_band",
            y="elapsed_min",
            order=["Low", "Medium", "High"],
            hue="crowd_band",
            palette="pastel",
            legend=False,
            ax=ax
        )

        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Walking Time by Time of Day")

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.boxplot(
        data=df,
        x="slot",
        y="elapsed_min",
        order=slot_order,
        hue="slot",
        palette="pastel",
        legend=False,
        ax=ax
    )

    ax.set_ylabel("Walking Time (Minutes)")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Time Slot and Crowd Comparison")

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=df,
        x="slot",
        y="elapsed_min",
        hue="crowd_band",
        order=slot_order,
        hue_order=["Low", "Medium", "High"],
        palette="pastel",
        errorbar=None,
        ax=ax
    )

    ax.set_ylabel("Average Walking Time")
    st.pyplot(fig)
    plt.close(fig)

# Model comparison page
elif page == "Model Comparison":

    st.header("Machine Learning Model Comparison")

    st.dataframe(
        results.round(4),
        hide_index=True
    )

    best = results.loc[results["RMSE"].idxmin()]

    st.success(
        f"Best performing model: {best['Model']}"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("MAE", f"{best['MAE']:.4f}")
    c2.metric("RMSE", f"{best['RMSE']:.4f}")
    c3.metric("R² Score", f"{best['R2']:.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.barplot(
        data=results,
        x="Model",
        y="RMSE",
        hue="Model",
        palette="pastel",
        legend=False,
        ax=ax
    )

    ax.set_title("Model Performance Comparison")
    ax.set_ylabel("RMSE (Minutes)")

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Lower RMSE indicates better performance "
        "on the synthetic test dataset."
    )

# Dataset page
elif page == "Dataset":

    st.header("Walking Route Dataset")

    st.write("Total observations:", len(df))
    st.write("Total columns:", len(df.columns))

    st.dataframe(df, hide_index=True)

    st.subheader("Statistical Summary")

    st.dataframe(df.describe())

    st.download_button(
        "Download Cleaned Dataset",
        df.to_csv(index=False),
        "walking_route_cleaned.csv",
        "text/csv"
    )

# Footer
st.divider()

st.caption(
    "Walking Route Time Prediction | "
    "Data Science Capstone Project"
)
